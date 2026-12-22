"""
================================================================================
模块名称：摄入流水线插件路由单元测试 🧪🔌
模块路径：app/tests/test_pdf_pipeline.py
核心目标：
    1. 验证 IngestionPipeline 默认注册表中 .pdf ➔ PDFIngestor、.epub ➔ EPUBIngestor
    2. 验证后缀大小写不敏感路由、白名单拦截、未注册插件不得被误判为成功
    3. 验证批量扫描 (ingest_directory) 能混合分发 PDF 与 EPUB
    4. 验证重复处理机制：已完成的任务在目录扫描时被跳过，失败任务会被重试

注意：EPUB 路由用例只验证“分发到了哪个插件”，不触发真实的 LLM 排版流程。
================================================================================
"""

import json
from pathlib import Path

import pytest

from app.core.config import ALL_SUPPORTED_EXTENSIONS
from app.ingestion.base import BaseIngestor, IngestionDocument
from app.ingestion.epub.ingestor import EPUBIngestor
from app.ingestion.pdf.ingestor import PDFIngestor
from app.ingestion.pipeline import IngestionPipeline
from app.tests import pdf_test_fixtures as fx


class TestRegistration:
    def test_pdf_is_in_upload_whitelist(self):
        assert ".pdf" in ALL_SUPPORTED_EXTENSIONS

    def test_pdf_and_epub_are_routed_to_their_plugins(self):
        pipeline = IngestionPipeline()
        assert isinstance(pipeline._registry[".pdf"], PDFIngestor)
        assert isinstance(pipeline._registry[".epub"], EPUBIngestor)
        assert isinstance(pipeline._registry[".pdf"], BaseIngestor)

    def test_custom_plugin_can_override_route(self):
        class DummyPDF(BaseIngestor):
            @property
            def supported_suffixes(self):
                return [".PDF"]

            def ingest(self, file_path, max_chars_test=None, **kwargs):
                return IngestionDocument(source_id="x", source_type="pdf", title="x", raw_text="x")

        pipeline = IngestionPipeline()
        pipeline.register_ingestor(DummyPDF())
        assert isinstance(pipeline._registry[".pdf"], DummyPDF)


class TestRouting:
    @pytest.fixture()
    def pipeline(self, isolated_data_root) -> IngestionPipeline:
        pipeline = IngestionPipeline()
        # 路由用例使用隔离目录，避免写入真实语料库
        pipeline._registry[".pdf"] = PDFIngestor(
            txt_dir=isolated_data_root / "route_txt",
            md_dir=isolated_data_root / "route_md",
            tracker=pipeline.tracker,
        )
        return pipeline

    def test_pdf_file(self, pipeline: IngestionPipeline, tmp_path: Path):
        doc = pipeline.ingest_file(fx.build_text_pdf(tmp_path / "中国建筑史.pdf"))
        assert isinstance(doc, IngestionDocument)
        assert doc.source_id == "pdf_中国建筑史" and doc.source_type == "pdf"

    def test_uppercase_suffix_is_routed(self, pipeline: IngestionPipeline, tmp_path: Path):
        assert pipeline.ingest_file(fx.build_text_pdf(tmp_path / "UP.PDF")) is not None

    def test_epub_file_goes_to_epub_plugin(self, pipeline: IngestionPipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        calls = []
        monkeypatch.setattr(EPUBIngestor, "ingest", lambda self, path, max_chars_test=None: calls.append(path))
        (tmp_path / "book.epub").write_bytes(b"pk")
        assert pipeline.ingest_file(tmp_path / "book.epub") is None
        assert calls == [tmp_path / "book.epub"]  # 确实交给了 EPUB 插件，而非 PDF 插件或被拦截

    def test_missing_file(self, pipeline: IngestionPipeline, tmp_path: Path):
        assert pipeline.ingest_file(tmp_path / "missing.pdf") is None

    def test_unsupported_format_is_rejected(self, pipeline: IngestionPipeline, tmp_path: Path):
        (tmp_path / "note.docx").write_text("x", encoding="utf-8")
        assert pipeline.ingest_file(tmp_path / "note.docx") is None
        assert "note.docx" not in pipeline.tracker.records  # 未被误记为任务成功

    def test_whitelisted_but_unregistered_format_is_not_marked_success(self, pipeline: IngestionPipeline, tmp_path: Path):
        """白名单内的格式若没有解析插件 (如音频)，必须被跳过而不是“成功”"""
        (tmp_path / "recording.mp3").write_bytes(b"\x00\x00")
        assert pipeline.ingest_file(tmp_path / "recording.mp3") is None
        assert pipeline.tracker.get_status("recording.mp3") == "pending"

    def test_plugin_exception_is_isolated(self, pipeline: IngestionPipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        def boom(*args, **kwargs):
            raise RuntimeError("插件内部崩溃")

        monkeypatch.setattr(PDFIngestor, "ingest", boom)
        assert pipeline.ingest_file(fx.build_text_pdf(tmp_path / "a.pdf")) is None


class TestDirectoryScan:
    @pytest.fixture()
    def pipeline(self, isolated_data_root, tmp_path: Path) -> IngestionPipeline:
        pipeline = IngestionPipeline()
        pipeline._registry[".pdf"] = PDFIngestor(
            txt_dir=isolated_data_root / "scan_txt",
            md_dir=isolated_data_root / "scan_md",
            tracker=pipeline.tracker,
        )
        return pipeline

    def test_mixed_directory_scan(self, pipeline: IngestionPipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        (tmp_path / "book.epub").write_bytes(b"pk")
        fx.build_text_pdf(tmp_path / "a.pdf")
        (tmp_path / "ignored.txt").write_text("x", encoding="utf-8")
        seen = []
        monkeypatch.setattr(EPUBIngestor, "ingest", lambda self, path, max_chars_test=None: seen.append(path.name))
        monkeypatch.setattr(pipeline.tracker, "is_done", lambda name: False)

        docs = pipeline.ingest_directory(dir_path=tmp_path)
        assert [d.source_id for d in docs] == ["pdf_a"]
        assert seen == ["book.epub"]

    def test_completed_tasks_are_skipped_and_failed_are_retried(self, pipeline: IngestionPipeline, tmp_path: Path):
        fx.build_text_pdf(tmp_path / "done.pdf")
        fx.build_scanned_pdf(tmp_path / "failed.pdf")  # 扫描型：首轮失败

        first_round = pipeline.ingest_directory(dir_path=tmp_path)
        assert [d.source_id for d in first_round] == ["pdf_done"]
        assert pipeline.tracker.get_status("failed.pdf") == "failed"

        # 第二轮：已完成任务被跳过；失败任务允许重试 (此处文件未变，故再次失败并保留原因)
        second_round = pipeline.ingest_directory(dir_path=tmp_path)
        assert second_round == []
        record = json.loads(Path(pipeline.tracker.record_file).read_text(encoding="utf-8"))["failed.pdf"]
        assert record["status"] == "failed" and "OCR" in record["error_message"]

        # 失败文件被替换为有效 PDF 后，重试成功
        fx.build_text_pdf(tmp_path / "failed.pdf")
        third_round = pipeline.ingest_directory(dir_path=tmp_path)
        assert [d.source_id for d in third_round] == ["pdf_failed"]
        assert pipeline.tracker.get_status("failed.pdf") == "completed"


# ---------------------------------------------------------------------------
# RAG 入库幂等清理：同名文档共存时不得互相误删 (配合 app/rag/pipeline.py 的最小修复)
# ---------------------------------------------------------------------------
class _FakeVectorManager:
    """记录清理调用的向量库桩对象 (不连接真实 Qdrant)"""

    def __init__(self, sibling_sources):
        self.sibling_sources = set(sibling_sources)
        self.deleted = []
        self.inserted = 0

    def has_sibling_sources(self, title, source_id, legacy_sources=None):
        ignored = {source_id, *(legacy_sources or [])}
        return bool(self.sibling_sources - ignored)

    def delete_by_source_files(self, names):
        self.deleted.append(("by_title", list(names)))

    def delete_by_source_ids(self, ids):
        self.deleted.append(("by_source", list(ids)))

    def add_documents_in_batches(self, documents):
        self.inserted += len(documents)
        return len(documents)


class _NullTracker:
    def record_processed_file(self, **kwargs):
        pass

    def save_records(self):
        pass


class TestIndexCleanup:
    @staticmethod
    def _pipeline(sibling_sources):
        from app.rag.pipeline import RAGPipeline

        return RAGPipeline(tracker=_NullTracker(), vector_manager=_FakeVectorManager(sibling_sources))

    @staticmethod
    def _doc(source_id="pdf_报告", title="报告"):
        return IngestionDocument(source_id=source_id, source_type="pdf", title=title,
                                 raw_text="<!-- page: 1 -->\n\n正文内容。" * 60, metadata={})

    def test_single_document_keeps_legacy_title_cleanup(self):
        pipeline = self._pipeline(sibling_sources=set())
        assert pipeline.index_documents([self._doc()]) > 0
        assert pipeline.vector_manager.deleted == [("by_title", [
            "pdf_报告", "报告", "book_报告.md", "podcast_报告.md", "paper_报告.md"])]

    def test_epub_with_offline_chunks_is_not_treated_as_sibling(self):
        """EPUB 在线入库时，离线扫描产生的 book_<名称> 切片属于同一份文档，仍走原有标题级联清理"""
        pipeline = self._pipeline(sibling_sources={"book_深度工作"})
        pipeline.index_documents([self._doc("epub_深度工作", "深度工作")])
        assert pipeline.vector_manager.deleted[0][0] == "by_title"

    def test_sibling_document_uses_exact_cleanup(self):
        pipeline = self._pipeline(sibling_sources={"pdf_报告", "pdf_报告_1a2b3c4d"})
        pipeline.index_documents([self._doc("pdf_报告_1a2b3c4d")])
        assert pipeline.vector_manager.deleted == [("by_source", ["pdf_报告_1a2b3c4d"])]

        pipeline = self._pipeline(sibling_sources={"pdf_报告", "pdf_报告_1a2b3c4d"})
        pipeline.index_documents([self._doc("pdf_报告")])
        assert pipeline.vector_manager.deleted == [
            ("by_source", ["pdf_报告", "book_报告", "podcast_报告", "paper_报告"])]
