"""
================================================================================
模块名称：PDFIngestor 单元测试 🧪📄
模块路径：app/tests/test_pdf_ingestor.py
核心目标：
    1. 验证 BaseIngestor 契约：supported_suffixes / ingest 返回值约定
    2. 验证内容标准化与持久化：Markdown 页码标记、TXT 页面边界、UTF-8、不生成空文件
    3. 验证 IngestionDocument 数据契约与元数据
    4. 验证失败场景返回 None 并写入明确失败原因
    5. 验证同名冲突保护与重复上传幂等

注意：本文件使用的全部是【自动生成的测试样本】，输出目录为 conftest 提供的隔离目录。
================================================================================
"""

import json
from pathlib import Path

import pytest

from app.ingestion.base import BaseIngestor, IngestionDocument
from app.ingestion.pdf.ingestor import PDFIngestor
from app.ingestion.pdf.markers import PAGE_MARKER_PATTERN, format_page_marker
from app.tests import pdf_test_fixtures as fx

REQUIRED_METADATA_KEYS = {
    "format", "parser", "origin_file", "txt_path", "md_path",
    "page_count", "parsed_page_count", "failed_pages", "ocr_used",
}


# ---------------------------------------------------------------------------
# 契约
# ---------------------------------------------------------------------------
class TestContract:
    def test_supported_suffixes(self, pdf_ingestor: PDFIngestor):
        assert isinstance(pdf_ingestor, BaseIngestor)
        assert pdf_ingestor.supported_suffixes == [".pdf"]

    def test_ingest_returns_ingestion_document(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "中国建筑史.pdf"))
        assert isinstance(doc, IngestionDocument)
        assert doc.source_id == "pdf_中国建筑史"
        assert doc.source_type == "pdf" and doc.title == "中国建筑史"
        assert doc.media_assets == []
        assert REQUIRED_METADATA_KEYS <= set(doc.metadata)
        assert doc.metadata["format"] == "pdf" and doc.metadata["parser"] == "pymupdf"
        assert doc.metadata["ocr_used"] is False


# ---------------------------------------------------------------------------
# 标准化与持久化
# ---------------------------------------------------------------------------
class TestPersistence:
    def test_markdown_contains_page_markers_in_order(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        assert [int(m.group(1)) for m in PAGE_MARKER_PATTERN.finditer(doc.raw_text)] == [1, 2, 3, 4]
        assert doc.raw_text.startswith("# a\n\n" + format_page_marker(1))

    def test_txt_keeps_page_boundaries(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        txt = Path(doc.metadata["txt_path"]).read_text(encoding="utf-8")
        for number, text in fx.PAGE_TEXTS.items():
            assert f"===== 第 {number} 页 =====\n\n{text}\n" in txt
        assert "<!--" not in txt  # TXT 不含 Markdown 标记

    def test_outputs_are_utf8_and_named_with_pdf_prefix(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        md_path, txt_path = Path(doc.metadata["md_path"]), Path(doc.metadata["txt_path"])
        assert md_path.name == "pdf_a.md" and txt_path.name == "pdf_a.txt"
        assert md_path.parent == pdf_ingestor.md_dir and txt_path.parent == pdf_ingestor.txt_dir
        md_path.read_text(encoding="utf-8")
        txt_path.read_text(encoding="utf-8")
        assert md_path.stat().st_size > 0 and txt_path.stat().st_size > 0
        assert not list(md_path.parent.glob(".*tmp*"))  # 原子写入的临时文件已清理

    def test_raw_file_is_preserved(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        target = fx.build_text_pdf(tmp_path / "a.pdf")
        before = target.read_bytes()
        pdf_ingestor.ingest(target)
        assert target.exists() and target.read_bytes() == before
        assert pdf_ingestor.txt_dir != target.parent and pdf_ingestor.md_dir != target.parent

    def test_failed_pages_keep_boundary_without_fabricated_content(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_mixed_pdf(tmp_path / "mixed.pdf"))
        txt = Path(doc.metadata["txt_path"]).read_text(encoding="utf-8")
        assert "===== 第 2 页 =====\n\n===== 第 3 页 =====" in txt  # 第 2 页仅有边界，无任何占位或猜测文本
        markers = [m.start() for m in PAGE_MARKER_PATTERN.finditer(doc.raw_text)]
        between = doc.raw_text[markers[1]:markers[2]]
        assert between.strip() == format_page_marker(2)

    def test_max_chars_test_does_not_persist(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"), max_chars_test=10)
        assert doc is not None and doc.metadata["truncated"] is True
        assert doc.metadata["txt_path"] is None and doc.metadata["md_path"] is None
        assert list(pdf_ingestor.txt_dir.iterdir()) == [] and list(pdf_ingestor.md_dir.iterdir()) == []

    def test_output_directories_are_created_on_demand(self, tmp_path: Path):
        """语料目录不存在时由持久化环节自动创建 (全新环境首次摄入)"""
        from app.core.tracker import TaskTracker

        fresh = tmp_path / "fresh"
        ingestor = PDFIngestor(txt_dir=fresh / "txt", md_dir=fresh / "md", tracker=TaskTracker(tmp_path / "r.json"))
        doc = ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        assert Path(doc.metadata["txt_path"]).exists() and Path(doc.metadata["md_path"]).exists()

    def test_persistence_failure_is_reported(self, pdf_ingestor: PDFIngestor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        target = fx.build_text_pdf(tmp_path / "a.pdf")
        monkeypatch.setattr(pdf_ingestor, "_atomic_write_text",
                            staticmethod(lambda *a, **k: (_ for _ in ()).throw(OSError("磁盘已满"))))
        assert pdf_ingestor.ingest(target) is None
        record = pdf_ingestor.tracker.records["a.pdf"]
        assert record["status"] == "failed" and "磁盘已满" in record["error_message"]
        assert list(pdf_ingestor.txt_dir.iterdir()) == [] and list(pdf_ingestor.md_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 元数据与任务记录
# ---------------------------------------------------------------------------
class TestMetadataAndTracker:
    def test_complete_document_metadata(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        meta = doc.metadata
        assert meta["page_count"] == 4 and meta["parsed_page_count"] == 4
        assert meta["failed_pages"] == [] and meta["blank_pages"] == []
        assert meta["parse_complete"] is True and meta["truncated"] is False
        assert meta["total_chars"] == sum(len(t) for t in fx.PAGE_TEXTS.values())
        assert isinstance(meta["parse_elapsed_ms"], int) and meta["parse_elapsed_ms"] >= 0
        assert meta["parser_version"]

        record = json.loads(pdf_ingestor.tracker_file.read_text(encoding="utf-8"))["a.pdf"]
        assert record["status"] == "completed" and record["error_message"] is None
        assert "complete" in record["_note"]

    def test_incomplete_document_is_flagged(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        doc = pdf_ingestor.ingest(fx.build_mixed_pdf(tmp_path / "mixed.pdf"))
        assert doc.metadata["parse_complete"] is False
        assert doc.metadata["failed_pages"] == [2] and doc.metadata["parsed_page_count"] == 2
        assert doc.metadata["failed_page_details"] == [
            {"page": 2, "status": "no_text", "error": ""}
        ]
        assert "incomplete" in pdf_ingestor.tracker.records["mixed.pdf"]["_note"]

    def test_blank_pages_do_not_mark_document_incomplete(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        meta = pdf_ingestor.ingest(fx.build_pdf_with_blank_page(tmp_path / "b.pdf")).metadata
        assert meta["blank_pages"] == [2] and meta["parse_complete"] is True

    def test_log_does_not_leak_document_body(self, pdf_ingestor: PDFIngestor, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        import logging

        with caplog.at_level(logging.INFO):
            pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert "解析完成" in joined and "总页数=4" in joined and "有效字符数=" in joined
        for sentence in fx.PAGE_TEXTS.values():
            assert sentence not in joined, "日志中不得出现文档正文"


# ---------------------------------------------------------------------------
# 失败场景：返回 None + 明确原因 + 不落盘
# ---------------------------------------------------------------------------
class TestFailures:
    @pytest.mark.parametrize("build, keyword", [
        (fx.build_scanned_pdf, "OCR"),
        (fx.build_encrypted_pdf, "加密"),
        (fx.build_corrupted_pdf, "损坏"),
        (fx.build_fake_pdf, "文件头"),
    ])
    def test_invalid_pdfs(self, pdf_ingestor: PDFIngestor, tmp_path: Path, build, keyword: str):
        name = f"{build.__name__}.pdf"
        assert pdf_ingestor.ingest(build(tmp_path / name)) is None
        record = pdf_ingestor.tracker.records[name]
        assert record["status"] == "failed" and keyword in record["error_message"]
        assert list(pdf_ingestor.txt_dir.iterdir()) == [] and list(pdf_ingestor.md_dir.iterdir()) == []

    def test_missing_file(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        assert pdf_ingestor.ingest(tmp_path / "missing.pdf") is None
        assert pdf_ingestor.tracker.records["missing.pdf"]["status"] == "failed"

    def test_empty_file(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        (tmp_path / "empty.pdf").write_bytes(b"")
        assert pdf_ingestor.ingest(tmp_path / "empty.pdf") is None
        assert "为空" in pdf_ingestor.tracker.records["empty.pdf"]["error_message"]

    def test_wrong_suffix(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        target = fx.build_text_pdf(tmp_path / "a.pdf")
        renamed = target.with_suffix(".epub")
        target.rename(renamed)
        assert pdf_ingestor.ingest(renamed) is None
        assert "格式不匹配" in pdf_ingestor.tracker.records["a.epub"]["error_message"]

    def test_failed_run_overwrites_previous_completed_status(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        """同名文件先成功后被替换为损坏文件：任务状态必须如实变为 failed，而非沿用 completed"""
        name = "a.pdf"
        assert pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / name)) is not None
        (tmp_path / name).write_bytes(b"%PDF-1.7\nbroken")
        assert pdf_ingestor.ingest(tmp_path / name) is None
        assert pdf_ingestor.tracker.records[name]["status"] == "failed"


# ---------------------------------------------------------------------------
# 同名冲突与重复上传
# ---------------------------------------------------------------------------
class TestNameConflicts:
    def _content_b(self):
        return "完全不同的另一份文档内容：古罗马混凝土的使用历史与技术演变。"

    def test_same_name_different_content_does_not_overwrite(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        first = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "报告.pdf"))
        first_md = Path(first.metadata["md_path"])
        original = first_md.read_text(encoding="utf-8")

        # 模拟再次上传【同名但内容不同】的文件：原始文件被覆盖，但已入库语料不得被覆盖
        second = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "报告.pdf", [[self._content_b()]]))

        assert first_md.read_text(encoding="utf-8") == original, "原有语料被覆盖"
        assert second.source_id == f"pdf_报告_{second.metadata['content_hash'][:8]}"
        assert Path(second.metadata["md_path"]).name != first_md.name
        assert len(list(pdf_ingestor.md_dir.glob("*.md"))) == 2 and len(list(pdf_ingestor.txt_dir.glob("*.txt"))) == 2
        assert self._content_b() in Path(second.metadata["txt_path"]).read_text(encoding="utf-8")

    def test_reupload_same_content_is_idempotent(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        for _ in range(2):
            doc = pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "报告.pdf"))
        assert doc.source_id == "pdf_报告"
        assert [p.name for p in pdf_ingestor.md_dir.iterdir()] == ["pdf_报告.md"]
        assert [p.name for p in pdf_ingestor.txt_dir.iterdir()] == ["pdf_报告.txt"]

    def test_epub_corpus_is_never_overwritten(self, pdf_ingestor: PDFIngestor, tmp_path: Path):
        (pdf_ingestor.md_dir / "book_报告.md").write_text("# EPUB 语料", encoding="utf-8")
        pdf_ingestor.ingest(fx.build_text_pdf(tmp_path / "报告.pdf"))
        assert (pdf_ingestor.md_dir / "book_报告.md").read_text(encoding="utf-8") == "# EPUB 语料"
        assert (pdf_ingestor.md_dir / "pdf_报告.md").exists()
