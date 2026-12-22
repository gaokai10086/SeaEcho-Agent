"""
================================================================================
模块名称：PDF 页码元数据传递单元测试 (切片层) 🧪🔖
模块路径：app/tests/test_pdf_page_metadata.py
核心目标：验证页码从 IngestionDocument ➔ 父块 ➔ 子块 的传递
    1. 父块与子块各自携带 page_start / page_end，且来自解析标记而非模型推测
    2. 跨页子块记录正确的页码范围
    3. 页码标记不进入任何块的正文 (不污染 Embedding 内容)
    4. 空白页 / 未解析页不影响其余页面的页码正确性
    5. 离线扫描 pdf_*.md 语料时产出与在线路径一致的页码元数据
    6. EPUB / 图文文档仍走原切分算法，行为不受影响 (回归)
================================================================================
"""

import random
from pathlib import Path

import pytest

from app.core.constants import AssetType
from app.ingestion.base import IngestionDocument
from app.ingestion.pdf.ingestor import PDFIngestor
from app.ingestion.pdf.markers import format_page_marker
from app.rag.data_loader import HierarchicalDocSplitter
from app.tests import pdf_test_fixtures as fx


def _long_pdf(tmp_path: Path, name: str = "长文档.pdf", page_count: int = 12, seed: int = 7,
              blank_after: tuple = ()) -> Path:
    """生成多段落的中文长文档 (每页约 1000+ 字符)，用于产生跨页子块；blank_after 指定其后插入空白页的页码"""
    import pymupdf

    random.seed(seed)
    clauses = ("中国古代建筑以木构架为主要承重结构", "斗拱是其中最关键的力学构件", "梁思成先生在山西五台山发现了佛光寺大殿",
               "营造法式是宋代李诫编修的建筑工程专著", "应县木塔是世界现存最高的纯木结构楼阁式建筑", "紫禁城的院落序列体现了礼制秩序")
    doc = pymupdf.open()
    for number in range(1, page_count + 1):
        if number in blank_after:
            doc.new_page()  # 空白页 (无文本、无图片、无矢量)
            continue
        page = doc.new_page()
        y = 60
        while y < 740:
            paragraph = "，".join(random.choice(clauses) for _ in range(random.randint(2, 6))) + "。"
            for i in range(0, len(paragraph), 36):
                page.insert_text((60, y), paragraph[i:i + 36], fontname="china-s", fontsize=10)
                y += 14
            y += 8
    doc.save(str(tmp_path / name))
    doc.close()
    return tmp_path / name


@pytest.fixture()
def splitter() -> HierarchicalDocSplitter:
    return HierarchicalDocSplitter()


@pytest.fixture()
def ingest(pdf_ingestor: PDFIngestor):
    def _run(path: Path):
        doc = pdf_ingestor.ingest(path)
        assert doc is not None
        return doc
    return _run


class TestPageMetadata:
    def test_every_chunk_has_real_page_numbers(self, splitter, ingest, tmp_path: Path):
        parent, children = splitter.split_ingestion_document(ingest(_long_pdf(tmp_path)))
        assert parent.metadata["is_parent"] is True
        assert parent.metadata["page_start"] == 1
        assert all(c.metadata["page_start"] is not None and c.metadata["page_end"] is not None for c in children)
        assert all(c.metadata["parent_id"] == parent.metadata["doc_id"] for c in children)
        assert all(c.metadata["source"] == "pdf_长文档" and c.metadata["asset_type"] == "pdf" for c in children)

    def test_known_page_text_maps_to_known_page(self, splitter, ingest, tmp_path: Path):
        """PAGE_TEXTS[n] 只出现在第 n 页，包含它的子块页码范围必须覆盖 n (页码来自解析元数据)"""
        _, children = splitter.split_ingestion_document(ingest(fx.build_text_pdf(tmp_path / "a.pdf")))
        assert len(children) == 1  # 短文档合并为一个跨页子块
        chunk = children[0]
        assert (chunk.metadata["page_start"], chunk.metadata["page_end"]) == (1, 4)
        for number, sentence in fx.PAGE_TEXTS.items():
            chunk = next(c for c in children if sentence in c.page_content)
            assert chunk.metadata["page_start"] <= number <= chunk.metadata["page_end"]

    def test_cross_page_chunk_range_is_exact(self, splitter, ingest, tmp_path: Path):
        _, children = splitter.split_ingestion_document(ingest(_long_pdf(tmp_path, page_count=6)))
        cross_page = [c for c in children if c.metadata["page_end"] > c.metadata["page_start"]]
        assert cross_page, "长文档应产生跨页子块"

        for chunk in cross_page:
            start, end = chunk.metadata["page_start"], chunk.metadata["page_end"]
            assert end - start <= 1, "子块最长 500 字符，不应跨越三页以上"

    def test_chunk_text_matches_its_page_range(self, splitter, ingest, tmp_path: Path):
        """子块正文的头尾必须真实落在其页码范围对应的页面正文内"""
        doc = ingest(_long_pdf(tmp_path))
        pages = dict(splitter._parse_page_markers(doc.raw_text))
        _, children = splitter.split_ingestion_document(doc)
        for chunk in children:
            start, end = chunk.metadata["page_start"], chunk.metadata["page_end"]
            span = "\n\n".join(pages[n] for n in range(start, end + 1))
            body = chunk.page_content
            # 递归切片可能在块边界剥离分隔符，故用头尾锚点校验
            assert body[:20] in span and body[-20:] in span, f"子块页码 {start}-{end} 与正文不符"

    def test_parent_chunk_page_range(self, splitter, ingest, tmp_path: Path):
        parent, _ = splitter.split_ingestion_document(ingest(_long_pdf(tmp_path)))
        assert parent.page_content.startswith("# 长文档\n\n")
        assert parent.metadata["page_start"] == 1
        assert parent.metadata["page_end"] >= 1
        assert parent.metadata["page_count"] == 12
        assert "<!--" not in parent.page_content

    def test_page_markers_never_enter_chunk_content(self, splitter, ingest, tmp_path: Path):
        parent, children = splitter.split_ingestion_document(ingest(_long_pdf(tmp_path)))
        for chunk in [parent, *children]:
            assert "<!--" not in chunk.page_content and "page:" not in chunk.page_content

    def test_blank_pages_do_not_shift_page_numbers(self, splitter, ingest, tmp_path: Path):
        """第 4、5 页为空白：其后的子块页码必须是 6 及以后，空白页本身不产生任何子块"""
        doc = ingest(_long_pdf(tmp_path, page_count=8, blank_after=(4, 5)))
        assert doc.metadata["blank_pages"] == [4, 5] and doc.metadata["page_count"] == 8
        _, children = splitter.split_ingestion_document(doc)
        assert children[-1].metadata["page_end"] == 8
        assert all(c.metadata["page_start"] != 4 for c in children)
        late = [c for c in children if c.metadata["page_start"] > 4]
        assert late and all(c.metadata["page_start"] >= 6 for c in late)

    def test_unparsed_page_keeps_other_pages_correct(self, splitter, ingest, tmp_path: Path):
        doc = ingest(fx.build_mixed_pdf(tmp_path / "m.pdf"))
        assert doc.metadata["failed_pages"] == [2]
        _, children = splitter.split_ingestion_document(doc)
        chunk = next(c for c in children if fx.PAGE_TEXTS[3] in c.page_content)
        assert chunk.metadata["page_start"] <= 3 <= chunk.metadata["page_end"] <= 3
        assert all(c.metadata["parse_complete"] is False for c in children)  # 子块感知文档解析不完整

    def test_document_level_metadata_propagates(self, splitter, ingest, tmp_path: Path):
        doc = ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        parent, children = splitter.split_ingestion_document(doc)
        assert parent.metadata["page_count"] == 4 and parent.metadata["parser"] == "pymupdf"
        assert children[0].metadata["page_count"] == 4 and children[0].metadata["parse_complete"] is True


class TestOfflinePath:
    def test_markdown_file_on_disk_yields_same_page_metadata(self, splitter, ingest, tmp_path: Path):
        doc = ingest(fx.build_text_pdf(tmp_path / "a.pdf"))
        online_parent, online_children = splitter.split_ingestion_document(doc)
        offline_parent, offline_children = splitter.parse_markdown_file(Path(doc.metadata["md_path"]))

        assert offline_parent.metadata["page_start"] == online_parent.metadata["page_start"] == 1
        assert offline_parent.metadata["page_count"] == online_parent.metadata["page_count"] == 4
        assert [(c.metadata["page_start"], c.metadata["page_end"]) for c in offline_children] == \
               [(c.metadata["page_start"], c.metadata["page_end"]) for c in online_children]


class TestEpubRegression:
    @staticmethod
    def _epub_like_document() -> IngestionDocument:
        """构造与 EPUBIngestor 产出结构一致的文档 (AI 导读 + 分割线 + 校对正文 + 插图)"""
        body = "\n\n".join(f"第{i}章正文。" * 40 for i in range(1, 6))
        body += "\n\n![图1-1 示意图](/data/images/《测试书》/0001.jpeg)\n\n结尾段落。"
        return IngestionDocument(
            source_id="epub_测试书", source_type="epub", title="测试书",
            raw_text="# 🧠 全书知见重构与导读大纲\n\n导读内容。\n\n---\n\n# 📜 校对正文\n\n" + body,
            media_assets=[],
            metadata={"format": "markdown", "origin_file": "/x.epub"},
        )

    def test_epub_document_uses_spatial_splitter_without_page_fields(self, splitter):
        parent, children = splitter.split_ingestion_document(self._epub_like_document())
        assert parent.metadata["asset_type"] == "book" and parent.metadata["layer"] == "parent_guide"
        assert "page_start" not in parent.metadata and "page_count" not in parent.metadata
        assert all("page_start" not in c.metadata and "page_count" not in c.metadata for c in children)
        assert "full_guide_content" in parent.metadata
        assert all(c.metadata["paragraph_idx"] == c.metadata["chunk_index"] for c in children)
        assert any(c.metadata["image_paths"] for c in children)

    def test_epub_output_is_identical_to_pre_change_algorithm(self, splitter):
        """对 EPUB 文档，主入口的输出必须与图文算法 (_split_spatial_document) 完全一致"""
        doc = self._epub_like_document()
        via_entry, via_entry_children = splitter.split_ingestion_document(doc)
        direct = splitter._split_spatial_document(doc, via_entry.metadata["doc_id"], AssetType.BOOK)
        assert via_entry == direct[0] and via_entry_children == direct[1]


class TestRetrievalFormatting:
    def test_pdf_location_line_uses_metadata_pages(self):
        from app.rag.service import PodcastRAGService

        fmt = PodcastRAGService._format_pdf_location
        assert fmt({"page_start": 12, "page_end": 12, "page_count": 320}) == "📄 页码: 第 12 页 | 全文档共 320 页"
        assert fmt({"page_start": 12, "page_end": 13}) == "📄 页码: 第 12-13 页"
        assert "未知" in fmt({})
        assert "解析不完整" in fmt({"page_start": 1, "page_end": 1, "parse_complete": False})

    def test_format_docs_renders_pdf_pages_and_leaves_other_types_untouched(self):
        from langchain_core.documents import Document

        from app.rag.service import PodcastRAGService

        docs = [
            Document(page_content="正文", metadata={"asset_title": "中国建筑史", "asset_type": "pdf",
                                                   "page_start": 12, "page_end": 13, "page_count": 320}),
            Document(page_content="正文", metadata={"asset_title": "深度工作", "asset_type": "book", "paragraph_idx": 3}),
            Document(page_content="正文", metadata={"asset_title": "节目", "asset_type": "podcast", "time_str": "08:25"}),
        ]
        text = PodcastRAGService._format_docs(docs)
        assert "(pdf) | 📄 页码: 第 12-13 页 | 全文档共 320 页" in text
        assert "(book) | 📖 段落标记: #3" in text
        assert "(podcast) | 🕒 时间轴: [08:25]" in text
