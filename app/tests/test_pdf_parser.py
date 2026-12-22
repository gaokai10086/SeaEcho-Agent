"""
================================================================================
模块名称：PyMuPDF 解析引擎单元测试 🧪📄
模块路径：app/tests/test_pdf_parser.py
核心目标：
    1. 验证 PDF 预检：不存在 / 空文件 / 非法后缀 / 伪 PDF / 损坏 / 加密 / 零页
    2. 验证逐页提取：页码从 1 开始、页面顺序、中文内容、空白页与扫描页的状态区分
    3. 验证 max_chars 截断语义

注意：本文件使用的全部是【自动生成的测试样本】(见 pdf_test_fixtures.py)，
     不代表真实业务 PDF 的解析效果；真实文档请运行 test_pdf_integration.py。
================================================================================
"""

from pathlib import Path

import pytest

from app.ingestion.base import BaseIngestor
from app.ingestion.pdf.parsers import pymupdf_parser
from app.ingestion.pdf.ingestor import PDFIngestor
from app.ingestion.pdf.parsers.pymupdf_parser import (
    PAGE_BLANK,
    PAGE_NO_TEXT,
    PAGE_OK,
    PDFParseError,
    compute_file_hash,
    extract_pages,
    inspect_pdf,
)
from app.tests import pdf_test_fixtures as fx

# ---------------------------------------------------------------------------
# 基类通用校验 (PDFIngestor 直接继承)
# ---------------------------------------------------------------------------
class TestBaseValidation:
    def test_missing_file(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            PDFIngestor().validate_file(tmp_path / "不存在.pdf", ".pdf")

    def test_empty_file(self, tmp_path: Path):
        target = tmp_path / "empty.pdf"
        target.write_bytes(b"")
        with pytest.raises(ValueError, match="为空"):
            PDFIngestor().validate_file(target, ".pdf")

    def test_wrong_suffix(self, tmp_path: Path):
        target = fx.build_text_pdf(tmp_path / "sample.pdf")
        with pytest.raises(ValueError, match="格式不匹配"):
            PDFIngestor().validate_file(target, ".epub")
        assert PDFIngestor().validate_file(target, ".PDF") is True  # 后缀比较不区分大小写


# ---------------------------------------------------------------------------
# 预检：inspect_pdf
# ---------------------------------------------------------------------------
class TestInspectPdf:
    def test_valid_pdf_returns_page_count(self, tmp_path: Path):
        assert inspect_pdf(fx.build_text_pdf(tmp_path / "a.pdf")) == 4

    def test_fake_pdf_rejected(self, tmp_path: Path):
        with pytest.raises(PDFParseError, match="文件头"):
            inspect_pdf(fx.build_fake_pdf(tmp_path / "fake.pdf"))

    def test_corrupted_pdf_rejected(self, tmp_path: Path):
        with pytest.raises(PDFParseError, match="损坏"):
            inspect_pdf(fx.build_corrupted_pdf(tmp_path / "bad.pdf"))

    def test_encrypted_pdf_rejected_without_password(self, tmp_path: Path):
        with pytest.raises(PDFParseError, match="加密"):
            inspect_pdf(fx.build_encrypted_pdf(tmp_path / "enc.pdf"))

    def test_zero_page_pdf_rejected(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """PyMuPDF 本身无法保存零页文档，这里用桩对象验证预检对 page_count <= 0 的拦截"""
        import contextlib

        import pymupdf

        class EmptyDoc:
            needs_pass = False
            is_encrypted = False
            is_pdf = True
            page_count = 0

        @contextlib.contextmanager
        def fake_open(*args, **kwargs):
            yield EmptyDoc()

        monkeypatch.setattr(pymupdf, "open", fake_open)
        stub = tmp_path / "stub.pdf"
        stub.write_bytes(b"%PDF-1.7\n")
        with pytest.raises(PDFParseError, match="页数为 0"):
            inspect_pdf(stub)

    def test_content_hash_is_sha256_of_file(self, tmp_path: Path):
        target = fx.build_text_pdf(tmp_path / "a.pdf")
        digest = compute_file_hash(target)
        assert len(digest) == 64 and digest == compute_file_hash(target)
        assert digest != compute_file_hash(fx.build_text_pdf(tmp_path / "b.pdf", [[fx.PAGE_TEXTS[2]]]))


# ---------------------------------------------------------------------------
# 逐页提取：extract_pages
# ---------------------------------------------------------------------------
class TestExtractPages:
    def test_single_page_pdf(self, tmp_path: Path):
        target = fx.build_text_pdf(tmp_path / "single.pdf", [[fx.PAGE_TEXTS[1]]])
        result = extract_pages(target)
        assert result.page_count == 1 and len(result.pages) == 1
        page = result.pages[0]
        assert page.page_number == 1 and page.status == PAGE_OK
        assert fx.PAGE_TEXTS[1] in page.text
        assert page.char_count == len(fx.PAGE_TEXTS[1])

    def test_multi_page_order_and_page_numbers(self, tmp_path: Path):
        result = extract_pages(fx.build_text_pdf(tmp_path / "multi.pdf"))
        assert [p.page_number for p in result.pages] == [1, 2, 3, 4]
        for number, page in enumerate(result.pages, start=1):
            assert page.status == PAGE_OK
            assert fx.PAGE_TEXTS[number] in page.text, "页面顺序或页码与原文不一致"

    def test_chinese_text_extracted_correctly(self, tmp_path: Path):
        result = extract_pages(fx.build_text_pdf(tmp_path / "zh.pdf"))
        assert all(p.text.strip() == fx.PAGE_TEXTS[p.page_number] for p in result.pages)
        assert result.total_chars == sum(len(t) for t in fx.PAGE_TEXTS.values())

    def test_paragraph_structure_preserved(self, tmp_path: Path):
        paragraphs = ["第一段第一句。第一段第二句。", "第二段独立成段。", "第三段内容。"]
        result = extract_pages(fx.build_text_pdf(tmp_path / "para.pdf", [paragraphs]))
        # 段与段之间保留空行分隔，未被压扁成一行
        assert result.pages[0].text == "\n\n".join(paragraphs)

    def test_blank_page_is_distinct_from_failed_page(self, tmp_path: Path):
        result = extract_pages(fx.build_pdf_with_blank_page(tmp_path / "blank.pdf"))
        assert [p.status for p in result.pages] == [PAGE_OK, PAGE_BLANK, PAGE_OK]
        assert result.blank_pages == [2]
        assert result.failed_pages == []          # 空白页不算解析失败
        assert result.parsed_page_count == 2

    def test_scanned_pdf_has_no_text(self, tmp_path: Path):
        result = extract_pages(fx.build_scanned_pdf(tmp_path / "scan.pdf"))
        assert result.has_text is False and result.has_visual_content is True
        assert result.failed_pages == [1, 2]
        assert all(p.status == PAGE_NO_TEXT for p in result.pages)

    def test_mixed_pdf_marks_unparseable_page(self, tmp_path: Path):
        result = extract_pages(fx.build_mixed_pdf(tmp_path / "mixed.pdf"))
        assert result.page_count == 3
        assert result.parsed_page_count == 2
        assert result.failed_pages == [2]
        assert result.has_text is True

    def test_page_exception_is_isolated(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """单页提取抛异常时记录页码与原因，不中断其余页面"""
        target = fx.build_text_pdf(tmp_path / "a.pdf")
        original = pymupdf_parser._extract_page_text
        calls = {"n": 0}

        def flaky(page):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated page failure")
            return original(page)

        monkeypatch.setattr(pymupdf_parser, "_extract_page_text", flaky)
        result = extract_pages(target)
        assert result.parsed_page_count == 3
        assert result.failed_pages == [2]
        assert "RuntimeError: simulated page failure" in result.pages[1].error
        assert result.pages[2].status == PAGE_OK

    def test_control_and_inline_whitespace_cleaned_without_dropping_content(self):
        from app.ingestion.pdf.parsers.pymupdf_parser import _clean_block_text

        raw = "甲\x00乙\u00a0\u00a0丙\t\t丁\r\n\r\n\n戊  \x0c"
        # \x00 等控制字符直接删除；行内连续空白 (含不间断空格、制表符) 压缩为单个空格；空行丢弃
        assert _clean_block_text(raw) == "甲乙 丙 丁\n戊"
        assert _clean_block_text("保留\n段内换行") == "保留\n段内换行"

    def test_max_chars_truncation(self, tmp_path: Path):
        full = extract_pages(fx.build_text_pdf(tmp_path / "a.pdf"))
        limited = extract_pages(fx.build_text_pdf(tmp_path / "b.pdf"), max_chars=10)
        assert full.truncated is False and len(full.pages) == 4
        assert limited.truncated is True and len(limited.pages) == 1  # 首页即达上限，停止解析
        assert limited.page_count == 4  # 物理总页数仍完整

    def test_max_chars_not_truncated_when_all_pages_parsed(self, tmp_path: Path):
        result = extract_pages(fx.build_text_pdf(tmp_path / "a.pdf"), max_chars=10_000)
        assert result.truncated is False

    def test_document_object_released_after_extract(self, tmp_path: Path):
        """解析结束后不应残留未关闭的 PyMuPDF Document 对象"""
        import gc

        import pymupdf

        extract_pages(fx.build_text_pdf(tmp_path / "a.pdf"))
        gc.collect()
        leaked = [
            obj for obj in gc.get_objects()
            if isinstance(obj, pymupdf.Document) and not obj.is_closed
        ]
        assert leaked == [], f"检测到未释放的 PDF Document 对象: {leaked}"
