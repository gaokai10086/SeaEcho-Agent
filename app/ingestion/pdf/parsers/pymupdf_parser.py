"""
================================================================================
模块名称：PyMuPDF 底层 PDF 文本抽取引擎适配器 (PyMuPDF Parser) 📄🔍
模块路径：app/ingestion/pdf/parsers/pymupdf_parser.py
核心职责：
    1. PDF 文件物理预检：文件头、可打开性、加密状态、有效页数
    2. 逐页文本抽取：保留物理页码、页面正文、页面解析状态、有效字符数
    3. 与业务编排层解耦：本模块只与 PyMuPDF 交互，不负责持久化与 IngestionDocument 组装
================================================================================

页面状态说明：
    - ok       : 正常提取到有效文本
    - blank    : 空白页（既无文本，也无图片或矢量绘制内容）
    - no_text  : 无文本但含图片/矢量内容（疑似扫描页或纯图片页，当前版本不支持 OCR）
    - error    : 该页提取过程抛出异常

本版本只面向“带有有效文字层的原生文本型 PDF”，不实现 OCR、版面分析与双栏阅读顺序恢复。
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import pymupdf

# 页面解析状态常量
PAGE_OK = "ok"
PAGE_BLANK = "blank"
PAGE_NO_TEXT = "no_text"
PAGE_ERROR = "error"

# 无法产出文本的页面状态（计入 failed_pages，用于标记解析不完整）
FAILED_PAGE_STATUSES = frozenset({PAGE_NO_TEXT, PAGE_ERROR})

# PDF 文件头魔数（PDF 规范允许文件头前存在少量填充，故在首部范围内检索）
_PDF_MAGIC = b"%PDF-"
_PDF_MAGIC_SCAN_RANGE = 1024

# 清理控制字符（保留换行符与制表符），避免提取文本中夹杂不可见噪声
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# 行内的空白字符连续串（含不间断空格等 Unicode 空白）压缩为单个空格
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\u00a0\u2002-\u200a\u202f\u205f]+")


class PDFParseError(Exception):
    """PDF 预检或解析失败（message 为可直接展示给用户的明确原因）"""


@dataclass
class PDFPage:
    """单页解析结果"""
    page_number: int          # PDF 物理页码，从 1 开始
    text: str = ""            # 页面正文（已清理明显无意义的空白字符）
    status: str = PAGE_ERROR  # 页面解析状态
    char_count: int = 0       # 有效文本字符数（去除首尾空白后）
    error: str = ""           # 状态为 error 时的异常摘要


@dataclass
class PDFParseResult:
    """整份 PDF 的解析结果"""
    page_count: int                                   # PDF 物理总页数
    pages: List[PDFPage] = field(default_factory=list)  # 已解析页面（按页码升序）
    content_hash: str = ""                            # 原始文件内容 SHA-256
    truncated: bool = False                           # 是否因 max_chars 截断而未解析全部页面

    @property
    def parsed_pages(self) -> List[PDFPage]:
        """状态为 ok 的页面"""
        return [p for p in self.pages if p.status == PAGE_OK]

    @property
    def parsed_page_count(self) -> int:
        return len(self.parsed_pages)

    @property
    def failed_pages(self) -> List[int]:
        """无法提取文本的页码（扫描页/图片页或提取异常页）"""
        return [p.page_number for p in self.pages if p.status in FAILED_PAGE_STATUSES]

    @property
    def blank_pages(self) -> List[int]:
        return [p.page_number for p in self.pages if p.status == PAGE_BLANK]

    @property
    def error_pages(self) -> List[PDFPage]:
        return [p for p in self.pages if p.status == PAGE_ERROR]

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def has_text(self) -> bool:
        return self.parsed_page_count > 0

    @property
    def has_visual_content(self) -> bool:
        """是否存在无文本但含图片/矢量内容的页面（用于判断是否疑似扫描型 PDF）"""
        return any(p.status == PAGE_NO_TEXT for p in self.pages)


def compute_file_hash(file_path: Path) -> str:
    """流式计算文件内容的 SHA-256（用于区分同名不同内容的文档）"""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_pdf(file_path: Path) -> int:
    """
    PDF 文件预检 🛡️
    依次确认：文件头合法 ➔ 可以打开 ➔ 未加密 ➔ 为标准 PDF ➔ 页数有效
    :return: PDF 物理总页数
    :raises PDFParseError: 任一检查不通过时抛出，message 为明确失败原因
    """
    with open(file_path, "rb") as f:
        head = f.read(_PDF_MAGIC_SCAN_RANGE)
    if _PDF_MAGIC not in head:
        raise PDFParseError("文件头不是有效的 PDF 格式（缺少 %PDF- 标识），请确认文件为真实 PDF 文档")

    try:
        with pymupdf.open(str(file_path)) as doc:
            if doc.needs_pass:
                raise PDFParseError("PDF 已加密，需要密码才能打开；当前版本不支持解析加密 PDF")
            if doc.is_encrypted:
                raise PDFParseError("PDF 设置了权限加密（所有者密码）；当前版本不支持解析加密 PDF")
            if not doc.is_pdf:
                raise PDFParseError("文件不是标准 PDF 文档")
            page_count = doc.page_count
    except PDFParseError:
        raise
    except pymupdf.FileDataError as e:
        raise PDFParseError(f"PDF 文件已损坏或格式非法，无法打开: {e}") from e
    except Exception as e:
        raise PDFParseError(f"PDF 文件无法打开（{e.__class__.__name__}: {e}）") from e

    if page_count <= 0:
        raise PDFParseError("PDF 页数为 0，没有可解析的内容")
    return page_count


def _clean_block_text(raw: str) -> str:
    """
    清理单个文本块中明显无意义的空白与控制字符 🧹
    - 不删除任何正文字符，只做空白归一化
    - 块内保留换行，块与块之间由调用方以空行分隔，尽可能保持段落结构
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)

    lines = []
    for line in text.split("\n"):
        line = _INLINE_WHITESPACE_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _extract_page_text(page: "pymupdf.Page") -> str:
    """按文本块提取页面正文，块间以空行分隔，保持页面原始顺序"""
    paragraphs: List[str] = []
    for block in page.get_text("blocks"):
        # block 结构: (x0, y0, x1, y1, text, block_no, block_type)；block_type 0 为文本块
        if len(block) < 7 or block[6] != 0:
            continue
        paragraph = _clean_block_text(block[4] or "")
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)


def _page_has_visual_content(page: "pymupdf.Page") -> bool:
    """判断页面是否含图片或矢量绘制内容（用于区分“扫描/图片页”与“空白页”）"""
    if page.get_images():
        return True
    try:
        return bool(page.get_drawings())
    except Exception:
        # 矢量检测失败不影响主流程，仅按“无矢量内容”处理
        return False


def extract_pages(file_path: Path, max_chars: Optional[int] = None) -> PDFParseResult:
    """
    逐页提取 PDF 文本 📖
    :param file_path: 本地 PDF 文件路径
    :param max_chars: 测试用字符上限；累计有效字符达到该值后停止解析并标记 truncated
    :return: PDFParseResult（逐页结果与文档级统计）
    :raises PDFParseError: 预检失败时抛出
    """
    page_count = inspect_pdf(file_path)
    content_hash = compute_file_hash(file_path)
    result = PDFParseResult(page_count=page_count, content_hash=content_hash)

    with pymupdf.open(str(file_path)) as doc:
        for index in range(doc.page_count):
            page_number = index + 1
            page_result = PDFPage(page_number=page_number)

            try:
                page = doc.load_page(index)
                text = _extract_page_text(page)
                if text.strip():
                    page_result.status = PAGE_OK
                    page_result.text = text
                elif _page_has_visual_content(page):
                    page_result.status = PAGE_NO_TEXT
                else:
                    page_result.status = PAGE_BLANK
            except Exception as e:  # 单页异常隔离：记录页码与原因，不中断整份文档
                page_result.status = PAGE_ERROR
                page_result.error = f"{e.__class__.__name__}: {e}"[:300]

            page_result.char_count = len(page_result.text.strip())
            result.pages.append(page_result)

            if max_chars is not None and result.total_chars >= max_chars:
                result.truncated = index + 1 < doc.page_count
                break

    return result
