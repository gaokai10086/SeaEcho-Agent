"""
================================================================================
模块名称：PDF 语料页码标记格式契约 (Page Marker Contract) 📄🔖
模块路径：app/ingestion/pdf/markers.py
核心职责：
    1. 声明 PDF Markdown 语料中物理页码标记的唯一格式：<!-- page: N -->
    2. 供 PDFIngestor（写入标记）与 HierarchicalDocSplitter（解析标记）共同引用，
       保证“写入方”与“读取方”对格式的理解始终一致
================================================================================

说明：
    - 页码 N 为 PDF 物理页码，从 1 开始。
    - 标记只用于承载页码元数据，切片器会在计算 Embedding 文本前剥离标记，
      避免无意义字符污染向量空间。
"""

import re

# 单页标记模板（Markdown 注释形式，渲染后不可见，不影响阅读）
PAGE_MARKER_TEMPLATE: str = "<!-- page: {page_number} -->"

# 标记解析正则（容忍标记内部的多余空白）
PAGE_MARKER_PATTERN = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")


def format_page_marker(page_number: int) -> str:
    """生成指定物理页码的 Markdown 标记"""
    return PAGE_MARKER_TEMPLATE.format(page_number=page_number)
