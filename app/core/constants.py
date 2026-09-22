"""
================================================================================
模块名称：全局常量与强类型枚举库 🏷️
模块路径：app/core/constants.py
================================================================================
"""

from enum import Enum


class AssetType(str, Enum):
    """
    知识库资产类型强类型枚举 🏷️
    继承 (str, Enum)，既具备类型安全，又天然是合法字符串，具备原生 JSON 序列化能力
    """
    UNKNOWN = "unknown"
    BOOK = "book"        # 静态书籍 / EPUB 典籍
    PODCAST = "podcast"  # 播客音轨 / ASR 转写 (含时间戳)
    PAPER = "pdf"      # 学术研报 / PDF 文档
    VIDEO = "video"      # 视频资料
    WEBPAGE = "web"  # 网页碎片