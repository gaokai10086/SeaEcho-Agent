"""
================================================================================
模块名称：PDF 测试样本生成工具 (仅用于自动化测试) 🧪📄
模块路径：app/tests/pdf_test_fixtures.py
核心职责：
    1. 使用 PyMuPDF 生成具有【已知文本与页码】的 PDF 测试样本
    2. 覆盖：多页文本文档 / 中文文档 / 空白页 / 纯扫描型 / 图文混合 / 加密 / 损坏 / 伪 PDF
================================================================================

注意：
    - 本模块生成的均为【自动生成的测试样本】，不等同于真实业务文档。
    - 真实业务 PDF 的测试请使用 test_pdf_integration.py 并通过环境变量 SEA_ECHO_TEST_PDF 指定文件。
"""

import os
from pathlib import Path
from typing import List, Optional, Union

import pymupdf

# PyMuPDF 内置的简体中文字体（无需外部字体文件）
CJK_FONT = "china-s"

# 测试用已知文本（用于断言“检索结果页码来自真实解析元数据”）
PAGE_TEXTS = {
    1: "中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。",
    2: "梁思成先生在山西五台山发现了建于唐代的佛光寺大殿，打破了日本学界的断言。",
    3: "《营造法式》是宋代李诫编修的建筑工程专著，是中国古代最完整的建筑技术书籍。",
    4: "应县木塔建于辽清宁二年，是世界现存最高最古老的纯木结构楼阁式建筑。",
}


def _add_text_page(doc: "pymupdf.Document", paragraphs: List[str], fontsize: int = 11) -> None:
    page = doc.new_page()
    y = 72
    for paragraph in paragraphs:
        page.insert_text((72, y), paragraph, fontname=CJK_FONT, fontsize=fontsize)
        y += fontsize * 1.6


def _add_image_only_page(doc: "pymupdf.Document") -> None:
    """插入仅含图片、没有文字层的页面（模拟扫描页 / 纯图片页）"""
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 120), 0)
    pix.set_rect(pymupdf.IRect(0, 0, 200, 120), (180, 40, 40))
    page.insert_image(pymupdf.Rect(72, 72, 272, 192), pixmap=pix)


def build_text_pdf(path: Path, page_paragraphs: Optional[List[List[str]]] = None) -> Path:
    """生成多页纯文本 PDF；默认生成 4 页，每页对应 PAGE_TEXTS 中的一条已知文本"""
    if page_paragraphs is None:
        page_paragraphs = [[PAGE_TEXTS[i]] for i in sorted(PAGE_TEXTS)]
    doc = pymupdf.open()
    for paragraphs in page_paragraphs:
        _add_text_page(doc, paragraphs)
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_pdf_with_blank_page(path: Path) -> Path:
    """生成 3 页 PDF，其中第 2 页为空白页（无文本、无图片、无矢量）"""
    doc = pymupdf.open()
    _add_text_page(doc, [PAGE_TEXTS[1]])
    doc.new_page()  # 空白页
    _add_text_page(doc, [PAGE_TEXTS[3]])
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_scanned_pdf(path: Path, page_count: int = 2) -> Path:
    """生成纯扫描型 PDF：所有页面只有图片，没有文字层"""
    doc = pymupdf.open()
    for _ in range(page_count):
        _add_image_only_page(doc)
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_mixed_pdf(path: Path) -> Path:
    """生成图文混合 PDF：第 1、3 页有文字层，第 2 页为不可解析的纯图片页"""
    doc = pymupdf.open()
    _add_text_page(doc, [PAGE_TEXTS[1]])
    _add_image_only_page(doc)
    _add_text_page(doc, [PAGE_TEXTS[3]])
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_encrypted_pdf(path: Path, user_password: str = "secret") -> Path:
    """生成需要密码才能打开的加密 PDF"""
    plain = build_text_pdf(Path(str(path) + ".plain.pdf"), [[PAGE_TEXTS[1]]])
    with pymupdf.open(str(plain)) as doc:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw=user_password,
        )
    plain.unlink()
    return Path(path)


def build_corrupted_pdf(path: Path) -> Path:
    """生成文件头合法但正文损坏的 PDF"""
    Path(path).write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n" + os.urandom(512))
    return Path(path)


def build_rich_text_pdf(path: Path) -> Path:
    """
    生成用于全链路测试的“较长”PDF：4 页，每页 = 一条已知句子 (PAGE_TEXTS) + 约 700 字填充段落
    每页正文超过切片粒度 (500 字符)，使页与页之间形成独立的子块，便于验证“检索结果页码”的精确性。
    """
    filler = (
        "中国传统建筑的院落布局讲究中轴对称，前朝后寝，左祖右社。"
        "单体建筑由台基、屋身、屋顶三段构成，出檐深远，翼角起翘。"
        "木构架体系分为抬梁式与穿斗式两大类，墙体仅作围合，不承担承重。"
        "斗拱由斗、拱、昂等构件层层叠加，既承托屋檐，又具有装饰作用。"
    )
    doc = pymupdf.open()
    for number in sorted(PAGE_TEXTS):
        paragraphs = [PAGE_TEXTS[number]]
        while sum(len(p) for p in paragraphs) < 720:
            paragraphs.append(filler)
        _add_text_page(doc, paragraphs, fontsize=10)
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_fake_pdf(path: Path) -> Path:
    """生成扩展名为 .pdf 但内容并非 PDF 的文件"""
    Path(path).write_text("这不是一个 PDF 文件，只是扩展名被改成了 pdf。", encoding="utf-8")
    return Path(path)
