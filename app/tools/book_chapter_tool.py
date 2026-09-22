"""
================================================================================
模块名称：书籍全章结构化读取工具 📖
模块路径：app/tools/book_chapter_tool.py
核心职责：
    1. 定位本地语料库中的书籍 Markdown 文件
    2. 基于二级/三级标题精准截取目标章节的所有段落与配图
    3. 绕过向量相似度切片，提供完整的章节内容上下文
================================================================================
"""

import re
from pathlib import Path
from langchain_core.tools import tool
from app.core.config import LOCAL_CORPUS_MD
from app.core.logger import logger


@tool
def read_book_chapter_content(book_title: str, chapter_keyword: str) -> str:
    """
    按书籍名称和章节关键词（如“第一章”或“石窟艺术的源头”）精准读取该章节的完整段落与配图。
    当用户明确要求阅读或查看某一整章的内容时使用此工具。

    参数:
        book_title: 书籍名称（例如：中国石窟简史）
        chapter_keyword: 章节标识（例如：第一章 或 1）
    """
    corpus_dir = Path(LOCAL_CORPUS_MD)
    target_file = None

    # 匹配目标书籍文件
    clean_title = book_title.replace("《", "").replace("》", "").strip()
    for f in corpus_dir.glob("*.md"):
        if clean_title in f.stem:
            target_file = f
            break

    if not target_file:
        return f"⚠️ 未在知识库中找到书籍《{clean_title}》的 Markdown 语料。"

    try:
        content = target_file.read_text(encoding="utf-8")
    except Exception as e:
        logger.error(f"读取文件失败: {e}")
        return f"⚠️ 读取书籍文件异常: {e}"

    # 按 Markdown 标题切分章节（匹配 # 或 ## 级别的章节标题）
    lines = content.splitlines()
    capturing = False
    chapter_lines = []

    # 章节定位正则，如匹配包含“第一章”、“第1章”或指定关键词的标题
    target_pattern = re.compile(rf"^(#{{1,3}})\s+.*({re.escape(chapter_keyword)}).*")
    next_chapter_pattern = re.compile(r"^(#{{1,2}})\s+第[一二三四五六七八九十0-9]+章")

    for line in lines:
        stripped = line.strip()

        # 探测章节起始
        if not capturing and target_pattern.match(stripped):
            capturing = True
            chapter_lines.append(line)
            continue

        # 探测下一章起始，截断读取
        if capturing and next_chapter_pattern.match(stripped):
            # 避免将当前章的二级子标题误判为下一章
            if not target_pattern.match(stripped):
                break

        if capturing:
            chapter_lines.append(line)

    if not chapter_lines:
        return f"⚠️ 在《{clean_title}》中未定位到与“{chapter_keyword}”相符的章节标记。"

    logger.info(f"📖 成功抽取《{clean_title}》{chapter_keyword}，共 {len(chapter_lines)} 行。")
    return "\n".join(chapter_lines)