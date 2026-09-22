"""
================================================================================
模块名称：EPUB 电子书专属数据摄入器 (EPUB Ingestor) 📖
模块路径：app/ingestion/epub/ingestor.py
核心职责：
    1. 遵循 BaseIngestor 契约，提供对 .epub 格式的解析能力
    2. 检查本地现有排版资产，避免重复调用 LLM
    3. 调用底层 epub_processor 完成物理抽取、断点排版与图注绑定
    4. 提取知见脉络，生成并注入全书 AI 导读大纲
    5. 打包并交付符合系统标准的 IngestionDocument
================================================================================
"""

import re
from pathlib import Path
from typing import List, Optional

from app.core.config import (
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_INGESTION_RECORD_FILE,
)
from app.core.logger import logger
from app.core.tracker import TaskTracker
from app.ingestion.base import BaseIngestor, IngestionDocument  #  继承base类代码是怎么体现的呢
from app.ingestion.epub.epub_processor import process_epub_dual_outputs
from app.ingestion.epub.llm_processor import EPUBLLMProcessor


class EPUBIngestor(BaseIngestor):
    """EPUB 典籍摄入适配器，实现系统标准 BaseIngestor 契约"""

    def __init__(self):
        self.tracker = TaskTracker(LOCAL_INGESTION_RECORD_FILE)
        self.llm_processor = EPUBLLMProcessor()

    @property
    def supported_suffixes(self) -> List[str]: #  这个函数是什么意思呢
        """声明支持的文件格式后缀"""
        return [".epub"]

    def _inject_ai_guide(self, book_name: str, clean_txt_path: Path, final_md_path: Path) -> str:
        """为书籍生成并注入全局 AI 导读大纲 🧠"""
        with open(clean_txt_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        with open(final_md_path, "r", encoding="utf-8") as f:
            structured_md = f.read()

        # 检查是否已经包含导读，防止重复注入
        if "全书知见重构与导读大纲" in structured_md:
            logger.info(f"ℹ️ 《{book_name}》已存在 AI 导读，跳过生成")
            return structured_md

        logger.info(f"🧭 正在为《{book_name}》提取知见脉络并生成全局 AI 导读...")
        sample_text = raw_text[:4000]
        sample_clean = re.sub(r"!\[.*?\]\(.*?\)", "", sample_text)

        ai_guide = self.llm_processor.generate_book_guide(sample_clean, book_title=book_name)
        ai_guide_clean = re.sub(r"!\[.*?\]\(.*?\)", "", ai_guide).strip()

        combined_md = (
            f"{ai_guide_clean}\n\n"
            f"---\n\n"
            f"# 📜 校对正文\n\n"
            f"{structured_md}"
        )

        with open(final_md_path, "w", encoding="utf-8") as f:
            f.write(combined_md)

        logger.info(f"✅ 《{book_name}》全局 AI 导读注入完成！")
        return combined_md

    def ingest(self, file_path: Path, max_chars_test: Optional[int] = None) -> Optional[IngestionDocument]:
        """
        标准基类接口实现：处理单本 EPUB，返回标准 IngestionDocument 📖
        """
        book_name = file_path.stem
        epub_filename = file_path.name

        clean_txt_path = LOCAL_CORPUS_TXT / f"{book_name}.txt"
        final_md_path = LOCAL_CORPUS_MD / f"book_{book_name}.md"

        try:
            # 1. 检查是否存在成品排版资产
            if final_md_path.exists() and final_md_path.stat().st_size > 0:
                logger.info(f"⏩ 发现终极排版资产 [{final_md_path.name}] 已就绪，直接复用")
                with open(final_md_path, "r", encoding="utf-8") as f:
                    final_md_content = f.read()
            else:
                self.tracker.update_status(epub_filename, status="cleaning")
                success, txt_name, md_name, img_cnt = process_epub_dual_outputs(
                    epub_path=file_path,
                    txt_output_dir=LOCAL_CORPUS_TXT,
                    md_output_dir=LOCAL_CORPUS_MD,
                    max_chars=max_chars_test,
                    max_workers=3,
                )
                if not success:
                    self.tracker.update_status(epub_filename, status="failed", error_message="解析或排版失败")
                    return None

                final_md_content = self._inject_ai_guide(book_name, clean_txt_path, final_md_path)

            self.tracker.update_status(epub_filename, status="completed")

            # 2. 组装符合系统标准的 IngestionDocument 契约对象
            return IngestionDocument(
                source_id=f"epub_{book_name}",
                source_type="epub",
                title=book_name,
                raw_text=final_md_content,
                metadata={
                    "origin_file": str(file_path),
                    "txt_path": str(clean_txt_path),
                    "md_path": str(final_md_path),
                    "format": "markdown",
                },
            )

        except Exception as e:
            logger.error(f"❌ 处理书籍《{book_name}》异常: {e}")
            self.tracker.update_status(epub_filename, status="failed", error_message=str(e))
            return None