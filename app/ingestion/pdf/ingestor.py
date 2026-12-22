"""
================================================================================
模块名称：PDF 文档专属数据摄入器 (PDF Ingestor) 📄
模块路径：app/ingestion/pdf/ingestor.py
核心职责：
    1. 遵循 BaseIngestor 契约，提供对 .pdf 格式的解析能力（当前面向带有效文字层的原生文本型 PDF）
    2. 业务流程编排：文件校验 ➔ PyMuPDF 逐页解析 ➔ 内容标准化 ➔ TXT / Markdown 持久化
    3. 混合型 PDF 处理：记录无法解析的页码并显式标记“解析不完整”，绝不静默标记为完整成功
    4. 同名冲突保护：同名但内容不同的文档写入带内容哈希后缀的独立语料文件，互不覆盖
    5. 打包并交付符合系统标准的 IngestionDocument，并把页码标记透传给下游切片器
================================================================================

说明：
    - 本模块不调用 LLM，不改写、不总结原文，只做文本抽取与空白字符归一化。
    - 底层与 PyMuPDF 的交互全部封装在 parsers/pymupdf_parser.py，便于后续替换或扩充解析引擎。
    - max_chars_test 为冒烟测试参数：达到字符上限后停止解析且【不落盘】，避免截断文件被误认为有效语料。
"""

import os
import time
import uuid
from pathlib import Path
from typing import List, Optional

import pymupdf

from app.core.config import (
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_INGESTION_RECORD_FILE,
)
from app.core.logger import logger
from app.core.tracker import TaskTracker
from app.ingestion.base import BaseIngestor, IngestionDocument
from app.ingestion.pdf.markers import format_page_marker
from app.ingestion.pdf.parsers.pymupdf_parser import (
    PAGE_OK,
    PDFParseError,
    PDFParseResult,
    extract_pages,
)

# 语料文件名前缀：与 RAGPipeline / HierarchicalDocSplitter 的 pdf_ 前缀约定保持一致
CORPUS_PREFIX = "pdf_"

# 内容哈希在冲突文件名中的长度
_HASH_SUFFIX_LENGTH = 8


class PDFIngestor(BaseIngestor):
    """PDF 文档摄入适配器，实现系统标准 BaseIngestor 契约"""

    def __init__(
            self,
            txt_dir: Optional[Path] = None,
            md_dir: Optional[Path] = None,
            tracker: Optional[TaskTracker] = None,
    ):
        """
        :param txt_dir: TXT 语料输出目录（默认取全局配置 LOCAL_CORPUS_TXT，测试时可注入临时目录）
        :param md_dir: Markdown 语料输出目录（默认取全局配置 LOCAL_CORPUS_MD）
        :param tracker: 任务总账本（默认取全局配置 LOCAL_INGESTION_RECORD_FILE）
        """
        self.txt_dir = Path(txt_dir) if txt_dir else Path(LOCAL_CORPUS_TXT)
        self.md_dir = Path(md_dir) if md_dir else Path(LOCAL_CORPUS_MD)
        self.tracker = tracker or TaskTracker(LOCAL_INGESTION_RECORD_FILE)

    @property
    def supported_suffixes(self) -> List[str]:
        """声明支持的文件格式后缀"""
        return [".pdf"]

    # =========================================================================
    # 标准基类接口实现
    # =========================================================================
    def ingest(
            self,
            file_path: Path,
            max_chars_test: Optional[int] = None,
            **kwargs
    ) -> Optional[IngestionDocument]:
        """
        标准基类接口实现：处理单个 PDF，返回标准 IngestionDocument 📄
        解析失败时记录失败原因到任务总账本并返回 None（与 EPUBIngestor 的返回值约定一致）
        """
        file_path = Path(file_path)
        filename = file_path.name
        stem = file_path.stem
        started_at = time.perf_counter()

        try:
            # 1. 通用校验：文件存在、非空、扩展名匹配
            self.validate_file(file_path, ".pdf")
            self.tracker.update_status(filename, status="parsing")

            # 2. 逐页解析（预检：文件头 / 损坏 / 加密 / 页数 均在解析器内完成）
            result = extract_pages(file_path, max_chars=max_chars_test)

            # 3. 有效文本校验：扫描型 PDF 与全空白 PDF 必须明确失败
            if not result.has_text:
                if result.has_visual_content:
                    raise PDFParseError(
                        "未检测到可提取文本（疑似扫描型或纯图片型 PDF）；当前版本不支持 OCR，无法解析"
                    )
                raise PDFParseError("PDF 不包含可提取的有效文本（全部页面均为空白页）")

            # 4. 内容标准化
            md_content, txt_content = self._render(stem, result)

            # 5. 持久化（测试截断模式不落盘，避免生成被误认为有效语料的不完整文件）
            txt_path: Optional[Path] = None
            md_path: Optional[Path] = None
            if result.truncated:
                logger.warning(
                    f"⚠️ [PDF] 《{filename}》处于 max_chars_test 截断模式，本次结果不落盘"
                )
                source_id = f"{CORPUS_PREFIX}{stem}"
            else:
                source_base = self._resolve_output_base(stem, result.content_hash, md_content)
                source_id = source_base
                txt_path = self.txt_dir / f"{source_base}.txt"
                md_path = self.md_dir / f"{source_base}.md"
                self._persist_outputs(txt_path, txt_content, md_path, md_content)

            # 6. 组装标准 IngestionDocument
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            parse_complete = not result.failed_pages and not result.truncated
            metadata = {
                "format": "pdf",
                "parser": "pymupdf",
                "parser_version": pymupdf.VersionBind,
                "origin_file": str(file_path),
                "txt_path": str(txt_path) if txt_path else None,
                "md_path": str(md_path) if md_path else None,
                "page_count": result.page_count,
                "parsed_page_count": result.parsed_page_count,
                "blank_pages": result.blank_pages,
                "failed_pages": result.failed_pages,
                "failed_page_details": [
                    {"page": p.page_number, "status": p.status, "error": p.error}
                    for p in result.pages
                    if p.status in ("no_text", "error")
                ],
                "parse_complete": parse_complete,
                "truncated": result.truncated,
                "ocr_used": False,
                "total_chars": result.total_chars,
                "content_hash": result.content_hash,
                "parse_elapsed_ms": elapsed_ms,
            }

            note = (
                "complete"
                if parse_complete
                else f"incomplete | failed_pages={result.failed_pages} | truncated={result.truncated}"
            )
            self.tracker.update_status(filename, status="completed", note=note)

            logger.info(
                f"✅ [PDF] 《{filename}》解析完成 | source_id={source_id} | 引擎=pymupdf {pymupdf.VersionBind} | "
                f"总页数={result.page_count} | 成功解析页数={result.parsed_page_count} | "
                f"有效字符数={result.total_chars} | 耗时={elapsed_ms}ms | "
                f"TXT={txt_path.name if txt_path else '未落盘'} | Markdown={md_path.name if md_path else '未落盘'} | "
                f"状态={'完整解析' if parse_complete else '解析不完整 (缺失页: ' + str(result.failed_pages) + ')'}"
            )
            if not parse_complete:
                logger.warning(
                    f"⚠️ [PDF] 《{filename}》解析不完整：第 {result.failed_pages} 页无法提取文本"
                    f"（空白页: {result.blank_pages}，截断: {result.truncated}），已显式标记，未使用 OCR 或 LLM 补全"
                )

            return IngestionDocument(
                source_id=source_id,
                source_type="pdf",
                title=stem,
                raw_text=md_content,
                media_assets=[],
                metadata=metadata,
            )

        except Exception as e:
            reason = str(e).strip() or e.__class__.__name__
            logger.error(
                f"❌ [PDF] 《{filename}》解析失败 | source_id={CORPUS_PREFIX}{stem} | 引擎=pymupdf | "
                f"状态=failed | 失败原因: {reason}"
            )
            self.tracker.update_status(filename, status="failed", error_message=reason, note="")
            return None

    # =========================================================================
    # 内容标准化
    # =========================================================================
    @staticmethod
    def _render(stem: str, result: PDFParseResult):
        """
        将逐页解析结果渲染为 Markdown 与 TXT 两种标准化语料 📝
        - Markdown：以 <!-- page: N --> 注释标记物理页码，供切片器还原页码元数据
        - TXT：以“===== 第 N 页 =====”分隔线保留清晰的页面边界
        - 空白页与无法解析的页仅保留页码边界，不写入任何占位或猜测内容
        """
        md_lines: List[str] = [f"# {stem}", ""]
        txt_lines: List[str] = [stem, ""]

        for page in result.pages:
            md_lines.append(format_page_marker(page.page_number))
            md_lines.append("")
            txt_lines.append(f"===== 第 {page.page_number} 页 =====")
            txt_lines.append("")

            if page.status == PAGE_OK and page.text:
                md_lines.append(page.text)
                md_lines.append("")
                txt_lines.append(page.text)
                txt_lines.append("")

        md_content = "\n".join(md_lines).rstrip() + "\n"
        txt_content = "\n".join(txt_lines).rstrip() + "\n"
        return md_content, txt_content

    # =========================================================================
    # 持久化
    # =========================================================================
    @staticmethod
    def _read_existing(path: Path) -> Optional[str]:
        """读取已存在的语料文件内容；不存在或无法按 UTF-8 解码时返回 None"""
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            pass
        return None

    def _resolve_output_base(self, stem: str, content_hash: str, md_content: str) -> str:
        """
        计算本次输出的语料文件基名（同时也是 source_id）🏷️
        - 默认使用稳定命名 pdf_<文件名>，与 EPUB 的 book_<文件名> 规范对齐，互不覆盖
        - 若同名语料已存在且内容不同（同名不同内容），改用 pdf_<文件名>_<内容哈希前8位>，绝不覆盖
        - 若同名语料内容完全一致（重复上传），沿用稳定命名，实现幂等复用
        """
        stable_base = f"{CORPUS_PREFIX}{stem}"
        existing_md = self.md_dir / f"{stable_base}.md"
        existing_content = self._read_existing(existing_md)
        if existing_content is None or existing_content == md_content:
            return stable_base

        hashed_base = f"{stable_base}_{content_hash[:_HASH_SUFFIX_LENGTH]}"
        hashed_md = self.md_dir / f"{hashed_base}.md"
        hashed_content = self._read_existing(hashed_md)
        if hashed_content is not None and hashed_content != md_content:
            raise PDFParseError(
                f"同名语料文件 {hashed_md.name} 已存在且内容不一致，为避免覆盖已中止入库"
            )

        logger.info(
            f"ℹ️ [PDF] 检测到同名但内容不同的语料 {existing_md.name}，"
            f"本次结果写入独立文件 {hashed_md.name}（内容哈希 {content_hash[:_HASH_SUFFIX_LENGTH]}）"
        )
        return hashed_base

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        """原子写入 UTF-8 文本文件：先写临时文件再重命名，避免留下半写入的残缺语料"""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, path)
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    def _persist_outputs(self, txt_path: Path, txt_content: str, md_path: Path, md_content: str) -> None:
        """将 TXT 与 Markdown 语料落盘（统一 UTF-8 编码）"""
        self._atomic_write_text(txt_path, txt_content)
        self._atomic_write_text(md_path, md_content)
