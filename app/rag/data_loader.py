"""
================================================================================
模块名称：知识库多态分层切分器 (策略解耦与图文多模态升级版) 📑🖼️🎙️
模块路径：app/rag/data_loader.py
核心职责：
    1. 内存直通 (Online Stream)：直接接收 IngestionDocument 内存对象，规避磁盘二次读写开销 🚀
    2. 协议多态分流：基于 source_type 身份证路由至独立的切块算法策略函数 🏷️
    3. 时序音频解耦 (_split_podcast_stream)：精准分离正文与时间轴，提取绝对秒数注入 Payload ⏱️
    4. 空间图文分层 (_split_spatial_document)：支持导读+正文递归切块，强对齐 List[MediaAsset] 多模态图版 🖼️
    5. 磁盘备选兼容 (Offline Batch)：保留 parse_markdown_file 接口，无缝兼容冷启动语料增量扫描 📂
    6. PDF 页码溯源 (_split_pdf_document)：解析页码标记，为父块与子块回推真实 page_start / page_end 🔖
================================================================================
"""

import re
import uuid
import bisect
from pathlib import Path
from typing import List, Tuple, Generator, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import LOCAL_CORPUS_MD
from app.core.constants import AssetType
from app.core.logger import logger
from app.rag.doc_tracker import CorpusDocTracker
from app.ingestion.base import IngestionDocument
from app.ingestion.pdf.markers import PAGE_MARKER_PATTERN


class HierarchicalDocSplitter:
    """
    分层多态文档切块引擎 🌳
    兼顾空间图文（EPUB/PDF/研报）与时序音频（播客/ASR）的深度特征提取
    """

    def __init__(self, child_chunk_size: int = 500, child_chunk_overlap: int = 50) -> None:
        """
        初始化分层切分器配置

        :param child_chunk_size: 子切片的目标字符长度 (推荐 400~800 字符，迎合向量检索高精匹配)
        :param child_chunk_overlap: 子切片间的滑动重叠字符数 (防止上下文关键短语被硬截断)
        """
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap

        # 初始化递归字符文本切分器 (以换行与中英文标点为天然停顿点，保护语义边界)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
        )

        # 编译时序 LRC 时间戳正则：匹配 [分:秒.毫秒] 格式 (如 [01:23.45])
        self.lrc_pattern = re.compile(r'\[(\d{2}):(\d{2})\.(\d{2})\]\s*(.*)')

        # 编译 Markdown 图片语法捕获正则：匹配 ![图注](物理文件路径)
        self.img_pattern = re.compile(r"!\[.*?\]\((.*?)\)")

        # 本地语料状态快照追踪器 (用于记录离线切块哈希)
        self.tracker = CorpusDocTracker()

    def detect_asset_type_from_source(self, source_type: str) -> AssetType:
        """
        🎯 核心认证中枢：将上游 IngestionDocument 的 source_type 字符串映射为强类型枚举

        :param source_type: 来源协议字符串 (如 "epub", "pdf", "asr")
        :return: AssetType 强类型枚举
        """
        clean_source = (source_type or "").lower().strip()

        # 1. 静态书籍/典籍
        if clean_source in ["epub", "book"]:
            return AssetType.BOOK

        # 2. 播客/录音/访谈转写
        elif clean_source in ["podcast", "asr", "audio"]:
            return AssetType.PODCAST

        # 3. 学术论文/公文研报
        elif clean_source in ["pdf", "paper"]:
            return AssetType.PAPER

        # 4. 网页碎片
        elif clean_source in ["web", "webpage", "crawler"]:
            return AssetType.WEBPAGE

        logger.warning(f"⚠️ 遇到未显式注册的 source_type: '{source_type}'，默认降级为 BOOK 处理")
        return AssetType.BOOK

    def _detect_asset_type(self, file_path: Path) -> AssetType:
        """
        极速边界嗅探：在离线扫描磁盘文件时，根据文件名约定前缀兜底推断资产类型 ⚡
        """
        filename = file_path.name.lower()
        if filename.startswith("book_"):
            return AssetType.BOOK
        elif filename.startswith("podcast_"):
            return AssetType.PODCAST
        elif filename.startswith("paper_") or filename.startswith("pdf_"):
            return AssetType.PAPER
        return AssetType.BOOK

    def _split_guide_and_body(self, md_content: str) -> Tuple[str, str]:
        """
        结构化边界剥离：根据全局分割线将文档拆解为【全书/全篇 AI 导读】与【校对正文】两大部分 📖

        :param md_content: 完整的 Markdown 字符串
        :return: (导读大纲部分, 核心正文部分)
        """
        # 兼容书籍校对、播客转写、研报分析等多样化正文起始大纲
        pattern = r"\n---\s*\n+# 📜\s*(?:校对正文|转写正文|研报正文|书籍正文|文档正文|论文正文)\s*\n+"
        parts = re.split(pattern, md_content, maxsplit=1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()
        return "", md_content.strip()

    # =========================================================================
    # 🎯 策略子算法 1：时序音频分流切分算法 (Podcast / ASR) 🎙️⏱️
    # =========================================================================
    def _split_podcast_stream(
        self,
        doc: IngestionDocument,
        parent_id: str
    ) -> Tuple[Document, List[Document]]:
        """
        时序解耦核心逻辑：
            1. 导读大纲截取前 1500 字计算父级向量，Payload 封存全量导读
            2. 逐行解析 LRC 转写正文，剥离时间戳标签（纯文本投喂 Embedding 模型计算向量）
            3. 将绝对起始秒数（start_seconds）与时间显示文本（time_str）固化至 Payload
        """
        raw_content = doc.raw_text
        split_marker = "# 📜 校对正文 (含时间戳)"

        if split_marker in raw_content:
            guide_part, body_part = raw_content.split(split_marker, 1)
        else:
            guide_part, body_part = raw_content, ""

        clean_guide = guide_part.strip()
        # 父切片截取前 1500 字计算向量，防止超出 Embedding 模型的有效表征视界
        safe_parent_content = clean_guide[:1500] if len(clean_guide) > 1500 else clean_guide

        # 构建父级导读文档对象
        parent_doc = Document(
            page_content=safe_parent_content,
            metadata={
                "doc_id": parent_id,
                "parent_id": "root",
                "asset_title": doc.title,
                "asset_type": AssetType.PODCAST.value,
                "source": doc.source_id,
                "layer": "parent_guide",
                "is_parent": True,
                "full_guide_content": clean_guide,
                **doc.metadata  # 继承上游元数据
            }
        )

        child_docs: List[Document] = []
        # 清除可能包裹的 markdown 代码块标记
        lrc_lines = body_part.replace("```lrc", "").replace("```", "").split("\n")

        for idx, line in enumerate(lrc_lines):
            line = line.strip()
            if not line:
                continue

            match = self.lrc_pattern.match(line)
            if match:
                mins, secs, msecs, clean_text = match.groups()
                clean_text = clean_text.strip()
                # 过滤无实质意义的超短杂音字符
                if not clean_text or len(clean_text) < 2:
                    continue

                # 换算为绝对秒数浮点数 (供播放器快速精确跳转定位)
                start_seconds = int(mins) * 60 + int(secs) + int(msecs) / 100.0

                child_docs.append(
                    Document(
                        page_content=clean_text,  # 仅纯文本入库计算向量，杜绝时间戳字符稀释语义
                        metadata={
                            "chunk_id": f"{parent_id}_chunk_{idx}",
                            "parent_id": parent_id,
                            "asset_title": doc.title,
                            "asset_type": AssetType.PODCAST.value,
                            "source": doc.source_id,
                            "layer": "child_detail",
                            "chunk_index": idx,
                            "total_chunks": len(lrc_lines),
                            "start_seconds": start_seconds,
                            "time_str": f"{mins}:{secs}",
                            "image_paths": [],        # 保持多模态数据结构对齐一致性
                            "attached_media": [],
                            "is_parent": False
                        }
                    )
                )
        return parent_doc, child_docs

    # =========================================================================
    # 🎯 策略子算法 2：空间图文分流切分算法 (Book / Paper / Webpage) 📖🖼️
    # =========================================================================
    def _split_spatial_document(
        self,
        doc: IngestionDocument,
        parent_id: str,
        asset_type: AssetType
    ) -> Tuple[Document, List[Document]]:
        """
        图文多模态分层切分核心逻辑：
            1. 剥离大纲与正文，创建具备宏观视野的父导读切片
            2. 正文执行多级字符滑动窗口细粒度切块
            3. 正则嗅探每个切片内的图片占位语法，建立与结构化 List[MediaAsset] 的双重元数据绑定
        """
        guide_content, body_content = self._split_guide_and_body(doc.raw_text)
        clean_guide = guide_content.strip()
        safe_parent_content = clean_guide[:1500] if len(clean_guide) > 1500 else clean_guide

        # 将上游传入的 Pydantic MediaAsset 转换为哈希映射表，实现 O(1) 极速对齐匹配
        media_assets_map: Dict[str, Any] = {
            asset.file_name: asset.model_dump() for asset in doc.media_assets
        }

        # 构建图文父级大纲文档对象
        parent_doc = Document(
            page_content=safe_parent_content,
            metadata={
                "doc_id": parent_id,
                "parent_id": "root",
                "asset_title": doc.title,
                "asset_type": asset_type.value,
                "source": doc.source_id,
                "layer": "parent_guide",
                "is_parent": True,
                "full_guide_content": clean_guide,
                **doc.metadata
            }
        )

        # 对正文执行递归字符切片 (500字 + 50重叠)
        raw_chunks = self.text_splitter.split_text(body_content)
        child_docs: List[Document] = []

        for idx, chunk_text in enumerate(raw_chunks):
            clean_chunk = chunk_text.strip()
            if not clean_chunk:
                continue

            # 探测当前切片包含的所有图片物理相对路径
            found_images = self.img_pattern.findall(clean_chunk)

            # 提取上游注入的结构化多模态实体 (包含图注 caption 与扩展属性)
            attached_media = [
                media_assets_map[Path(p).name]
                for p in found_images
                if Path(p).name in media_assets_map
            ]

            child_docs.append(
                Document(
                    page_content=clean_chunk,
                    metadata={
                        "chunk_id": f"{parent_id}_chunk_{idx}",
                        "parent_id": parent_id,
                        "asset_title": doc.title,
                        "asset_type": asset_type.value,
                        "source": doc.source_id,
                        "layer": "child_detail",
                        "chunk_index": idx,
                        "total_chunks": len(raw_chunks),
                        "paragraph_idx": idx,
                        "image_paths": found_images,          # 简易路径阵列 (方便正则快速展示)
                        "attached_media": attached_media,      # 强类型多模态资产 (包含图注与属性)
                        "is_parent": False
                    }
                )
            )
        return parent_doc, child_docs

    # =========================================================================
    # 🎯 策略子算法 3：PDF 页码溯源切分算法 (PDF / 研报) 📄🔖
    # =========================================================================
    # 父级 PDF 切片用于向量化的开篇摘要长度上限 (与图文父切片的 1500 字符视界保持一致)
    PDF_PARENT_EXCERPT_CHARS = 1500

    @staticmethod
    def _parse_page_markers(raw_text: str) -> List[Tuple[int, str]]:
        """
        解析 PDF Markdown 语料中的 <!-- page: N --> 页码标记 🔖
        :return: [(物理页码, 该页正文)]，按出现顺序排列；不含标记的文本返回空列表
        """
        matches = list(PAGE_MARKER_PATTERN.finditer(raw_text))
        pages: List[Tuple[int, str]] = []
        for idx, match in enumerate(matches):
            segment_start = match.end()
            segment_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            pages.append((int(match.group(1)), raw_text[segment_start:segment_end].strip()))
        return pages

    def _split_pdf_document(
        self,
        doc: IngestionDocument,
        parent_id: str,
        asset_type: AssetType
    ) -> Tuple[Document, List[Document]]:
        """
        PDF 页码溯源切分核心逻辑 📄🔖
            1. 解析 raw_text 中的页码标记，建立“字符偏移 ➔ 物理页码”映射表
            2. 页面正文拼接后复用统一的递归字符切片算法 (与图文文档一致的切块粒度与重叠策略)
            3. 依据每个子切片在全文中的字符区间，回推出真实的 page_start / page_end (天然支持跨页)
            4. 页码标记本身不进入任何切片正文，避免无意义字符污染 Embedding 内容

        在线路径 (IngestionDocument.raw_text) 与离线路径 (读取 pdf_*.md 文件) 消费的是同一份
        带页码标记的 Markdown 文本，因此两条路径产出的页码元数据完全一致。
        """
        pages = self._parse_page_markers(doc.raw_text)

        # 1. 拼接有效页面正文，并记录每页正文在全文中的起始字符偏移
        segments: List[str] = []
        segment_offsets: List[int] = []
        segment_pages: List[int] = []
        cursor = 0
        for page_number, text in pages:
            if not text:
                continue  # 空白页 / 未解析页不产生正文，但其页码标记仍保持物理页序
            segments.append(text)
            segment_offsets.append(cursor)
            segment_pages.append(page_number)
            cursor += len(text) + 2  # 页面之间以 "\n\n" 分隔

        full_text = "\n\n".join(segments)
        # 文档级页数优先取解析器元数据；离线扫描磁盘语料 (仅凭页码标记) 时回退为最大物理页码
        page_count = doc.metadata.get("page_count") or max(
            (page_number for page_number, _ in pages), default=None
        )
        parse_complete = doc.metadata.get("parse_complete")

        def page_at(offset: int) -> Optional[int]:
            """返回全文中指定字符偏移所属的物理页码"""
            pos = bisect.bisect_right(segment_offsets, offset) - 1
            return segment_pages[pos] if pos >= 0 else None

        # 2. 构建文档级父切片：以文档开篇内容作为宏观摘要代理 (不调用 LLM 生成或改写)
        parent_excerpt = full_text[:self.PDF_PARENT_EXCERPT_CHARS].rstrip()
        parent_content = f"# {doc.title}\n\n{parent_excerpt}".strip()
        parent_page_start = page_at(0) if parent_excerpt else None
        parent_page_end = page_at(len(parent_excerpt) - 1) if parent_excerpt else None

        parent_doc = Document(
            page_content=parent_content,
            metadata={
                "doc_id": parent_id,
                "parent_id": "root",
                "asset_title": doc.title,
                "asset_type": asset_type.value,
                "source": doc.source_id,
                "layer": "parent_guide",
                "is_parent": True,
                "page_start": parent_page_start,
                "page_end": parent_page_end,
                "page_count": page_count,
                **doc.metadata
            }
        )

        # 3. 对页面正文执行递归字符切片 (500字 + 50重叠)，并回推每个切片的页码区间
        raw_chunks = self.text_splitter.split_text(full_text)
        child_docs: List[Document] = []
        search_from = 0

        for idx, chunk_text in enumerate(raw_chunks):
            clean_chunk = chunk_text.strip()
            if not clean_chunk:
                continue

            # 切片文本是全文的连续子串：按顺序定位其字符区间 (重叠切片的起点单调不减)
            start_pos = full_text.find(chunk_text, search_from)
            if start_pos < 0:
                start_pos = full_text.find(clean_chunk, search_from)
            if start_pos < 0:
                page_start = page_end = None
                logger.warning(f"⚠️ [PDF 切片] 无法在全文中定位切片 #{idx} 的字符区间，页码标记为未知: {doc.source_id}")
            else:
                end_pos = start_pos + len(chunk_text)
                page_start = page_at(start_pos)
                page_end = page_at(max(start_pos, end_pos - 1))
                search_from = start_pos + 1

            child_docs.append(
                Document(
                    page_content=clean_chunk,
                    metadata={
                        "chunk_id": f"{parent_id}_chunk_{idx}",
                        "parent_id": parent_id,
                        "asset_title": doc.title,
                        "asset_type": asset_type.value,
                        "source": doc.source_id,
                        "layer": "child_detail",
                        "chunk_index": idx,
                        "total_chunks": len(raw_chunks),
                        "paragraph_idx": idx,
                        "image_paths": [],
                        "attached_media": [],
                        "page_start": page_start,
                        "page_end": page_end,
                        # 文档级溯源信息：子块被单独召回时也能告知总页数与解析完整性
                        "page_count": page_count,
                        "parse_complete": parse_complete,
                        "is_parent": False
                    }
                )
            )

        logger.info(
            f"📄 [PDF 切分] 《{doc.title}》有效页 {len(segments)}/{page_count or '?'} 页 ➔ "
            f"父切片 1 个 (页码 {parent_page_start}-{parent_page_end}) + 子切片 {len(child_docs)} 个"
        )
        return parent_doc, child_docs

    # =========================================================================
    # 🎯 主通道：纯内存直通切分调度中枢 (Online Stream) 🚀
    # =========================================================================
    def split_ingestion_document(
        self,
        doc: IngestionDocument,
        asset_type: Optional[AssetType] = None
    ) -> Tuple[Document, List[Document]]:
        """
        纯内存切分主入口：直接消费上游 IngestionDocument 对象并派发分流

        :param doc: 上游摄入层交付的标准化文档对象 (内存实体)
        :param asset_type: 可选资产枚举。若未显式指定，则根据 doc.source_type 自动推断
        :return: (ParentDoc, List[ChildDocs]) 父子两级切片元组
        """
        # 1. 优先使用显式指定的类型，缺省则通过身份证协议映射
        if asset_type is None:
            asset_type = self.detect_asset_type_from_source(doc.source_type)

        # 2. 生成基于 source_id 命名空间的幂等父级 UUID
        parent_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.source_id))

        # 3. 策略派发：按模态类型路由至专职私有算法
        if asset_type == AssetType.PODCAST:
            return self._split_podcast_stream(doc, parent_id)
        elif asset_type == AssetType.PAPER and PAGE_MARKER_PATTERN.search(doc.raw_text):
            # PDF 文档且语料中带有页码标记：启用页码溯源切分 (无标记的历史 PDF 语料沿用图文算法)
            return self._split_pdf_document(doc, parent_id, asset_type)
        else:
            return self._split_spatial_document(doc, parent_id, asset_type)

    # =========================================================================
    # 🎯 备选通道：磁盘文件兼容读取入口 (Offline Batch) 📂
    # =========================================================================
    def parse_markdown_file(
        self,
        file_path: Path,
        asset_type: Optional[AssetType] = None
    ) -> Tuple[Document, List[Document]]:
        """
        从本地物理磁盘读取 .md 语料文件，包装为临时 IngestionDocument 后复用内存切分中枢
        （用于系统冷启动、灾难恢复与语料离线增量批处理）
        """
        with open(file_path, "r", encoding="utf-8") as f:
            raw_content = f.read()

        file_stem = file_path.stem
        if asset_type is None:
            asset_type = self._detect_asset_type(file_path)

        # 清除文件名前缀 (如 book_、podcast_)，还原纯净业务标题
        clean_title = re.sub(r"^(?:book_|paper_|pdf_|podcast_)", "", file_stem)

        # 动态构造标准 IngestionDocument 内存对象，保证核心算法单点维护
        temp_doc = IngestionDocument(
            source_id=file_stem,
            source_type=asset_type.value,
            title=clean_title,
            raw_text=raw_content,
            media_assets=[],  # 磁盘冷扫描时通过正文正则回填
            metadata={"origin_file": str(file_path)}
        )
        return self.split_ingestion_document(temp_doc, asset_type=asset_type)

    def split_file_stream(self, file_path: Path) -> Generator[Document, None, None]:
        """流式生成器：逐个 yield 切片文档，用于内存受限环境下的超大文件迭代读取"""
        parent_doc, child_docs = self.parse_markdown_file(file_path)
        if parent_doc.page_content.strip():
            yield parent_doc
        for child_doc in child_docs:
            yield child_doc

    def process_corpus_directory(
        self,
        corpus_dir: Path = LOCAL_CORPUS_MD
    ) -> Tuple[List[Document], List[Document], List[str]]:
        """
        离线语料库全量/增量批处理巡检：
            1. 扫描目标目录下的所有 .md 语料
            2. 联动 CorpusDocTracker 进行内容哈希比对
            3. 仅切分发生变更或新增的文件，并返回待清理的删除文件清单
        """
        all_parents: List[Document] = []
        all_children: List[Document] = []

        md_files = list(corpus_dir.glob("*.md"))
        current_file_names = {f.name for f in md_files}
        deleted_files = self.tracker.clean_deleted_files(current_file_names)

        for md_file in md_files:
            is_changed, reason = self.tracker.check_file_status(md_file)
            if not is_changed:
                continue

            logger.info(f"🔄 检测到语料文件变动 [{reason}]，正在切分: {md_file.name}")
            parent_doc, child_docs = self.parse_markdown_file(md_file)

            if parent_doc.page_content.strip():
                all_parents.append(parent_doc)
            all_children.extend(child_docs)

            # 记录处理哈希
            self.tracker.record_processed_file(
                file_path=md_file,
                parent_id=parent_doc.metadata["doc_id"],
                child_count=len(child_docs)
            )

        if all_parents or deleted_files:
            self.tracker.save_records()
            logger.info(f"✅ 增量切分完成：变动/新增 {len(all_parents)} 篇文档，产出 {len(all_children)} 个有效切片")
        else:
            logger.info("✨ 所有本地语料均为最新状态，无需重复切分。")

        return all_parents, all_children, deleted_files