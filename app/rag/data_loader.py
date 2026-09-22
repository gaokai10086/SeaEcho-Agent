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
================================================================================
"""

import re
import uuid
from pathlib import Path
from typing import List, Tuple, Generator, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import LOCAL_CORPUS_MD
from app.core.constants import AssetType
from app.core.logger import logger
from app.rag.doc_tracker import CorpusDocTracker
from app.ingestion.base import IngestionDocument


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