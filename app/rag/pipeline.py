"""
================================================================================
模块名称：知识库增量入库与 RAG 索引主控流水线 (全局配置契约对齐版) 🚀📚
模块路径：app/rag/pipeline.py
核心职责：
    1. 双模调度：支持在线内存直通 (index_documents) 与离线磁盘增量扫描 (run) ⚡
    2. 资产识别解耦：依托全局配置 (AUDIO_EXTENSIONS, EPUB_EXTENSIONS 等) 动态嗅探资产类型 🔍
    3. 规范文件扫描：离线扫描对齐 DOCUMENT_EXTENSIONS，杜绝格式硬编码漏扫 📂
    4. 纯内存直通：直接调用 HierarchicalDocSplitter.split_ingestion_document 零 I/O 切块 🔌
    5. 幂等级联清理与状态快照原子落盘 💾
================================================================================
"""

import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from app.core.constants import AssetType
from app.core.config import (
    LOCAL_CORPUS_MD,
    AUDIO_EXTENSIONS,
    EPUB_EXTENSIONS,
    DOCUMENT_EXTENSIONS,
)
from app.core.logger import logger
from app.rag.doc_tracker import CorpusDocTracker
from app.rag.data_loader import HierarchicalDocSplitter
from app.rag.vector_store import VectorStoreManager
from app.ingestion.base import IngestionDocument


class RAGPipeline:
    """企业级 RAG 增量构建与向量索引流水线引擎 ⚙️"""

    def __init__(
        self,
        tracker: Optional[CorpusDocTracker] = None,
        splitter: Optional[HierarchicalDocSplitter] = None,
        vector_manager: Optional[VectorStoreManager] = None,
    ) -> None:
        self.corpus_md_dir = Path(LOCAL_CORPUS_MD)
        self.tracker = tracker or CorpusDocTracker()
        self.splitter = splitter or HierarchicalDocSplitter()
        self.vector_manager = vector_manager or VectorStoreManager()

        logger.info("🚀 知识库向量索引流水线 (RAGPipeline) 已就绪！")

    def _detect_asset_type(self, file_path: Path) -> AssetType:
        """
        极速边界嗅探：结合文件名前缀与全局格式配置识别资产类型 ⚡
        """
        filename = file_path.name.lower()
        suffix = file_path.suffix.lower()

        # 优先依据前缀判定派生来源，其次依据后缀判定原生格式
        if filename.startswith("podcast_") or suffix in AUDIO_EXTENSIONS:
            return AssetType.PODCAST
        elif filename.startswith("paper_") or filename.startswith("pdf_") or suffix == ".pdf":
            return AssetType.PAPER
        elif filename.startswith("book_") or suffix in EPUB_EXTENSIONS:
            return AssetType.BOOK

        logger.warning(f"⚠️ 未能精准匹配资产前缀或格式: {filename}，默认作为 BOOK 处理")
        return AssetType.BOOK

    # =========================================================================
    # 🎯 模式 A：在线内存直通入库主通道 (Online Stream) 🚀
    # =========================================================================
    def index_documents(self, documents: List[IngestionDocument]) -> int:
        """
        全模态兼容的纯内存直通入口 🔌⚡
        直接消费上游 IngestionDocument，零磁盘读取，无损对齐 List[MediaAsset] 多模态资产
        """
        if not documents:
            logger.warning("⚠️ 接收到的待索引文档列表为空，跳过向量入库")
            return 0

        total_inserted = 0
        logger.info(f"📥 [RAG Pipeline] 启动内存直通流水线，接收到 {len(documents)} 份标准文档...")

        for doc in documents:
            try:
                # 1. 级联清理历史切片 (基于 source_id 和标题，保证入库幂等性)
                clean_title = doc.title
                # 同一文档在离线扫描路径下使用过的来源名 (文件名前缀约定)；带哈希后缀的同名文档不拥有这些名称
                legacy_sources = (
                    [f"book_{clean_title}", f"podcast_{clean_title}", f"paper_{clean_title}"]
                    if doc.source_id.endswith(clean_title) else []
                )
                if self.vector_manager.has_sibling_sources(clean_title, doc.source_id, legacy_sources):
                    # 同名不同内容的文档共存时 (如 pdf_<名称> 与 pdf_<名称>_<哈希>)，按标题级联会误删另一份文档，
                    # 此时只精确清理本文档自己的历史切片；其余情况维持原有标题级联清理 (EPUB 等行为不变)
                    self.vector_manager.delete_by_source_ids([doc.source_id, *legacy_sources])
                else:
                    possible_sources = [
                        doc.source_id,
                        clean_title,
                        f"book_{clean_title}.md",
                        f"podcast_{clean_title}.md",
                        f"paper_{clean_title}.md",
                    ]
                    self.vector_manager.delete_by_source_files(possible_sources)

                # 2. 调用纯内存切分主入口
                parent_doc, child_docs = self.splitter.split_ingestion_document(doc)

                # 3. 组装待入库切片文档批次
                doc_batch = []
                if parent_doc and parent_doc.page_content.strip():
                    doc_batch.append(parent_doc)
                if child_docs:
                    doc_batch.extend(child_docs)

                # 4. 批量向量化并持久化入库 Qdrant
                if doc_batch:
                    inserted = self.vector_manager.add_documents_in_batches(doc_batch)
                    total_inserted += inserted
                    logger.info(
                        f"  └─ 内存文档 《{doc.title}》({doc.source_type}) 向量入库成功: "
                        f"持久化 {inserted}/{len(doc_batch)} 个切片"
                    )

                # 5. 若文档包含物理落盘文件，同步记录哈希快照
                md_path_str = doc.metadata.get("md_path")
                if md_path_str and Path(md_path_str).exists():
                    parent_id = parent_doc.metadata.get("doc_id", "unknown") if parent_doc else "no_parent"
                    self.tracker.record_processed_file(
                        file_path=Path(md_path_str),
                        parent_id=parent_id,
                        child_count=len(child_docs)
                    )

            except Exception as e:
                logger.error(f"❌ 内存文档 《{doc.title}》切分或入库异常: {e}", exc_info=True)
                raise e

        # 保存追踪快照账本
        self.tracker.save_records()
        logger.info(f"🎉 内存直通入库圆满完成！累计持久化 {total_inserted} 个切片")
        return total_inserted

    # =========================================================================
    # 🎯 模式 B：离线磁盘增量扫描备选通道 (Offline Batch) 📂
    # =========================================================================
    def run(self, target_dir: Optional[Path] = None) -> Dict[str, Any]:
        """
        执行本地语料目录增量同步扫描流水线
        动态基于 DOCUMENT_EXTENSIONS 扫描文档，彻底杜绝写死 *.md
        """
        target_dir = target_dir or self.corpus_md_dir
        logger.info(f"🔄 开始执行语料增量同步扫描 | 目标目录: {target_dir}")

        if not target_dir.exists():
            logger.warning(f"⚠️ 目标语料目录不存在，正在自动创建: {target_dir}")
            target_dir.mkdir(parents=True, exist_ok=True)

        # ---------------------------------------------------------------------
        # 步骤 1：扫描语料变动差异 (动态依据 DOCUMENT_EXTENSIONS 过滤)
        # ---------------------------------------------------------------------
        target_suffixes = {ext.lower() for ext in DOCUMENT_EXTENSIONS}
        valid_files = [
            f for f in target_dir.glob("*")
            if f.is_file() and f.suffix.lower() in target_suffixes
        ]
        current_file_names = {f.name for f in valid_files}

        deleted_files: List[str] = self.tracker.clean_deleted_files(current_file_names)
        files_to_process: List[Path] = []
        unchanged_count = 0

        for file_path in valid_files:
            is_changed, reason = self.tracker.check_file_status(file_path)
            if is_changed:
                logger.info(f"🔄 检测到文件变动 [{reason}]: {file_path.name}")
                files_to_process.append(file_path)
            else:
                unchanged_count += 1

        logger.info(
            f"📊 扫描完成 | 待处理变更: {len(files_to_process)} 篇 | "
            f"待清理删除: {len(deleted_files)} 篇 | 未变更: {unchanged_count} 篇"
        )

        need_process = bool(files_to_process or deleted_files)
        if not need_process:
            logger.info("✨ 当前语料库与向量数据库已处于最新状态，无需同步。")
            return {
                "status": "success",
                "processed_chunks": 0,
                "changed_files": 0,
                "deleted_files": 0,
                "unchanged_files": unchanged_count,
            }

        # ---------------------------------------------------------------------
        # 步骤 2：级联清理废弃与修改前切片
        # ---------------------------------------------------------------------
        files_to_clean: List[str] = [f.name for f in files_to_process] + deleted_files

        if files_to_clean:
            logger.info(f"🧹 正在从 Qdrant 清理过期切片，共关联 {len(files_to_clean)} 个文件...")
            self.vector_manager.delete_by_source_files(files_to_clean)

        # ---------------------------------------------------------------------
        # 步骤 3 & 4：流式分层切片与批量向量化入库
        # ---------------------------------------------------------------------
        total_inserted = 0

        for file_path in files_to_process:
            try:
                # 1. 动态识别资产类型
                current_asset_type = self._detect_asset_type(file_path)

                # 2. 调用 parse_markdown_file 解析
                parent_doc, child_docs = self.splitter.parse_markdown_file(
                    file_path,
                    asset_type=current_asset_type
                )

                doc_batch = []
                if parent_doc and parent_doc.page_content.strip():
                    doc_batch.append(parent_doc)
                if child_docs:
                    doc_batch.extend(child_docs)

                if doc_batch:
                    inserted = self.vector_manager.add_documents_in_batches(doc_batch)
                    total_inserted += inserted
                    logger.info(
                        f"  └─ 文件 [{file_path.name}] 已持久化入库 {len(doc_batch)} 个切片 ({current_asset_type.name})"
                    )

                parent_id = parent_doc.metadata.get("doc_id", "unknown") if parent_doc else "no_parent"
                self.tracker.record_processed_file(
                    file_path=file_path,
                    parent_id=parent_id,
                    child_count=len(child_docs)
                )

            except Exception as e:
                logger.error(f"❌ 解析或入库文件失败 ({file_path.name}): {e}", exc_info=True)
                raise e

        # ---------------------------------------------------------------------
        # 步骤 5：状态快照落盘
        # ---------------------------------------------------------------------
        logger.info("📝 正在更新本地语料哈希状态追踪记录 (save_records)...")
        self.tracker.save_records()
        logger.info(f"✅ 语料增量同步全流程圆满完成！累计入库切片: {total_inserted} 个")

        return {
            "status": "success",
            "processed_chunks": total_inserted,
            "changed_files": len(files_to_process),
            "deleted_files": len(deleted_files),
            "unchanged_files": unchanged_count,
        }