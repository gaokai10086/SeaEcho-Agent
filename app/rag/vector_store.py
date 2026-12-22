"""
================================================================================
模块名称：Qdrant 向量数据库管理模块 (图文降噪增强版) 🗄️🖼️
模块路径：app/rag/vector_store.py
核心职责：
    1. 智谱 Embedding 适配与连接管理
    2. 安全批量切片写入（Batch Size = 16，具备图片路径降噪与单条降级自愈能力）
    3. 幂等 UUIDv5 主键写入与多模态 Payload 级联清理
================================================================================
"""

import re
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import ZhipuAIEmbeddings

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.core.config import (
    QDRANT_URL,
    QDRANT_PODCAST_COLLECTION,
    ZHIPUAI_API_KEY,
    ZHIPUAI_EMBEDDING_MODEL,
)
from app.core.logger import logger


class VectorStoreManager:
    """Qdrant 向量数据库企业级管理封装 🏛️"""

    def __init__(
            self,
            url: str = QDRANT_URL,
            collection_name: str = QDRANT_PODCAST_COLLECTION,
            batch_size: int = 16,
            vector_size: int = 2048,
    ):
        self.url = url
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.vector_size = vector_size

        # 1. 初始化智谱 Embedding 模型 🧠
        self.embeddings = ZhipuAIEmbeddings(
            api_key=ZHIPUAI_API_KEY,
            model=ZHIPUAI_EMBEDDING_MODEL or "embedding-3",
        )

        # 2. 初始化底层原生 Qdrant 客户端
        self.client = QdrantClient(url=self.url)

        # 3. 自动探测与创建集合 🛡️
        self._ensure_collection_exists()

        # 4. 初始化 LangChain QdrantVectorStore 适配层 🔗
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )
        logger.info(f"✅ Qdrant 向量库已就绪 | 地址: {self.url} | 集合: {self.collection_name}")

    def _ensure_collection_exists(self) -> None:
        """检查 Qdrant 集合是否存在，若不存在则自动以 2048 维 + Cosine 创建 🏗️"""
        try:
            if not self.client.collection_exists(collection_name=self.collection_name):
                logger.warning(
                    f"⚠️ 检测到 Qdrant 集合 '{self.collection_name}' 不存在，正在自动创建..."
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                logger.info(
                    f"🎉 集合 '{self.collection_name}' 创建成功！(维度: {self.vector_size}, 算法: Cosine)"
                )
            else:
                logger.info(f"🔍 集合 '{self.collection_name}' 存在性验证通过。")
        except Exception as e:
            logger.error(f"❌ 连接或初始化 Qdrant 集合失败: {e}")
            raise e

    def add_documents_in_batches(self, documents: List[Document]) -> int:
        """分批次将子切片文档向量化并写入到数据库（含图片路径降噪与单条容错自愈） 🛡️"""
        valid_docs = []
        # 🎯 正则用于捕获 Markdown 图片语法并降噪
        img_clean_pattern = re.compile(r"!\[(.*?)\]\(.*?\)")

        for doc in documents:
            text = doc.page_content.strip() if doc.page_content else ""
            if text:
                # 🎯 核心改造：将原始文件路径剥离，仅保留有价值的插图描述，避免污染向量空间
                clean_text = img_clean_pattern.sub(r"【插图：\1】", text)
                clean_text = clean_text.replace("【插图：古籍文献插图】", "").strip()

                if len(clean_text) > 2000:
                    clean_text = clean_text[:2000]

                doc.page_content = clean_text
                valid_docs.append(doc)

        if not valid_docs:
            logger.info("ℹ️ 没有有效切片需要入库。")
            return 0

        total_docs = len(valid_docs)
        total_batches = (total_docs + self.batch_size - 1) // self.batch_size
        logger.info(f"🚀 开始写入向量库，共 {total_docs} 个切片，批大小: {self.batch_size} (共 {total_batches} 批)...")

        total_inserted = 0

        for b_idx in range(total_batches):
            start_i = b_idx * self.batch_size
            end_i = min(start_i + self.batch_size, total_docs)
            batch = valid_docs[start_i:end_i]

            ids = [
                str(
                    uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        str(doc.metadata.get("chunk_id") or doc.metadata.get("doc_id") or f"doc_{start_i + idx}_{int(time.time() * 1000)}")
                    )
                )
                for idx, doc in enumerate(batch)
            ]

            try:
                self.vector_store.add_documents(documents=batch, ids=ids)
                total_inserted += len(batch)
                logger.info(f"  └─ 进度: [{total_inserted}/{total_docs}] 切片已持久化落盘 💾 (批次 {b_idx + 1}/{total_batches})")
            except Exception as e:
                logger.warning(f"⚠️ 批次 [{start_i}~{end_i}] 批量请求失败 ({e})，正在自动切换为单条隔离写入诊断...")
                for sub_doc, sub_id in zip(batch, ids):
                    try:
                        self.vector_store.add_documents(documents=[sub_doc], ids=[sub_id])
                        total_inserted += 1
                    except Exception as single_err:
                        logger.error(f"❌ 剔除异常切片 (ID: {sub_id}, 长度: {len(sub_doc.page_content)}): {single_err}")
                        logger.error(f"   异常文本内容: {repr(sub_doc.page_content[:100])}")

        return total_inserted

    def delete_by_source_files(self, file_names: List[str]) -> int:
        """级联清除被删除或被修改文件的历史切片"""
        if not file_names:
            return 0

        deleted_count = 0
        for name in file_names:
            file_stem = Path(name).stem
            clean_title = file_stem.replace("book_", "").replace("podcast_", "")
            try:
                delete_filter = models.Filter(
                    should=[
                        models.FieldCondition(
                            key="metadata.title",
                            match=models.MatchValue(value=file_stem),
                        ),
                        models.FieldCondition(
                            key="metadata.asset_title",
                            match=models.MatchValue(value=clean_title),
                        ),
                        models.FieldCondition(
                            key="metadata.source",
                            match=models.MatchText(text=name),
                        ),
                    ]
                )
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(filter=delete_filter),
                )
                logger.info(f"🗑️ 已从 Qdrant 彻底清除文件切片: {name} (title: {file_stem})")
                deleted_count += 1
            except Exception as e:
                logger.warning(f"⚠️ 清理 Qdrant 历史切片失败 ({name}): {e}")

        return deleted_count

    def has_sibling_sources(self, title: str, source_id: str, legacy_sources: Optional[List[str]] = None) -> bool:
        """
        判断同一标题下是否还存在【其他来源文档】的切片 🧭
        用于“同名不同内容”文档共存场景 (如 pdf_<名称> 与 pdf_<名称>_<哈希>)：
        此时若仍按标题级联清理，会误删同名的另一份文档，调用方应改用 delete_by_source_ids 精确清理

        :param legacy_sources: 同一文档在离线扫描等历史路径下使用过的来源名 (如 book_<名称>)，
                               这些属于同一份文档而非“另一份文档”，不计入同名冲突
        """
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[models.FieldCondition(key="metadata.asset_title", match=models.MatchValue(value=title))],
                    must_not=[
                        models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))
                        for source in [source_id, *(legacy_sources or [])]
                    ],
                ),
                limit=1,
                with_payload=False,
            )
            return len(points) > 0
        except Exception as e:
            logger.warning(f"⚠️ 检查同名文档切片时出错 (title={title}, source={source_id}): {e}")
            return False

    def delete_by_source_ids(self, source_ids: List[str]) -> int:
        """按 metadata.source 精确删除切片 (不波及同标题的其他文档)"""
        if not source_ids:
            return 0
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.Filter(
                    should=[
                        models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source_id))
                        for source_id in source_ids
                    ]
                ),
            )
            logger.info(f"🗑️ 已按来源精确清除切片: {source_ids}")
            return len(source_ids)
        except Exception as e:
            logger.warning(f"⚠️ 按来源精确清理切片失败 ({source_ids}): {e}")
            return 0

    def similarity_search_with_score(
            self, query: str, k: int = 4, filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[tuple[Document, float]]:
        """执行带相似度得分的高维向量近似最近邻检索 🔍"""
        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter_dict,
        )

    def close(self) -> None:
        """优雅关闭底层的 Qdrant 客户端连接池 🔌"""
        try:
            if hasattr(self, "client") and self.client is not None:
                self.client.close()
        except Exception:
            pass