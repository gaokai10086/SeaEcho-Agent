"""
================================================================================
测试模块：Qdrant 向量存储管理端到端验证 (E2E Verification) 🧪
文件路径：tests/test_vector_store.py
测试目标：
    1. 验证 Qdrant 服务连通性与 Collection 自动初始化 🌐
    2. 验证智谱 Embedding-3 文本向量化与批量写入 📦
    3. 验证基于语义相关的高维向量 Top-K 检索与相似度得分 🔍
    4. 验证根据源文件名 (Metadata Filter) 精准清理历史切片 🧹
================================================================================
"""

import time
import sys
from pathlib import Path
from typing import List

# 将项目根目录加入模块搜索路径，确保可以正常导入 app 模块
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langchain_core.documents import Document

from app.rag.vector_store import VectorStoreManager
from app.core.config import QDRANT_URL
from app.core.logger import logger

# 测试专用的临时集合名称（与生产集合隔离，便于测试后清理） 🏷️
TEST_COLLECTION_NAME = f"test_podcast_knowledge_{int(time.time())}"


def generate_mock_documents() -> List[Document]:
    """
    生成模拟的父子知识库切片测试数据 📝
    包含两篇不同主题的播客切片：
    - 播客 A：讨论 Python 异步编程与多线程
    - 播客 B：讨论分布式向量数据库与 Qdrant 架构
    """
    docs = [
        # 播客 A 切片 (ep01_python.md)
        Document(
            page_content="Python 中的 asyncio 模块通过事件循环机制（Event Loop）实现单线程并发 I/O 操作，非常适合高并发网络爬虫与微服务网关。",
            metadata={
                "chunk_id": "ep01_chunk_001",
                "parent_id": "ep01_parent_01",
                "title": "ep01_python",
                "layer": "child_detail",
            },
        ),
        Document(
            page_content="由于全局解释器锁（GIL）的存在，Python 的多线程无法在多核 CPU 上实现真正的 CPU 密集型并行计算，此时应改用 multiprocessing 模块。",
            metadata={
                "chunk_id": "ep01_chunk_002",
                "parent_id": "ep01_parent_01",
                "title": "ep01_python",
                "layer": "child_detail",
            },
        ),
        # 播客 B 切片 (ep02_qdrant.md)
        Document(
            page_content="Qdrant 是用 Rust 开发的企业级向量搜索引擎，支持使用 HNSW 算法进行毫秒级高维向量相似度近似最近邻查找（ANN）。",
            metadata={
                "chunk_id": "ep02_chunk_001",
                "parent_id": "ep02_parent_01",
                "title": "ep02_qdrant",
                "layer": "child_detail",
            },
        ),
        Document(
            page_content="Qdrant 的 Payload 过滤机制允许用户在执行向量检索的同时应用标量元数据条件，实现真正的单阶段混合过滤（Single-stage Filtered HNSW）。",
            metadata={
                "chunk_id": "ep02_chunk_002",
                "parent_id": "ep02_parent_01",
                "title": "ep02_qdrant",
                "layer": "child_detail",
            },
        ),
    ]
    return docs


def run_e2e_vector_store_test():
    """执行端到端测试流程 🚀"""
    logger.info("=" * 60)
    logger.info("🧪 开始执行 Qdrant 向量库端到端（E2E）集成测试")
    logger.info(f"📍 目标服务地址: {QDRANT_URL}")
    logger.info(f"🏷️ 测试集合名称: {TEST_COLLECTION_NAME}")
    logger.info("=" * 60)

    # -------------------------------------------------------------------------
    # 步骤 1：初始化 VectorStoreManager（触发自动建表）
    # -------------------------------------------------------------------------
    logger.info("\n▶️ [步骤 1/4] 初始化 VectorStoreManager 并验证自动建表...")
    manager = VectorStoreManager(
        url=QDRANT_URL,
        collection_name=TEST_COLLECTION_NAME,
        batch_size=2,  # 设为较小的批大小以验证分批逻辑
        vector_size=2048,
    )

    # 验证底层集合确实被创建
    collection_exists = manager.client.collection_exists(TEST_COLLECTION_NAME)
    assert collection_exists, f"❌ 测试集合 {TEST_COLLECTION_NAME} 未能在 Qdrant 中成功创建！"
    logger.info(f"  └─ ✅ 集合存在性验证通过：{TEST_COLLECTION_NAME} 已就绪")

    # -------------------------------------------------------------------------
    # 步骤 2：批量写入模拟数据（验证 Embedding + 幂等 Upsert）
    # -------------------------------------------------------------------------
    logger.info("\n▶️ [步骤 2/4] 批量写入模拟 Document 切片...")
    mock_docs = generate_mock_documents()
    inserted_count = manager.add_documents_in_batches(mock_docs)
    assert inserted_count == len(mock_docs), (
        f"❌ 预期写入 {len(mock_docs)} 条，实际写入 {inserted_count} 条！"
    )
    logger.info(f"  └─ ✅ 批量写入成功，共入库 {inserted_count} 个切片")

    # -------------------------------------------------------------------------
    # 步骤 3：语义相似度检索测试（验证 ANN 召回与得分）
    # -------------------------------------------------------------------------
    logger.info("\n▶️ [步骤 3/4] 执行语义相似度检索测试...")
    test_query = "Rust 编写的高性能向量数据库是如何做索引检索的？"
    logger.info(f"  └─ 检索 Query: '{test_query}'")

    results = manager.similarity_search_with_score(query=test_query, k=2)
    assert len(results) > 0, "❌ 检索未召回任何结果！"

    top_doc, top_score = results[0]
    logger.info(f"  └─ 🥇 Top-1 召回切片 ID: {top_doc.metadata.get('chunk_id')}")
    logger.info(f"  └─ 📊 Top-1 相似度得分 (Cosine): {top_score:.4f}")
    logger.info(f"  └─ 📄 Top-1 内容摘要: {top_doc.page_content[:60]}...")

    # 断言首条召回必须命中 ep02_qdrant 切片，且余弦相似度应当大于 0.4
    assert top_doc.metadata.get("title") == "ep02_qdrant", (
        f"❌ 语义检索排序错误！期望命中 ep02_qdrant，实际命中: {top_doc.metadata.get('title')}"
    )
    assert top_score > 0.4, f"❌ 语义得分偏低 ({top_score})，可能向量计算有误！"
    logger.info("  └─ ✅ 语义相关性与余弦相似度打分断言通过")

    # -------------------------------------------------------------------------
    # 步骤 4：基于源文件名清理切片（验证 Payload Filter 删除）
    # -------------------------------------------------------------------------
    logger.info("\n▶️ [步骤 4/4] 验证按文件源级联删除切片...")
    delete_file_name = "ep01_python.md"
    deleted_files = manager.delete_by_source_files([delete_file_name])
    assert deleted_files == 1, "❌ 删除操作未正确返回成功计数！"

    # 再次使用 Python 相关的 Query 进行检索，验证被删除的切片不再被召回
    python_query = "Python asyncio 事件循环"
    post_delete_results = manager.similarity_search_with_score(query=python_query, k=4)

    remaining_titles = [doc.metadata.get("title") for doc, _ in post_delete_results]
    assert "ep01_python" not in remaining_titles, (
        f"❌ ep01_python 切片未被彻底清理，当前依然召回了: {remaining_titles}"
    )
    logger.info(f"  └─ ✅ 文件 {delete_file_name} 关联切片已彻底从 Qdrant 清除")

    # -------------------------------------------------------------------------
    # 清理环境：删除测试临时集合 🧹
    # -------------------------------------------------------------------------
    logger.info("\n▶️ [环境收尾] 清理测试临时集合...")
    manager.client.delete_collection(collection_name=TEST_COLLECTION_NAME)
    logger.info(f"  └─ 🗑️ 测试集合 {TEST_COLLECTION_NAME} 已销毁")

    logger.info("\n" + "=" * 60)
    logger.info("🎉 Qdrant 向量库端到端测试全部通过（ALL PASSED）！")
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        run_e2e_vector_store_test()
    except Exception as err:
        logger.error(f"❌ 测试运行发生异常: {err}", exc_info=True)
        sys.exit(1)