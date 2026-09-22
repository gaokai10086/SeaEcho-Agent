"""
测试真实 Markdown 语料库的分层切分 🧪
"""

from app.core.config import LOCAL_CORPUS_MD
from app.rag.data_loader import HierarchicalDocSplitter
from app.core.logger import logger


def test_real_corpus():
    logger.info(f"正在从目录读取数据: {LOCAL_CORPUS_MD}")

    splitter = HierarchicalDocSplitter(
        child_chunk_size=500,
        child_chunk_overlap=50
    )

    # 扫描真实语料库
    parent_docs, child_docs = splitter.process_corpus_directory(
        corpus_dir=LOCAL_CORPUS_MD,
        doc_type="book"
    )

    if not parent_docs:
        print("⚠️ 未在目录下找到 .md 文件，请确认路径是否正确。")
        return

    # 打印前 1 个父文档示例
    print("\n" + "=" * 60)
    print("🌟 【父文档示例 (AI 全局导读)】:")
    print(f"标题: {parent_docs[0].metadata.get('title')}")
    print(f"Parent ID: {parent_docs[0].metadata.get('doc_id')}")
    print(f"导读内容预览 (前 200 字):\n{parent_docs[0].page_content[:200]}...")

    # 打印前 2 个子切片示例
    print("\n" + "=" * 60)
    print(f"🌟 【子切片示例 (共切出 {len(child_docs)} 个子切片)】:")
    for i, child in enumerate(child_docs[:2]):
        print(f"\n--- 子切片 #{i + 1} ---")
        print(f"所属 Parent ID: {child.metadata.get('parent_id')}")
        print(f"Chunk 索引: {child.metadata.get('chunk_index')}/{child.metadata.get('total_chunks')}")
        print(f"内容预览: {child.page_content[:150]}...")


if __name__ == "__main__":
    test_real_corpus()