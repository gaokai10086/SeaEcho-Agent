"""
增量切分与追踪逻辑验证脚本 🧪
模拟语料的【新增 ➔ 无变动 ➔ 内容修改 ➔ 物理删除】完整生命周期。
"""

import tempfile
import time
from pathlib import Path
from app.rag.data_loader import HierarchicalDocSplitter
from app.rag.doc_tracker import CorpusDocTracker
from app.core.logger import logger


def run_incremental_test():
    # 1. 创建临时语料目录与临时追踪记录文件，避免污染正式数据 📁
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_corpus_dir = Path(temp_dir) / "corpus"
        temp_corpus_dir.mkdir()
        temp_tracker_file = Path(temp_dir) / "tracker_test.json"

        # 实例化切块器并指向临时 tracker 文件 ⚙️
        splitter = HierarchicalDocSplitter(child_chunk_size=100, child_chunk_overlap=20)
        splitter.tracker = CorpusDocTracker(record_file=temp_tracker_file)

        test_file = temp_corpus_dir / "lesson_01.md"

        # ========================================================
        # 场景 1：首次新增文件 🆕
        # ========================================================
        logger.info("\n--- [测试场景 1] 首次新增文档 ---")
        test_file.write_text(
            "# 导读\n这是课程导读大纲。\n\n---\n# 📜 校对正文\n这是第一段正文内容，详细讲解技术原理。\n这是第二段正文内容。",
            encoding="utf-8"
        )

        parents, children, deleted = splitter.process_corpus_directory(temp_corpus_dir)
        print(f"📊 结果 -> 新增父文档: {len(parents)} 个, 新增子切片: {len(children)} 个, 删除: {deleted}")
        assert len(parents) == 1, "场景 1 失败：应生成 1 个父文档"
        assert len(children) >= 1, "场景 1 失败：应生成子切片"
        assert len(deleted) == 0, "场景 1 失败：不应有删除记录"

        # ========================================================
        # 场景 2：未做修改再次扫描 ⏩
        # ========================================================
        logger.info("\n--- [测试场景 2] 无变动再次扫描 ---")
        parents, children, deleted = splitter.process_corpus_directory(temp_corpus_dir)
        print(f"📊 结果 -> 新增父文档: {len(parents)} 个, 新增子切片: {len(children)} 个, 删除: {deleted}")
        assert len(parents) == 0, "场景 2 失败：未修改文件不应重复切分"
        assert len(children) == 0, "场景 2 失败：未修改文件不应生成切片"

        # ========================================================
        # 场景 3：修改文件内容 🔄
        # ========================================================
        logger.info("\n--- [测试场景 3] 修改文件内容后扫描 ---")
        time.sleep(0.05)  # 确保 mtime 时间戳发生微小递增
        test_file.write_text(
            "# 导读\n更新后的导读大纲。\n\n---\n# 📜 校对正文\n更新后的正文内容，增加了全新的知识点。",
            encoding="utf-8"
        )

        parents, children, deleted = splitter.process_corpus_directory(temp_corpus_dir)
        print(f"📊 结果 -> 新增父文档: {len(parents)} 个, 新增子切片: {len(children)} 个, 删除: {deleted}")
        assert len(parents) == 1, "场景 3 失败：修改内容后应重新切分"
        assert len(children) >= 1, "场景 3 失败：应生成新的子切片"

        # ========================================================
        # 场景 4：物理删除文件 🗑️
        # ========================================================
        logger.info("\n--- [测试场景 4] 物理删除文件后扫描 ---")
        test_file.unlink()  # 删除本地文件

        parents, children, deleted = splitter.process_corpus_directory(temp_corpus_dir)
        print(f"📊 结果 -> 新增父文档: {len(parents)} 个, 新增子切片: {len(children)} 个, 删除: {deleted}")
        assert "lesson_01.md" in deleted, "场景 4 失败：应准确识别被删除的文件名"

        logger.info("\n🎉 所有增量切分测试场景均已顺利通过！")


if __name__ == "__main__":
    run_incremental_test()