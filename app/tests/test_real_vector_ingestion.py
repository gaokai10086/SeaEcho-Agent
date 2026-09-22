"""
================================================================================
测试脚本：RAG 本地文件读取 ➔ 切块 ➔ 真实向量入库端到端冒烟测试 🧪🚀
文件路径：test_real_vector_ingestion.py
测试目标：
    1. 真实从本地磁盘读取 Markdown 语料文件
    2. 真实触发父子分层与图文多模态切块
    3. 真实调用 Embedding 模型生成向量
    4. 真实写入 Qdrant 向量数据库并检索验证 Payload
    5. 测试完成后幂等清理，保证开发环境零污染
================================================================================
"""

import sys
import uuid
from pathlib import Path

# 确保项目根目录在 sys.path 中
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.core.config import LOCAL_CORPUS_MD, QDRANT_PODCAST_COLLECTION
from app.core.logger import logger
from app.rag.pipeline import RAGPipeline


def run_e2e_ingestion_test():
    print("\n" + "=" * 70)
    print("🚀 开始执行：本地文件读取 ➔ 物理切块 ➔ 真实向量写入 Qdrant 冒烟测试")
    print("=" * 70)

    corpus_dir = Path(LOCAL_CORPUS_MD)
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # 1. 动态在语料目录造一个带图文、符合标准的真实测试 Markdown 文件
    unique_mark = uuid.uuid4().hex[:6]
    test_file_name = f"book_冒烟测试建筑史_{unique_mark}.md"
    test_file_path = corpus_dir / test_file_name

    sample_md_content = f"""# 📖 全书导读与知识大纲
这是一份用于验证端到端入库真实链路的测试样例文档。
核心探讨营造法式与数字化建筑结构分析。

---
# 📜 校对正文
中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。
![佛光寺大殿剖面图](assets/images/foguang_temple_{unique_mark}.png)
梁思成先生于山西五台山发现了建于唐大中十一年的佛光寺大殿，打破了日本学界所谓中国已无唐代木构的断言。
斗拱既能承受屋顶重力，又具备出色的抗震韧性。
"""

    print(f"📝 [Step 1] 正在生成真实测试文件: {test_file_path.name}")
    with open(test_file_path, "w", encoding="utf-8") as f:
        f.write(sample_md_content)

    pipeline = RAGPipeline()
    vector_mgr = pipeline.vector_manager
    client = vector_mgr.client

    try:
        # 2. 运行流水线：扫描目标目录，触发读取、切块与真实写入
        print(f"🔄 [Step 2] 驱动 RAGPipeline 扫描并执行真实入库...")
        result = pipeline.run(target_dir=corpus_dir)
        print(f"📊 流水线返回执行报告: {result}")

        assert result["status"] == "success", "流水线状态未返回 success！"
        assert result["processed_chunks"] > 0, "没有切片被持久化入库！"

        # 3. 直连 Qdrant 查询刚才写入的真实切片
        print(f"🔍 [Step 3] 直连 Qdrant [{QDRANT_PODCAST_COLLECTION}] 验证点位与 Payload...")

        # 构建按来源文件名精准匹配的过滤器
        search_filter = Filter(
            must=[
                FieldCondition(
                    key="metadata.source",
                    match=MatchValue(value=str(test_file_path))
                )
            ]
        )

        scroll_res, _ = client.scroll(
            collection_name=QDRANT_PODCAST_COLLECTION,
            scroll_filter=search_filter,
            limit=20,
            with_payload=True,
            with_vectors=False
        )

        points_count = len(scroll_res)
        print(f"✅ 从 Qdrant 中成功检索到该文档关联的真实切片数: {points_count} 个")
        assert points_count > 0, f"未能从 Qdrant 查询到文件 [{test_file_name}] 的切片！"

        # 4. 细粒度校验 Payload 属性（父子层级、图片路径是否保留）
        found_parent = False
        found_image_chunk = False

        for pt in scroll_res:
            payload = pt.payload
            meta = payload.get("metadata", {})
            print(f"  └─ 切片 ID: {pt.id} | Layer: {meta.get('layer')} | 标题: {meta.get('asset_title')}")

            if meta.get("is_parent") is True:
                found_parent = True
                print(f"     ✅ 命中父级切片！导读全量长度: {len(meta.get('full_guide_content', ''))} 字符")

            if meta.get("image_paths"):
                found_image_chunk = True
                print(f"     🖼️ 命中图文子切片！关联插图: {meta.get('image_paths')}")

        assert found_parent, "未能在 Qdrant 中找到父级导读切片！"
        assert found_image_chunk, "未能在子切片的 Payload 中找到关联的图片路径！"

        print("\n🎉 [Step 4] 真实读取 ➔ 切块 ➔ 写入 Qdrant 全流程完全打通！")

    finally:
        # 5. 清理现场（保证测试幂等、无害）
        print("\n🧹 [Step 5] 正在执行环境回滚清理...")
        # A. 从 Qdrant 物理清除该测试文件的向量点
        vector_mgr.delete_by_source_files([test_file_name])
        # B. 删除磁盘上的临时测试文件
        if test_file_path.exists():
            test_file_path.unlink()
            print(f"  └─ 已删除本地临时文件: {test_file_path.name}")
        # C. 从账本中抹去临时记录
        pipeline.tracker.clean_deleted_files({f.name for f in corpus_dir.glob("*.md")})
        pipeline.tracker.save_records()
        print("✨ 数据库与磁盘环境已恢复如初。")


if __name__ == "__main__":
    try:
        run_e2e_ingestion_test()
        print("\n" + "=" * 70)
        print("🏁 端到端冒烟测试圆满通过 (All Passed)！系统具备生产可用性。")
        print("=" * 70 + "\n")
    except Exception as e:
        print(f"\n❌ 测试失败，捕获到异常: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)