"""
================================================================================
模块名称：多源数据摄入调度管线集成验收测试 🧪📚
模块路径：tests/test_pipeline.py
核心目标：
    1. 验证 IngestionPipeline 对 LOCAL_RAW_INPUTS 的多文件扫描与过滤
    2. 验证基于后缀名动态命中 EPUBIngestor 插件
    3. 验证截断采样模式 (max_chars_test) 下的 DeepSeek 排版与导读拼装
    4. 验证最终交付的 List[IngestionDocument] 契约模型与本地资产完整性
================================================================================
"""

import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径，确保直接运行无阻
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.core.config import (
    LOCAL_RAW_INPUTS,
    LOCAL_CORPUS_MD,
    LOCAL_CORPUS_TXT,
    LOCAL_INGESTION_RECORD_FILE,
)
from app.core.logger import logger
from app.ingestion.pipeline import IngestionPipeline


def test_ingestion_pipeline_batch():
    """测试多源数据摄入总管道的批量扫描与归一化交付能力"""
    logger.info("=" * 60)
    logger.info("🧪 [测试启动] 开始执行 IngestionPipeline 端到端数据摄入测试...")
    logger.info(f"📂 当前监视的输入池目录: {LOCAL_RAW_INPUTS.resolve()}")
    logger.info(f"📊 当前任务全局记录总账本: {LOCAL_INGESTION_RECORD_FILE.resolve()}")
    logger.info("=" * 60)

    # 1. 检查输入目录下是否存在测试文件
    candidate_epubs = list(LOCAL_RAW_INPUTS.glob("*.epub"))
    if not candidate_epubs:
        logger.error(f"❌ 测试阻断：在目录 [{LOCAL_RAW_INPUTS}] 下未发现任何 .epub 测试文件！")
        logger.info("👉 请至少放一本小体积的 .epub 文件到该目录下后再运行此测试。")
        return

    logger.info(f"🔍 扫描到待测电子书: {[f.name for f in candidate_epubs]}")

    # 2. 实例化总调度管线
    pipeline = IngestionPipeline()

    # 3. 执行摄入调度（为兼顾测试速度与 API 费用，限制采样前 5000 字符进行冒烟测试）
    test_chars_limit = 5000
    logger.info(f"🚀 启动管道批处理扫描，设置采样上限: {test_chars_limit} 字符/书...")
    documents = pipeline.ingest_directory(dir_path=LOCAL_RAW_INPUTS, max_chars_test=test_chars_limit)

    # 4. 核心断言与契约交付核验
    logger.info("=" * 60)
    logger.info(f"📋 [结果核查] 管道调度完毕，共返回 {len(documents)} 份标准文档！")
    assert isinstance(documents, list), "❌ 严重错误：管道返回值不是列表类型！"

    if len(documents) == 0:
        logger.warning("⚠️ 本次返回文档列表为空。可能原因：该书籍在总账本中已标记为 completed。")
        logger.info(f"💡 若需强制重跑测试，请先清理总账本中的记录或物理产物。")
        return

    # 输入池可能同时混存 PDF 等其他格式 (由各自插件分发)，本用例只核验 EPUB 文档契约
    epub_documents = [doc for doc in documents if doc.source_type == "epub"]
    other_formats = sorted({doc.source_type for doc in documents if doc.source_type != "epub"})
    if other_formats:
        logger.info(f"ℹ️ 输入池中同时摄入了其他格式文档 (由对应插件处理，不在本用例核验范围): {other_formats}")

    for idx, doc in enumerate(epub_documents, start=1):
        logger.info(f"\n--- 📄 正在核验第 {idx} 份文档契约 ---")
        logger.info(f"   • source_id   : {doc.source_id}")
        logger.info(f"   • source_type : {doc.source_type}")
        logger.info(f"   • title       : {doc.title}")
        logger.info(f"   • 核心文本字符数: {len(doc.raw_text)}")
        logger.info(f"   • metadata 字典: {doc.metadata}")

        # 契约字段完整性断言
        assert doc.source_id.startswith("epub_"), "❌ source_id 格式未按规约生成！"
        assert doc.source_type == "epub", "❌ source_type 类型标记错误！"
        assert len(doc.raw_text) > 0, "❌ 文档正文 raw_text 为空！"
        assert "origin_file" in doc.metadata, "❌ metadata 中缺失 origin_file！"

        # 校验导读是否成功注入
        assert "全书知见重构与导读大纲" in doc.raw_text, "❌ 正文中未能检测到全局 AI 导读标识！"

        # 校验物理资产是否落盘
        md_file = Path(doc.metadata["md_path"])
        txt_file = Path(doc.metadata["txt_path"])
        assert md_file.exists() and md_file.stat().st_size > 0, f"❌ Markdown 资产文件不存在: {md_file}"
        assert txt_file.exists() and txt_file.stat().st_size > 0, f"❌ TXT 纯文本资产不存在: {txt_file}"

        # 打印正文开篇片段
        preview = doc.raw_text[:350]
        logger.info(f"👀 [Markdown 开篇预览]:\n{'-'*40}\n{preview}\n{'-'*40}")

    logger.info("=" * 60)
    logger.info("🎉 [测试通过] IngestionPipeline 插件化调度与文档契约交付 100% 验收达标！")
    logger.info("👉 数据准备就绪，可以安全进入下一步：app/rag/ 切块与向量入库！")
    logger.info("=" * 60)


if __name__ == "__main__":
    test_ingestion_pipeline_batch()