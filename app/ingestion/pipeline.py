"""
================================================================================
模块名称：多源异构数据摄入调度中枢 (Plugin-Based Ingestion Pipeline) 🚀📚
模块路径：app/ingestion/pipeline.py
核心职责：
    1. 动态管理各输入源解析插件 (EPUB / 未来 PDF / 未来 ASR)
    2. 基于 ALL_SUPPORTED_EXTENSIONS 与插件注册表执行双重安全路由派发 🛡️
    3. 单文件级与批处理级双层异常隔离沙盒，确保批量处理与 API 调用不中断
    4. 对接全局统一任务总账本 (TaskTracker)，防止算力重复浪费
    5. 统一归一化输出 List[IngestionDocument]，为后续 RAG 向量入库提供无缝衔接
================================================================================
"""

from pathlib import Path
from typing import List, Optional, Dict

from app.core.config import (
    LOCAL_RAW_INPUTS,
    LOCAL_INGESTION_RECORD_FILE,
    init_all_directories,
    ALL_SUPPORTED_EXTENSIONS,
)
from app.core.logger import logger
from app.core.tracker import TaskTracker
from app.ingestion.base import BaseIngestor, IngestionDocument
from app.ingestion.epub.ingestor import EPUBIngestor
from app.ingestion.pdf.ingestor import PDFIngestor


class IngestionPipeline:
    """多源异构数据摄入总控调度引擎"""

    def __init__(self):
        # 1. 确保系统底层所有存储与记录目录就绪
        init_all_directories()

        # 2. 统一任务进度追踪器（使用全局统一总账本）
        self.tracker = TaskTracker(LOCAL_INGESTION_RECORD_FILE)

        # 3. 后缀到解析插件实例的策略路由注册表
        self._registry: Dict[str, BaseIngestor] = {}

        # 4. 挂载默认实现的解析器
        self._register_default_ingestors()

    def register_ingestor(self, ingestor: BaseIngestor) -> None:
        """
        动态注册一个新的格式解析器插件 🔌
        依据插件自声明的 supported_suffixes 自动完成路由绑定
        """
        for suffix in ingestor.supported_suffixes:
            clean_suffix = suffix.lower().strip()
            self._registry[clean_suffix] = ingestor
            logger.debug(f"🧩 [Plugin Registered] 后缀 [{clean_suffix}] -> 处理器: {ingestor.__class__.__name__}")

    def _register_default_ingestors(self) -> None:
        """注册系统出厂内置的输入源适配器"""
        # 挂载 EPUB 电子书解析器
        self.register_ingestor(EPUBIngestor())

        # 挂载 PDF 文档解析器 (PyMuPDF，面向带有效文字层的原生文本型 PDF)
        self.register_ingestor(PDFIngestor())

        # 🚀 未来扩展示例（只需两行，零侵入扩展）：
        # from app.ingestion.asr.ingestor import ASRIngestor
        # self.register_ingestor(ASRIngestor())

    def ingest_file(self, file_path: Path, max_chars_test: Optional[int] = None) -> Optional[IngestionDocument]:
        """
        统一单文件摄入路由入口 📥
        自动嗅探文件扩展名，从注册表中寻址最匹配的 Ingestor 进行处理
        """
        if not file_path.exists():
            logger.error(f"❌ 待摄入文件物理路径不存在: {file_path}")
            return None

        suffix = file_path.suffix.lower()

        # 🎯 门禁 1：系统全局白名单校验
        if suffix not in set(ALL_SUPPORTED_EXTENSIONS):
            logger.warning(f"🚫 [全局白名单拦截] 文件格式 [{suffix}] 未在 ALL_SUPPORTED_EXTENSIONS 中定义: {file_path.name}")
            return None

        # 🎯 门禁 2：插件就绪校验
        ingestor = self._registry.get(suffix)
        if not ingestor:
            logger.warning(f"⚠️ 格式 [{suffix}] 已列入白名单，但尚未挂载对应解析插件 (如 ASR)，跳过文件: {file_path.name}")
            return None

        logger.info(f"📥 正在调度插件 [{ingestor.__class__.__name__}] 解析: {file_path.name}")

        # 🎯 门禁 3：单文件异常沙盒隔离
        try:
            return ingestor.ingest(file_path, max_chars_test=max_chars_test)
        except Exception as e:
            logger.error(f"❌ 解析插件执行发生异常中断 《{file_path.name}》: {e}", exc_info=True)
            return None

    def ingest_directory(
        self,
        dir_path: Optional[Path] = None,
        max_chars_test: Optional[int] = None,
    ) -> List[IngestionDocument]:
        """
        统一多模态混合目录批量扫描摄入 📂
        无论输入目录下混存了多少种格式，自动嗅探分发，汇聚输出标准文档列表
        """
        target_dir = dir_path or LOCAL_RAW_INPUTS
        if not target_dir.exists():
            logger.warning(f"📂 目标扫描目录不存在: {target_dir}")
            return []

        # 🎯 核心优化：取“系统全局支持白名单”与“当前已就绪插件”的交集进行扫描
        active_suffixes = tuple(set(self._registry.keys()) & set(ALL_SUPPORTED_EXTENSIONS))

        if not active_suffixes:
            logger.warning("📂 当前系统中既满足全局白名单又注册了有效插件的后缀为空")
            return []

        # 扫描该目录下所有在白名单且有插件支持的候选文件
        all_candidate_files = [
            f for f in target_dir.glob("*")
            if f.is_file() and f.suffix.lower() in active_suffixes
        ]

        if not all_candidate_files:
            logger.warning(f"📂 目录 [{target_dir}] 下未发现就绪后缀 ({active_suffixes}) 的输入文件")
            return []

        # 过滤出总账本中尚未完成的任务
        pending_files = [f for f in all_candidate_files if not self.tracker.is_done(f.name)]
        logger.info(
            f"📊 扫描目录 [{target_dir.name}] 发现 {len(all_candidate_files)} 个支持文件，"
            f"待处理: {len(pending_files)} 个"
        )

        delivered_docs: List[IngestionDocument] = []
        for file_path in pending_files:
            # 异常已由 ingest_file 内部捕获隔离，此处直接接收结果
            doc = self.ingest_file(file_path, max_chars_test=max_chars_test)
            if doc:
                delivered_docs.append(doc)

        logger.info(f"🎉 批量数据摄入流程结束！成功交付 {len(delivered_docs)} 份标准化文档资产")
        return delivered_docs