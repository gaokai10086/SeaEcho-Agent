"""
================================================================================
模块名称：数据摄入层抽象基类与通用模型契约 📐🏛️
模块路径：app/ingestion/base.py
核心职责：
    1. 统一多模态资产载体 (MediaAsset) 与入库文档模型 (IngestionDocument)
    2. 声明所有异构解析器的抽象父类 (BaseIngestor)
    3. 规范 supported_suffixes 与 ingest 核心契约，消除上层调度的格式差异
================================================================================
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pathlib import Path
from pydantic import BaseModel, Field


class MediaAsset(BaseModel):
    """
    多模态资产通用载体 (图片、图版、音频切片等) 🖼️🎙️
    """
    file_name: str = Field(..., description="物理文件名 (如 fig_01.jpg, clip_01.wav)")
    file_path: str = Field(..., description="物理绝对路径或相对于统一资产目录的相对路径")
    caption: str = Field(default="", description="原书图注、图片描述或音频时间戳说明")
    media_type: str = Field(default="image", description="媒体资产类型: image / audio / video")
    extra: Dict[str, Any] = Field(default_factory=dict, description="其他扩展属性 (如图片尺寸、分辨率等)")


class IngestionDocument(BaseModel):
    """
    摄入层标准化文档契约 (下游切片与入库的唯一通用输入对象) 📜
    """
    source_id: str = Field(..., description="全局唯一标识 (如 epub_zhongguo_shiku, asr_podcast_vol1)")
    source_type: str = Field(..., description="数据来源协议: epub / asr / pdf / web")
    title: str = Field(..., description="作品、章节或播客节目的标准化标题")
    raw_text: str = Field(..., description="清洗规整后的正文内容 (推荐为标准 Markdown 格式)")
    media_assets: List[MediaAsset] = Field(
        default_factory=list,
        description="该文档关联的多模态物理资产清单 (如内嵌图版、音频文件)"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="业务元数据 (如作者、年代、图号映射、全书 AI 导读等)"
    )


class BaseIngestor(ABC):
    """
    所有数据源解析器必须继承的抽象基类 (契约约束) 🛠️
    """

    @property
    @abstractmethod
    def supported_suffixes(self) -> List[str]:
        """
        核心抽象属性：声明当前解析器插件支持的文件扩展名列表 🔌
        例如: ['.epub'] 或 ['.mp3', '.wav']
        """
        pass

    @abstractmethod
    def ingest(
        self,
        file_path: Path,
        max_chars_test: Optional[int] = None,
        **kwargs
    ) -> Optional[IngestionDocument]:
        """
        核心抽象方法：负责将特定介质的单文件解析并转换为标准化 IngestionDocument 契约对象 📖

        :param file_path: 待解析的本地物理文件路径 (Path 对象)
        :param max_chars_test: 测试截断字符数 (控制测试成本)
        :param kwargs: 额外扩展参数
        :return: 标准化文档对象 IngestionDocument (解析失败则返回 None)
        """
        pass

    def validate_file(self, input_path: Path, expected_suffix: Optional[str] = None) -> bool:
        """
        通用辅助校验方法：检查文件是否存在、非空以及后缀名是否匹配 🛡️
        """
        if not input_path.exists():
            raise FileNotFoundError(f"待处理文件不存在: {input_path}")
        if input_path.stat().st_size == 0:
            raise ValueError(f"目标文件内容为空 (0 字节): {input_path}")
        if expected_suffix and input_path.suffix.lower() != expected_suffix.lower():
            raise ValueError(f"文件格式不匹配，期望 {expected_suffix}，实际为 {input_path.suffix}")
        return True