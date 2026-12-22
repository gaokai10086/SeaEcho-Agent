"""
================================================================================
模块名称：RAG 金标评估测试集数据契约 (Gold Evaluation Schemas) 📐🧪
模块路径：evaluation/schemas.py
核心职责：
    1. 用 Pydantic 定义单条金标测试题 (EvalCase) 与金标来源证据 (ExpectedSource) 的结构
    2. 定义测试题类别、难度、审核状态的受控取值
    3. 在模型层约束跨字段的一致性 (无答案题不得携带金标来源、页码区间合法等)

设计原则：
    - 金标证据以“原文片段 + PDF 物理页码”表达，不绑定任何 Chunk ID，
      这样切片策略调整后测试集仍然有效。
    - review_status 只能由人工修改，任何脚本都不得自动把它置为 approved。
================================================================================
"""

import re
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# 测试题编号：PDF_<三位序号>，全局唯一且稳定
CASE_ID_PATTERN = re.compile(r"^PDF_\d{3}$")

# 无答案题的来源类型目前只支持 PDF 文档
SUPPORTED_SOURCE_TYPES = ("pdf",)


class Category(str, Enum):
    """测试题类别"""

    EXACT_KEYWORD = "exact_keyword_retrieval"          # 精确关键词检索
    SEMANTIC = "semantic_retrieval"                    # 语义相似检索
    DOCUMENT_SECTION = "document_section_retrieval"    # 指定文档与章节检索
    MULTI_PAGE = "multi_page_retrieval"                # 多段落及跨页检索
    CROSS_CHAPTER = "cross_chapter_synthesis"          # 跨章节综合问答
    UNANSWERABLE = "unanswerable"                      # 文档无答案测试


class Difficulty(str, Enum):
    """题目难度"""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ReviewStatus(str, Enum):
    """人工审核状态 (只能由人工修改)"""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ExpectedSource(BaseModel):
    """单条金标来源证据：可在指定 PDF 页面中逐字核验的原文片段"""

    source_id: str = Field(..., min_length=1, description="目标文档标识 (与向量库 metadata.source 一致)")
    source_type: str = Field("pdf", description="来源类型，当前仅支持 pdf")
    title: str = Field(..., min_length=1, description="文档标题")
    chapter: str = Field(..., min_length=1, description="一级章节名称 (如“第四章 千年莫高窟”)")
    section: str = Field(..., min_length=1, description="二级小节名称 (如“藏经洞文书的发现与流散”)")
    page_start: int = Field(..., ge=1, description="证据所在的 PDF 物理页码起点 (从 1 开始)")
    page_end: int = Field(..., ge=1, description="证据所在的 PDF 物理页码终点 (含)")
    evidence_text: str = Field(..., min_length=1, description="可在对应页面核验的简短原文证据 (逐字摘录)")
    contribution: Optional[str] = Field(
        default=None,
        description="该证据对标准答案的贡献说明 (多证据题必填，用于判断证据是否“必要”)",
    )

    @field_validator("source_type")
    @classmethod
    def _check_source_type(cls, value: str) -> str:
        if value not in SUPPORTED_SOURCE_TYPES:
            raise ValueError(f"不支持的来源类型: {value}，当前仅支持 {SUPPORTED_SOURCE_TYPES}")
        return value

    @model_validator(mode="after")
    def _check_page_order(self) -> "ExpectedSource":
        if self.page_start > self.page_end:
            raise ValueError(f"page_start ({self.page_start}) 不能大于 page_end ({self.page_end})")
        return self


class EvalCase(BaseModel):
    """单条金标测试题 (JSONL 中的一行)"""

    case_id: str = Field(..., description="全局唯一且稳定的题目编号，格式 PDF_<三位序号>")
    dataset_version: str = Field(..., min_length=1, description="所属测试集版本号")
    category: Category = Field(..., description="测试题类别")
    difficulty: Difficulty = Field(..., description="题目难度")
    question: str = Field(..., min_length=1, description="实际测试问题")
    answerable: bool = Field(..., description="当前目标文档是否包含充分的答案依据")
    expected_answer: str = Field(..., min_length=1, description="标准答案；无答案题填写预期拒答行为")
    expected_key_points: List[str] = Field(default_factory=list, description="答案必须包含的核心事实")
    expected_sources: List[ExpectedSource] = Field(default_factory=list, description="全部必要的金标来源证据")
    tags: List[str] = Field(default_factory=list, description="主题标签")
    review_status: ReviewStatus = Field(ReviewStatus.PENDING, description="人工审核状态 (只能由人工修改)")
    note: Optional[str] = Field(default=None, description="出题说明、易混淆点或待人工确认的事项")

    @field_validator("case_id")
    @classmethod
    def _check_case_id(cls, value: str) -> str:
        if not CASE_ID_PATTERN.match(value):
            raise ValueError(f"case_id 格式不正确: {value!r}，应为 PDF_<三位序号>")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> "EvalCase":
        # 无答案题：不得携带任何金标来源与关键事实
        if not self.answerable:
            if self.category is not Category.UNANSWERABLE:
                raise ValueError("answerable=false 的题目 category 必须为 unanswerable")
            if self.expected_sources:
                raise ValueError("无答案题不得包含金标来源 (expected_sources 必须为空)")
            if self.expected_key_points:
                raise ValueError("无答案题不得包含关键事实 (expected_key_points 必须为空)")
            return self

        # 有答案题：必须至少有一条原文证据
        if not self.expected_sources:
            raise ValueError("有答案题必须至少包含一条金标来源证据")
        # 多证据题：至少两处带实际贡献说明的证据，且分布在不同页码
        if self.category is Category.MULTI_PAGE:
            contributing = [s for s in self.expected_sources if s.contribution]
            if len(contributing) < 2:
                raise ValueError("多证据题必须包含至少两处带有 contribution 说明的必要证据")
            spans = {(s.page_start, s.page_end) for s in contributing}
            if len(spans) < 2:
                raise ValueError("多证据题的必要证据必须分布在不同页码")
        # 跨章节题：证据必须来自两个及以上不同章节
        if self.category is Category.CROSS_CHAPTER:
            chapters = {s.chapter for s in self.expected_sources}
            if len(chapters) < 2:
                raise ValueError("跨章节综合题的证据必须来自至少两个不同章节")
        return self
