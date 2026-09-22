"""
================================================================================
模块名称：多 Provider 动态大模型统一初始化工厂 (Pure Tiered LLM Factory) 🤖
模块路径：app/core/llm.py
核心职责：
    1. 由 provider + model_tier 严格查表映射
    2. 全量参数显式传递 (provider, model_tier, temperature, streaming)
    3. 严格执行采样温度 [0.0, 2.0] 安全截断与多 Provider 实例路由
================================================================================
"""

from typing import Literal
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from app.core.config import (
    DEEPSEEK_API_KEY,
    LLM_BASE_URL,
    DEEPSEEK_MODEL_FLASH,
    DEEPSEEK_MODEL_PRO,
    GEMINI_API_KEY,
    GEMINI_MODEL_FLASH,
    GEMINI_MODEL_PRO,
)
from app.core.logger import logger

# 模型矩阵：由 config.py 与 .env 环境变量统一定义具体模型字符串 🗺️
MODEL_MATRIX = {
    "deepseek": {
        "flash": DEEPSEEK_MODEL_FLASH,  # deepseek-chat
        "pro": DEEPSEEK_MODEL_PRO,      # deepseek-reasoner
    },
    "gemini": {
        "flash": GEMINI_MODEL_FLASH,    # gemini-2.0-flash-exp
        "pro": GEMINI_MODEL_PRO,        # gemini-1.5-pro
    },
}


def get_llm(
        provider: Literal["deepseek", "gemini"],
        model_tier: Literal["flash", "pro"],
        temperature: float,
        streaming: bool,
        max_retries: int = 3,
) -> BaseChatModel:
    """
    极简全显式大模型工厂接口 🚀

    :param provider: 大模型提供商 ('deepseek' 或 'gemini')
    :param model_tier: 模型算力层级 ('flash' 极速版 或 'pro' 旗舰推理版)
    :param temperature: 采样温度 [0.0, 2.0]
    :param streaming: 是否开启 Token 流式响应
    :param max_retries: 偶发超时重试次数
    """
    # 1. 采样温度合法性安全检查 🛡️
    if not (0.0 <= temperature <= 2.0):
        logger.warning(f"⚠️ 采样温度 temperature={temperature} 超出范围 [0.0, 2.0]，已自动修正！")
        temperature = max(0.0, min(temperature, 2.0))

    # 2. 校验 Provider 与 Tier 🧩
    selected_provider = provider.lower()
    if selected_provider not in MODEL_MATRIX:
        raise ValueError(f"❌ 不支持的 Provider: '{selected_provider}'，仅支持 'deepseek' 或 'gemini'")

    if model_tier not in MODEL_MATRIX[selected_provider]:
        raise ValueError(f"❌ Provider '{selected_provider}' 不支持 '{model_tier}' 级别")

    # 严格从 MODEL_MATRIX 读取映射模型，杜绝硬编码
    target_model = MODEL_MATRIX[selected_provider][model_tier]

    # 3. 实例化 Google Gemini 🪐
    if selected_provider == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "❌ 检测到使用 Gemini，但未安装依赖！请在终端运行: pip install langchain-google-genai"
            )

        logger.info(
            f"🪐 [LLM Factory] 加载 Google Gemini | 规格: {model_tier.upper()} ({target_model}) | Temp: {temperature} | 流式: {streaming}"
        )
        return ChatGoogleGenerativeAI(
            model=target_model,
            google_api_key=GEMINI_API_KEY,
            temperature=temperature,
            streaming=streaming,
            max_retries=max_retries,
        )

    # 4. 实例化 DeepSeek 🐋
    else:
        logger.info(
            f"🐋 [LLM Factory] 加载 DeepSeek | 规格: {model_tier.upper()} ({target_model}) | Temp: {temperature} | 流式: {streaming}"
        )
        return ChatOpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=LLM_BASE_URL,
            model=target_model,
            temperature=temperature,
            streaming=streaming,
            max_retries=max_retries,
        )