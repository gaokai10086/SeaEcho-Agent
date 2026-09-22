"""TTS 专用 LLM 处理器：负责全局 AI 导读、章节排版与 TTS 纯文本清洗 🧠"""

from langchain_core.messages import HumanMessage, SystemMessage
from app.core.llm import get_llm
from tts.tts_prompts import (
    TTS_SYSTEM_PROMPT,
    BOOK_GUIDE_PROMPT,
    CHAPTER_MARKDOWN_PROMPT,
    TTS_CLEAN_TEXT_PROMPT,
)


class TTSLLMProcessor:
    """负责 TTS 流程中的 AI 导读、DeepSeek 排版与发音文本清洗 🧠"""

    def __init__(self):
        # 1. 导读大纲模型：需要适度的概括力与洞察力，温度 0.3 🧭
        self.guide_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.3,
            streaming=False,
        )

        # 2. Markdown 智能排版模型：保持结构一致与段落规整，温度 0.2 📝
        self.layout_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.2,
            streaming=False,
        )

        # 3. TTS 发音文本清洗模型：严谨去除符号与标记，温度 0.1 🎙️
        self.clean_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.1,
            streaming=False,
        )

    def generate_book_guide(self, sample_text: str, book_title: str = "") -> str:
        """生成书籍全局 AI 导读 🧭"""
        # 传入 book_title 与 sample_text 填充模板 📑
        prompt_content = BOOK_GUIDE_PROMPT.format(
            book_title=book_title,
            sample_text=sample_text[:4000],
        )

        messages = [
            SystemMessage(content=TTS_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]

        response = self.guide_llm.invoke(messages)
        return str(response.content).strip()

    def format_to_markdown(self, raw_chapter_text: str) -> str:
        """对章节进行智能 Markdown 排版 📝"""
        prompt_content = CHAPTER_MARKDOWN_PROMPT.format(raw_chapter_text=raw_chapter_text)

        messages = [
            SystemMessage(content=TTS_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]

        response = self.layout_llm.invoke(messages)
        res_text = str(response.content).strip()

        # 剥离可能多余的 markdown 代码块包裹
        if res_text.startswith("```markdown"):
            res_text = res_text[11:]
        if res_text.startswith("```"):
            res_text = res_text[3:]
        if res_text.endswith("```"):
            res_text = res_text[:-3]

        return res_text.strip()

    def clean_for_tts(self, raw_text: str) -> str:
        """清洗文本为供 TTS 引擎直接朗读的纯文本 🎙️"""
        # 已修复变量传递匹配问题
        prompt_content = TTS_CLEAN_TEXT_PROMPT.format(chapter_content=raw_text)

        messages = [
            # 已统一挂载全局系统角色
            SystemMessage(content=TTS_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]

        response = self.clean_llm.invoke(messages)
        return str(response.content).strip()