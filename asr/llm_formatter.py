"""负责 ASR 语音识别结果的纠错、时间轴导读生成与排版优化 🎙️"""

from langchain_core.messages import HumanMessage, SystemMessage
from app.core.llm import get_llm
from asr.asr_prompts import (
    ASR_CORRECTION_SYSTEM_PROMPT,  # 用于第一步：让 AI 扮演纠错专家
    ASR_PODCAST_SYSTEM_PROMPT,  # 用于第二步：让 AI 扮演播客知识架构师
    ASR_TIMELINE_GUIDE_PROMPT  # 用于第二步：带时间轴的康奈尔导读模板
)


class ASRLLMProcessor:
    """负责 ASR 语音识别结果的上下文纠错与时间轴高密度知识提取 🎙️"""

    def __init__(self):
        """初始化大模型实例 ⚙️"""
        # 1. 语音纠错模型：需要极高保真度与严谨性，使用温度 0.0，批处理模式
        self.correct_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.0,
            streaming=False,
        )

        # 2. 导读大纲模型：需要兼顾时间轴结构化整理与概括，使用温度 0.2，批处理模式
        self.guide_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.2,
            streaming=False,
        )

    def correct_and_format_transcript(self, raw_text: str) -> str:
        """步骤一：调用大模型进行上下文纠错与自然断句（零篡改） ✍️"""
        if not raw_text.strip():
            return ""

        messages = [
            SystemMessage(content=ASR_CORRECTION_SYSTEM_PROMPT),
            HumanMessage(content=f"请对以下原始语音识别文本进行上下文纠错与标点分段：\n\n{raw_text}"),
        ]

        try:
            response = self.correct_llm.invoke(messages)
            res_text = str(response.content).strip()

            # 清理可能生成的 markdown 代码块包裹标记
            if res_text.startswith("```markdown"):
                res_text = res_text[11:]
            if res_text.startswith("```"):
                res_text = res_text[3:]
            if res_text.endswith("```"):
                res_text = res_text[:-3]

            return res_text.strip()
        except Exception as e:
            print(f"⚠️ ASR 纠错异常: {e}，已回退至原始识别文本")
            return raw_text.strip()

    def generate_guide(self, text_content: str, audio_title: str = "播客精选") -> str:
        """步骤二：生成带有时间轴锚点的全局 AI 导读大纲 🧭"""
        if not text_content.strip():
            return ""

        # 注入 audio_title 与 transcript_text 占位符
        prompt_content = ASR_TIMELINE_GUIDE_PROMPT.format(
            audio_title=audio_title,
            transcript_text=text_content  # 依赖调用方传入包含时间戳的 LRC 文本
        )

        messages = [
            SystemMessage(content=ASR_PODCAST_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]

        try:
            response = self.guide_llm.invoke(messages)
            res_text = str(response.content).strip()

            # 清理可能附带的 markdown 代码块包裹标记 🧹
            if res_text.startswith("```markdown"):
                res_text = res_text[11:]
            if res_text.startswith("```"):
                res_text = res_text[3:]
            if res_text.endswith("```"):
                res_text = res_text[:-3]

            return res_text.strip()
        except Exception as e:
            print(f"⚠️ ASR 导读生成异常: {e}")
            return f"# 📖 《{audio_title}》录音记录\n\n> 导读生成暂不可用。"