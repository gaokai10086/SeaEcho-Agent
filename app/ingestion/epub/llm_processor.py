"""
================================================================================
模块名称：EPUB 典籍结构化摄入处理器 (会话上下文状态化精准版) 🧠🎯
模块路径：app/ingestion/epub/llm_processor.py
================================================================================
"""

import re
import threading
from typing import List, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.llm import get_llm
from app.core.logger import logger
from app.ingestion.epub.prompts import (
    EPUB_LAYOUT_SYSTEM_PROMPT,
    BOOK_GUIDE_PROMPT,
    CHAPTER_MARKDOWN_PROMPT,
)


class HeadTailSmartFormatter:
    """
    🎯 内部状态感知调度器：
    由外部在启动时注入一次总数 (total_chunks)，内部利用线程锁自增分子，杜绝盲猜！
    """

    def __init__(self, real_llm, threshold_k: int = 3):
        self.real_llm = real_llm
        self.threshold_k = threshold_k
        self._lock = threading.Lock()
        self.call_count = 0
        self.total_chunks = 0

    def init_book_session(self, total_chunks: int):
        """外部切分完毕后仅需调用 1 次：重置分子，固定分母"""
        with self._lock:
            self.call_count = 0
            self.total_chunks = total_chunks
            logger.info(
                f"📊 [Head-Tail 哨兵] 锁定书籍切片总数: 共 {total_chunks} 块 "
                f"(前 {self.threshold_k} 块与后 {self.threshold_k} 块将走大模型过滤)"
            )

    @staticmethod
    def _strip_prompt_leak(raw_input_text: str) -> str:
        """剥离上游模板混入的【待排版文本】：外壳，杜绝提示词泄露"""
        text = raw_input_text
        if "【待排版文本】：" in text:
            text = text.split("【待排版文本】：")[-1]
        elif "【待排版文本】:" in text:
            text = text.split("【待排版文本】:")[-1]
        return text.strip()

    def invoke(self, messages, *args, **kwargs):
        """兼容上游调用的执行入口"""
        # 1. 提取传入的正文内容
        raw_text = ""
        for m in messages:
            if isinstance(m, HumanMessage):
                raw_text = str(m.content)
            elif isinstance(m, dict) and m.get("role") == "user":
                raw_text = str(m.get("content", ""))

        pure_content = self._strip_prompt_leak(raw_text)

        # 2. 线程安全自增分子
        with self._lock:
            self.call_count += 1
            current_num = self.call_count
            total = self.total_chunks

        # 3. 精确判定头尾区间
        is_head = current_num <= self.threshold_k
        is_tail = (current_num > (total - self.threshold_k)) if total > (self.threshold_k * 2) else False

        # 4. 命中头尾高危区：调用大模型
        if is_head or is_tail:
            tag = f"头部卷首 [{current_num}/{total}]" if is_head else f"尾部版权 [{current_num}/{total}]"
            logger.info(f"🤖 [Head-Tail 哨兵] 文本块命中 {tag}，调用大模型精准清洗...")
            try:
                formatted_prompt = CHAPTER_MARKDOWN_PROMPT.format(chapter_content=pure_content)
                safe_messages = [
                    SystemMessage(content=EPUB_LAYOUT_SYSTEM_PROMPT),
                    HumanMessage(content=formatted_prompt),
                ]
                response = self.real_llm.invoke(safe_messages)
                res_content = str(response.content).strip()

                if res_content.startswith("```markdown"):
                    res_content = res_content[11:]
                elif res_content.startswith("```"):
                    res_content = res_content[3:]
                if res_content.endswith("```"):
                    res_content = res_content[:-3]

                class _LLMResponse:
                    content = res_content.strip()
                return _LLMResponse()

            except Exception as e:
                logger.warning(f"⚠️ 边缘大模型调用异常，降级为本地规则: {e}")

        # 5. 中间常规章节：纯本地正则秒级处理 (0 费用)
        text = pure_content.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&[a-zA-Z]+;", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = [line.rstrip() for line in text.split("\n")]
        cleaned = "\n".join(lines).strip()

        class _MockResponse:
            content = cleaned
        return _MockResponse()


class EPUBLLMProcessor:
    """负责 EPUB 典籍结构化摄入中的 AI 导读与 Head-Tail 智能清洗 🧠"""

    def __init__(self):
        # 1. 导读大纲模型：全书仅跑 1 次
        self.guide_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.3,
            streaming=False,
        )

        # 2. 真实排版模型：仅供首尾边缘块使用
        real_layout_llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.2,
            streaming=False,
        )

        # 3. 边缘调度器
        self.layout_llm = HeadTailSmartFormatter(real_llm=real_layout_llm, threshold_k=3)

    def init_session(self, total_chunks: int):
        """提供给外部上游调用的通知入口"""
        self.layout_llm.init_book_session(total_chunks)

    def generate_book_guide(self, sample_text: str, book_title: str = "") -> str:
        """生成书籍全局 AI 导读大纲 🧭"""
        prompt_content = BOOK_GUIDE_PROMPT.format(
            book_title=book_title,
            sample_text=sample_text[:4000],
        )
        messages = [
            SystemMessage(content=EPUB_LAYOUT_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]
        response = self.guide_llm.invoke(messages)
        content = str(response.content).strip()

        # 过滤开头可能生成的元说明引用块
        content = re.sub(r"^>\s*本次导读基于[^\n]*\n(?:>\s*[^\n]*\n*)*", "", content, flags=re.MULTILINE)
        content = re.sub(r"^>[^\n]*(?:Parent Chunk|挂载对应正文|参考文本展开)[^\n]*\n*", "", content, flags=re.MULTILINE)
        return content.strip()

    def format_to_markdown(self, raw_chapter_text: str) -> str:
        """纯本地直接入口"""
        if not raw_chapter_text:
            return ""
        text = HeadTailSmartFormatter._strip_prompt_leak(raw_chapter_text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"&nbsp;", " ", text)
        text = re.sub(r"&[a-zA-Z]+;", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = [line.rstrip() for line in text.split("\n")]
        return "\n".join(lines).strip()