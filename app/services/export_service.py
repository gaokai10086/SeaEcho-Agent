"""
================================================================================
模块名称：学术研读报告 Markdown 导出服务 (高保真文本与图片标记版) 📝🏛️
模块路径：app/services/export_service.py
================================================================================
"""

from datetime import datetime
from typing import List, Dict


def export_conversation_to_markdown(messages: List[Dict[str, str]], session_id: str) -> str:
    """将当前的对话历史转换为结构清晰、带图文对齐标记的 Markdown 报告 📝"""
    now_str = datetime.now().strftime("%Y年%m月%d日 %H:%M")

    md_lines = [
        f"# 🏛️ SeaEcho 学术考证与古建对谈纪要",
        f"",
        f"> **生成时间**：{now_str}  ",
        f"> **会话标识 (Session ID)**：`{session_id}`  ",
        f"> **系统说明**：本报告由 SeaEcho 垂直学术智能体自动生成。文献图版已依循时序内联标记。",
        f"",
        f"---",
        f""
    ]

    turn = 1
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()

        if role == "user":
            md_lines.append(f"### 🙋 研讨议题 {turn}")
            md_lines.append(f"{content}")
            md_lines.append(f"")
        elif role == "assistant":
            md_lines.append(f"### 🤖 SeaEcho 考据解析")
            md_lines.append(f"{content}")
            md_lines.append(f"")
            md_lines.append(f"---")
            md_lines.append(f"")
            turn += 1

    return "\n".join(md_lines)