"""
================================================================================
模块名称：智能体多轮会话记忆管理中心 (Chat Memory Manager) 🧠
模块路径：app/memory/chat_history.py
核心职责：
    1. 基于 LangGraph InMemorySaver 实现多会话状态持久化与快照
    2. 提供基于 thread_id 的多轮上下文隔离
================================================================================
"""

from langgraph.checkpoint.memory import MemorySaver


def get_memory_checkpointer() -> MemorySaver:
    """
    获取 LangGraph 专用的内存状态检查点持久化器 💾
    支持按 thread_id 隔离不同用户的对话上下文
    """
    return MemorySaver()