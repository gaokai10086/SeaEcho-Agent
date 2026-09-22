"""
================================================================================
模块名称：LangGraph 智能体多轮对话终端测试脚本 (稳健流式打印版) 🧪
模块路径：app/tests/test_agent_graph.py
================================================================================
"""

import sys
import asyncio
from pathlib import Path

# 确保能正确定位到项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from app.graphs.agent_graph import agent_app
from app.core.logger import logger


async def run_chat_stream(query: str, thread_id: str):
    """
    单轮流式提问执行函数：使用 stream_mode="messages" 确保 100% 捕获输出 🌊
    """
    config = {"configurable": {"thread_id": thread_id}}
    input_message = HumanMessage(content=query)

    print(f"\n👤 [用户]: {query}")
    print("🤖 [AI 回答]: ", end="", flush=True)

    try:
        # 使用 LangGraph 官方推荐的 stream_mode="messages"
        async for msg, metadata in agent_app.astream(
            {"messages": [input_message]},
            config=config,
            stream_mode="messages",
        ):
            # 捕获工具调用通知
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"\n\n🛠️  [触发工具调用] -> 【{tc['name']}】")
                    print(f"   └─ 输入参数: {tc['args']}\n🤖 [AI 结合检索资料作答]: ", end="", flush=True)

            # 捕获 Agent 节点的文本输出并实时流式打印
            elif metadata.get("langgraph_node") == "agent":
                if msg.content and isinstance(msg.content, str):
                    print(msg.content, end="", flush=True)

    except Exception as e:
        print(f"\n❌ [执行异常]: {e}")

    print("\n" + "-" * 70)


async def automated_test_suite():
    """自动化回归验证套件"""
    print("=" * 70)
    print("🚀 开始执行 LangGraph Agent 自动化场景验证套件")
    print("=" * 70)

    session_id = "test_session_001"

    # 用例 1：闲聊与自我介绍（验证无工具调用的直接回答）
    await run_chat_stream("你好！请一句话介绍一下你的主要能力。", thread_id=session_id)

    # 用例 2：知识库问答（验证自动触发工具与检索回答）
    await run_chat_stream("在《万历十五年》中，张居正是因为什么事情得到了万历皇帝的极度信任？", thread_id=session_id)

    # 用例 3：多轮代词追问（验证多轮历史记忆与指代消解）
    await run_chat_stream("那他后来回乡葬父之后，皇帝对他的态度有什么进一步的变化吗？", thread_id=session_id)


async def interactive_cli():
    """终端交互式对话模式"""
    session_id = "interactive_cli_session"
    print("\n" + "=" * 70)
    print("💬 进入终端交互式对话模式 (输入 'exit' 或 'quit' 退出，输入 'new' 重置会话)")
    print(f"🔑 当前会话 ID: {session_id}")
    print("=" * 70 + "\n")

    while True:
        try:
            user_input = input("请输入您的问题 > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("👋 退出对话测试。")
                break
            if user_input.lower() == "new":
                import uuid
                session_id = f"session_{uuid.uuid4().hex[:6]}"
                print(f"🔄 已切换至全新会话 ID: {session_id}\n")
                continue

            await run_chat_stream(user_input, thread_id=session_id)

        except (KeyboardInterrupt, EOFError):
            print("\n👋 强制终止退出。")
            break


async def main():
    await automated_test_suite()
    await interactive_cli()


if __name__ == "__main__":
    asyncio.run(main())