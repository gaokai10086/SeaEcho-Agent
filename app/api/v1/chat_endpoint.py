"""
================================================================================
模块名称：FastAPI 智能体无缓冲 SSE 流式接口 (Universal Streaming Edition) 🌐
模块路径：app/api/v1/chat_endpoint.py
核心职责：
    1. 接收前端 HTTP 请求（通用 query 与会话 thread_id）
    2. 对接 LangGraph agent_app 异步运行图
    3. 基于 stream_mode='messages' 捕获逐字 Token 与 Tool 工具事件 🌊
    4. 健壮兼容单字符串与多模态 List 格式的内容切片提取 🛡️
    5. 注入 X-Accel-Buffering 响应头，彻底禁用中间代理与浏览器缓冲 ⚡
================================================================================
"""

import json
from typing import AsyncGenerator
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from app.graphs.agent_graph import agent_app
from app.core.logger import logger

# 🎯 保持规范的业务前缀 /chat，版本号由外层 main.py 的 /api/v1 统一管理
router = APIRouter(prefix="/chat", tags=["Agent Chat"])


class ChatRequest(BaseModel):
    """通用智能体对话请求模型定义 📋"""
    query: str = Field(
        ...,
        description="用户提问内容或交互指令",
        json_schema_extra={"examples": ["请问你可以做什么？", "巴雅石窟僧房窟的建筑形制是怎样的？"]}
    )
    thread_id: str = Field(
        default="web_default_session",
        description="会话唯一标识，用于多轮记忆隔离与状态追踪"
    )


@router.post("/stream", summary="Chat Stream Endpoint")
async def chat_stream_endpoint(req: ChatRequest):
    """
    智能体流式对话接口 (Server-Sent Events 协议) 🌊
    支持实时逐字打字机与工具调用状态下发
    """
    config = {"configurable": {"thread_id": req.thread_id}}
    input_message = HumanMessage(content=req.query)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            logger.info(f"🌐 [API Stream Start] 收到会话 [{req.thread_id}] 请求: {req.query}")

            # 🎯 极速握手：第一时间推送 SSE 保持包，穿透反向代理缓冲
            yield ": ping\n\n"

            # 使用 LangGraph stream_mode="messages" 消息级流式模式
            async for msg, metadata in agent_app.astream(
                {"messages": [input_message]},
                config=config,
                stream_mode="messages",
            ):
                node_name = metadata.get("langgraph_node", "")

                # 1. 捕获工具调用通知（通知前端显示“正在检索...”状态）
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        payload = {
                            "type": "tool_start",
                            "tool_name": tc.get("name", "knowledge_tool"),
                            "args": tc.get("args", {}),
                        }
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                # 2. 捕获回答文本增量 (屏蔽底层 tools 节点执行结果，只放行大模型生成的内容)
                elif node_name not in ["tools", "tool_node", "agent_tools"]:
                    content_str = ""
                    # A. 兼容普通纯文本 Chunk
                    if isinstance(msg.content, str):
                        content_str = msg.content
                    # B. 兼容大模型多模态列表格式 [ {type: 'text', text: '...'} ]
                    elif isinstance(msg.content, list):
                        for part in msg.content:
                            if isinstance(part, dict) and part.get("type") == "text":
                                content_str += part.get("text", "")
                            elif isinstance(part, str):
                                content_str += part

                    # 只要提取出了非空字符，即刻推送打字机 Token
                    if content_str:
                        payload = {"type": "token", "content": content_str}
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 3. 发送生成完毕信号
            yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"
            logger.info(f"🌐 [API Stream Done] 会话 [{req.thread_id}] 流式响应结束。")

        except Exception as e:
            logger.error(f"❌ 智能体接口流式执行异常: {e}", exc_info=True)
            error_payload = {"type": "error", "message": f"服务端推理异常: {str(e)}"}
            yield f"data: {json.dumps(error_payload, ensure_ascii=False)}\n\n"

    # 禁用任何中间代理缓冲的标准响应头配置
    headers = {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    return StreamingResponse(event_generator(), media_type="text/event-stream", headers=headers)