"""
================================================================================
模块名称：播客知识库 Agent 检索工具 (Podcast RAG Tool) 🧰
模块路径：app/tools/podcast_rag_tool.py
核心职责：
    1. 基于 @tool 装饰器封装 PodcastRAGService 为标准 LangChain Tool
    2. 明确描述与参数 Schema，指导 Agent 精准进行 Function Calling / 工具调用
    3. 捕获检索异常并返回自愈提示，防止 Agent 推理中断
================================================================================
"""

from langchain_core.tools import tool
from app.rag.service import PodcastRAGService
from app.core.logger import logger
from app.core.config import RAG_TOP_K

# 初始化底层单例问答服务（检索 Top-3 个切片）
_rag_service = PodcastRAGService(top_k=RAG_TOP_K)


@tool
def search_podcast_knowledge_base(query: str) -> str:
    """
    SeaEcho 专属多模态知识库检索工具。
    用于在向量知识库中高精度检索【播客音频转写内容（含精确时间戳）】、【精品电子书】与【PDF 文档（含页码）】。

    适用场景：
    1. 播客对谈内容检索：查询关于茶文化演进（从药与粥到国饮）、历史对谈、嘉宾金句与核心观点。
    2. 播客时间轴溯源：检索观点发生时的精确时间标记（如 [09:40]、[19:50]）。
    3. 经典书籍精读：查询《深度工作》、《睡眠革命》等书籍中的方法论、核心概念与段落标记。
    4. PDF 文档检索与页码溯源：检索 PDF 文档的正文内容，返回片段所在的真实页码（如“第 12 页”）。

    参数:
        query: 搜索关键词或语义提问（请提取最具辨识度的实体词或核心问题）。
    """
    logger.info(f"🛠️ [Tool Executing] 执行知识库向量检索: '{query}'")
    try:
        search_results = _rag_service.vector_manager.similarity_search_with_score(
            query=query,
            k=_rag_service.top_k,
        )
        valid_docs = [
            doc for doc, score in search_results
            if score >= getattr(_rag_service, "score_threshold", 0.0)
        ]
        if not valid_docs:
            return "（在知识库中未检索到相关内容）"

        return _rag_service._format_docs(valid_docs)
    except Exception as e:
        logger.error(f"❌ 检索工具执行异常: {e}", exc_info=True)
        # 返回友好的错误描述，使大模型能够捕获错误并自我修正，而不是让协议中断
        return f"检索知识库时发生错误: {str(e)}"