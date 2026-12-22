"""
================================================================================
模块名称：LangChain LCEL 链式 RAG 问答核心服务 (原生异步流式多模态版) ⛓️🖼️
模块路径：app/rag/service.py
核心职责：
    1. 向量检索：从 Qdrant 加载对应集合的 Retriever 🔍
    2. 多模态格式化：动态解析切片中的时间轴（播客）、段落（电子书）与图片路径 🧩
    3. LCEL 异步链路：通过表达式组合并行检索与 Prompt 组装 🔗
    4. 异步流式输出：对接 LLM astream 实现 XML 协议结构化与打字机流式输出 💬
================================================================================
"""

from typing import List, AsyncGenerator, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from app.core.config import QDRANT_PODCAST_COLLECTION, RAG_TOP_K
from app.core.constants import AssetType
from app.core.llm import get_llm
from app.core.logger import logger
from app.rag.vector_store import VectorStoreManager


class PodcastRAGService:
    """基于 LangChain LCEL 链式表达式的播客与知识库多模态问答引擎 🏛️"""

    def __init__(
            self,
            collection_name: str = QDRANT_PODCAST_COLLECTION,
            top_k: int = RAG_TOP_K,
            score_threshold: float = 0.35,  # 阈值参数预留
    ) -> None:
        self.top_k = top_k
        self.score_threshold = score_threshold

        # 1. 实例化向量管理器
        self.vector_manager = VectorStoreManager(collection_name=collection_name)

        # 2. 检索组件
        self.retriever = self.vector_manager.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        # 3. 大模型组件 (统一从 core 获取，开启流式并使用适中温度兼顾事实与通识融合)
        self.llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.4,
            streaming=True,  # 🎯 必须显式开启流式支持
        )

        # 4. 提示词组件 (注入严格的防幻觉与多模态引用约束)
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "你是由 SeaEcho 驱动的多模态知识沉浸助手 🎙️📚🖼️。\n"
                "你知识渊博、表达流畅且具备严谨的溯源能力。你需要根据用户的问题与提供的【参考资料】进行智能回答。\n\n"

                "【双轨回答策略（严格遵循）】:\n"
                "1. 🌲 知识库已收录/检索命中时（溯源模式）：\n"
                "   - 核心事实以【参考资料】为基石，结合你的宏观通识进行有深度的融合与扩充。\n"
                "   - 涉及播客具体观点时，务必在对应陈述后自然附带 `[mm:ss]`（如 [08:25]）的时间戳；涉及书籍时标明篇目段落。\n"
                "   - 涉及 PDF 文档时，务必在对应陈述后标注参考片段中给出的页码（如 `[第12页]`、`[第12-13页]`），严禁使用参考片段页码信息之外的页码。\n\n"

                "2. 💡 知识库未收录/检索未命中时（通识兜底模式）：\n"
                "   - 当【参考资料】为空、显示未检索到或与问题无直接关联时，绝对严禁生硬拒绝用户，严禁反复复读'未检索到内容'！\n"
                "   - 直接调动你的专业知识储备提供详实解答，严禁在通识解答中伪造虚假时间戳。\n\n"

                "【⚠️ 核心协议：XML 输出与多模态图片规则（绝对遵守）】:\n"
                "1. 你的整个输出【必须且只能】包含 `<answer>` 和 `<images>` 两个标签！绝对不要在标签外输出任何寒暄或前言后记。\n"
                "2. 严格禁止项：\n"
                "   - 严禁在正文中出现“我无法展示图片”、“我的世界只有文字”、“建议查阅文件”等机械辩解！系统前端会全自动解析渲染图片！\n"
                "   - 严禁将图片物理路径（如 .jpeg、.jpg、.png 结尾的路径）直接打印在 `<answer>` 的文字正文中！\n"
                "3. 资源匹配：\n"
                "   - 仔细检查【参考资料】每个片段末尾的【本段关联插图路径】。\n"
                "   - 若参考资料中存在与问题相关的插图路径，必须将这些路径原样复制到 `<images>` 标签内，每行一个。\n"
                "   - 若参考资料中没有关联插图，保持 `<images>` 标签内部为空即可。\n"
                "   - 绝对严禁编造参考资料中未出现过的图片路径！\n\n"

                "【输出格式标准范例（请完全模仿此结构）】:\n"
                "<answer>\n"
                "### 一、文物考据\n"
                "根据《中国石窟简史》记载，《出游四门》雕刻残件出土于阿玛拉瓦拉大塔...\n\n"
                "### 二、艺术风格\n"
                "其采用典型的深浮雕语言，人物造型呈现出婀娜动感的 S 形曲线...\n"
                "</answer>\n"
                "<images>\n"
                "/Users/gaokai/Desktop/CodeProjects/large_models/SeaEcho-data/corpus/md/images/《中国石窟简史》/00080.jpeg\n"
                "</images>\n\n"

                "【参考资料】:\n{context}",
            ),
            ("human", "{question}"),
        ])

        # 5. LCEL 核心异步执行链
        self.chain = (
                RunnableParallel(
                    context=self.retriever | self._format_docs,
                    question=RunnablePassthrough(),
                )
                | self.prompt
                | self.llm
                | StrOutputParser()
        )
        logger.info("🚀 LCEL 多模态流式 RAG 服务 (PodcastRAGService) 构建完毕！")

    @staticmethod
    def _format_pdf_location(metadata: Dict[str, Any]) -> str:
        """
        PDF 切片页码定位信息 📄
        页码取自解析阶段写入向量库的真实元数据 (page_start / page_end)，而非模型推测
        """
        parts: List[str] = []
        page_start = metadata.get("page_start")
        page_end = metadata.get("page_end")
        if page_start is not None and page_end is not None:
            page_label = f"第 {page_start} 页" if page_start == page_end else f"第 {page_start}-{page_end} 页"
            parts.append(f"📄 页码: {page_label}")
        else:
            parts.append("📄 页码: 未知")

        page_count = metadata.get("page_count")
        if page_count:
            parts.append(f"全文档共 {page_count} 页")
        if metadata.get("is_parent"):
            parts.append("文档级开篇片段")
        if metadata.get("parse_complete") is False:
            parts.append("注意: 该文档解析不完整，部分页面未能提取文本")
        return " | ".join(parts)

    @staticmethod
    def _format_docs(docs: List[Document]) -> str:
        """格式化召回的切片文档（多模态兼容版：同时支持播客、电子书段落、PDF 页码与图片提取） 🧩🖼️"""
        if not docs:
            return "（未检索到高度相关的参考切片）"

        formatted_blocks = []
        for idx, doc in enumerate(docs, 1):
            # 1. 提取标准元数据
            asset_title = doc.metadata.get("asset_title", "未知来源")
            asset_type = doc.metadata.get("asset_type", "unknown")

            # 2. 根据资产类型，动态拼装定位坐标
            if asset_type == "podcast":
                time_str = doc.metadata.get("time_str", "未知时间")
                location_info = f"🕒 时间轴: [{time_str}]"
            elif asset_type == "book":
                paragraph_idx = doc.metadata.get("paragraph_idx", "0")
                location_info = f"📖 段落标记: #{paragraph_idx}"
            elif asset_type == AssetType.PAPER.value:
                location_info = PodcastRAGService._format_pdf_location(doc.metadata)
            else:
                location_info = "📍 默认片段"

            # 3. 动态提取正文：若是父切片，优先提取 100% 全量无损导读全文
            is_parent = doc.metadata.get("is_parent", False) or doc.metadata.get("layer") == "parent_guide"
            full_guide = doc.metadata.get("full_guide_content")

            if is_parent and full_guide:
                content_text = full_guide.strip()
                location_info = "🌲 宏观导读大纲 (全量背景)"
            else:
                content_text = doc.page_content.strip()

            # 4. 🎯 核心新增：提取元数据中的物理图片路径
            image_paths = doc.metadata.get("image_paths", [])
            img_info = ""
            if image_paths:
                img_list_str = "\n".join([f"  - {p}" for p in image_paths])
                img_info = f"\n\n【本段关联插图路径】:\n{img_list_str}"

            # 5. 组装给大模型看的结构化上下文
            block = (
                f"【参考片段 {idx} | 来源: 《{asset_title}》 ({asset_type}) | {location_info}】\n"
                f"{content_text}{img_info}"
            )
            formatted_blocks.append(block)

        return "\n\n".join(formatted_blocks)

    async def query_stream(self, query: str) -> AsyncGenerator[str, None]:
        """异步流式问答接口（支持打字机效果输出，前端需配套解析 XML） 💬"""
        logger.info(f"❓ 收到用户提问 (LCEL 异步流式链路): {query}")
        try:
            async for chunk in self.chain.astream(query):
                yield chunk
        except Exception as e:
            logger.error(f"❌ LCEL 异步链执行异常: {e}", exc_info=True)
            yield f"\n[系统异常: 大模型链式推理失败 - {e}]"