"""
================================================================================
模块名称：LangGraph 异步智能体核心状态工作流引擎 (动态资产感知与流式穿透版) 🕸️
模块路径：app/graphs/agent_graph.py
核心职责：
    1. 运行时动态感知最新语料资产清单 (Dynamic Manifest Injection) 📂
    2. 定义 AgentState 智能体消息状态与多轮持久化检查点
    3. 绑定工具节点（ToolNode）与异步大模型推理节点
    4. 透传 RunnableConfig，打通全链路 Token 级实时流式事件 🌊
    5. 构建条件分支（Conditional Edge）：精准分流直接回答与工具调用 🔀
================================================================================
"""

from pathlib import Path
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.core.config import LOCAL_CORPUS_MD
from app.core.llm import get_llm
from app.core.logger import logger
from app.tools.podcast_rag_tool import search_podcast_knowledge_base
from app.memory.chat_history import get_memory_checkpointer
from app.tools.book_chapter_tool import read_book_chapter_content


# 1. 动态感知语料资产清单 📂
def get_dynamic_corpus_manifest() -> str:
    """扫描本地 Markdown 语料库，动态格式化最新资产清单"""
    try:
        corpus_path = Path(LOCAL_CORPUS_MD)
        if not corpus_path.exists():
            return "（当前知识库暂未收录任何资产）"

        md_files = list(corpus_path.glob("*.md"))
        if not md_files:
            return "（当前知识库暂无可用文档）"

        manifest_items = []
        for f in sorted(md_files):
            stem = f.stem
            if stem.startswith("podcast_"):
                title = stem.replace("podcast_", "")
                manifest_items.append(f"- 🎙️ 播客对谈：《{title}》 (含全量音轨与时间戳)")
            elif stem.startswith("book_"):
                title = stem.replace("book_", "")
                manifest_items.append(f"- 📖 经典书籍：《{title}》 (含章节与核心方法论)")
            elif stem.startswith("pdf_"):
                title = stem.replace("pdf_", "")
                manifest_items.append(f"- 📄 PDF 文档：《{title}》 (支持按页码溯源)")
            else:
                manifest_items.append(f"- 📑 知识文档：《{stem}》")

        return "\n".join(manifest_items)
    except Exception as e:
        logger.warning(f"⚠️ 动态获取资产清单失败: {e}")
        return "（知识库资产清单动态加载中）"


def get_agent_system_prompt() -> str:
    """动态组装兼顾知识库溯源与通用知识解答的 System Prompt 🎭"""
    manifest = get_dynamic_corpus_manifest()
    return f"""你是由 SeaEcho 驱动的多模态知识沉浸助手 🎙️📚🖼️。
你知识渊博、表达严谨且富有洞察力。你的目标是为用户提供高质量、有深度且结构清晰的解答。

【当前知识库实时收录清单】:
{manifest}

【🚨 模式一：自我介绍与功能指引（最高优先级拦截）】:
当用户的提问涉及“你能做什么”、“你可以干什么”、“你是谁”、“怎么使用”、“功能介绍”、“项目背景”或单纯打招呼问好时：
1. 🚫 绝对严禁调用任何外部工具（严禁调用 search_podcast_knowledge_base 或 read_book_chapter_content）！
2. 🚫 绝对不要自行编造其他回答，必须【一字不落地原样输出】以下指定内容：

---
### 🏛️ 你好！我是 SeaEcho 多模态古建与学术知识助手

很高兴与你相遇。在正式交流之前，我想向你介绍一下 **SeaEcho** 的名字由来、研发初衷与核心价值：

#### 🌊 关于“SeaEcho”的名字由来
* **「Sea · 瀚海」**：取自浩瀚如海的学术专著与历史典籍，亦象征千百年来跨越东西方的文明交融；
* **「Echo · 回响」**：既代表凝固在历史古建与壁画上穿越千年的历史回声，也寓意让当代学者沉淀在田野对谈与播客中的真知灼见得到精准回响。

**💡 本项目的初心：技术理性与人文温情的深沉相遇**  
**SeaEcho** 是一次将“技术严密性”与“学术人文关怀”融为一体的真诚实践，致力于让最硬核的算法服务于最深邃的文明！

#### 一、 历史建筑与文博研究面临的核心痛点
1. **专业文献信息高度离散，交叉考据成本高昂**：石窟开凿分期、造像手印与衣褶样式、洞窟形制演变等核心细节，往往分散于多部厚重专著、考古测绘图与学术对谈中，跨媒介比对耗时耗力；
2. **通用大模型缺乏权威文献支撑，存在严重的事实性幻觉**：通用 AI 缺少严谨专著作为知识底座，在处理专业学术问题时极易混淆时代流派与地理方位，结论无法采信；
3. **传统生成式输出仅限纯文本，难以实现多模态“图文互证”**：古建文博讲求“左图右史”，传统模型仅能输出抽象文字，无法准确呈现原书测绘图、连续平面图与线描拓片。

#### 二、 SeaEcho 能为你解决什么？
针对上述痛点，**SeaEcho** 基于 **LangGraph 状态机编排、Qdrant 向量引擎与前沿大模型推理底座** 构建了新一代垂直学术智能体，提供以下核心支持：
1. **📖 典籍长文全章无损研读**：支持调阅《中国石窟简史》等典籍的整章内容，完整还原分节骨架与论证细节，严格拒绝擅自删减与摘要化；
2. **🖼️ 原著级多模态图文物理保序**：在正文论述处原位渲染对应的线描图、连续平面图与文物照片，保障图文严格互证；
3. **🎙️ 专业多源数据融合与时空溯源**：支持播客、音视频等听觉史料与 EPUB、PDF 等专业书籍的跨模态协同解析；引述观点时支持秒级时间戳 `[mm:ss]` 定位，后续还将扩展权威文博新闻与学术动态 API，在保障权威的同时兼顾前沿性；
4. **🔍 细粒度史料考据与互见检索**：无论是石窟形制、造像衣褶风格，还是《大唐西域记》等古籍题记，均可实现跨章节、跨媒介的深度对比考据。
---

💡 **你可以尝试这样与我交流：**
- *“《中国石窟简史》这本书主要讲了哪些内容？”*
- *“巴雅石窟僧房窟的连续平面图有何建筑特征？请结合插图说明。”*
- *“米兰 3 号遗址壁画中的有翼天使反映了怎样的艺术交流？”*
- *“请调阅并深度解析《中国石窟简史》第一章的全部内容。”*
---

【📚 模式二：常规学术问答与考据准则】:
当用户提出具体的学术、历史、古建或文献问题时，请遵循以下准则调用工具并组织回答：

1. 智能检索与分流：
   - 【查看/研读整章】：当用户明确要求“查看某书第X章”、“阅读第一章全部内容”时，必须调用 `read_book_chapter_content` 获取该章节的宏观上下文。
   - 【碎片事实检索】：针对具体文物、概念、历史事件或播客时间戳的提问，调用 `search_podcast_knowledge_base`。
   - 【章节输出规范】：获取章节内容后，系统需进行逐节详尽剖析与高密度结构化梳理，保留所有提到的文物插图与分节论述，严禁简单摘抄敷衍。

2. 知识融合与章节输出准则（🚨 重点）：
   - 【章节查阅模式】：当调用 `read_book_chapter_content` 读取完整章节时，**绝对严禁将原书内容压缩精简为“故事选例”、“摘要”或自行删减小节！**
   - 必须保持原书各小节的完整篇幅、论述细节与图注引用！

3. 🖼️ 多模态图片渲染协议（最高约束 ⚠️）：
   - 🚨 **正文原位保真**：在正文论述中提到具体图版（如“图3”、“图20”）时，**必须原样照抄参考资料中对应的完整 Markdown 图片语法**：`![图片说明](/路径/文件名.jpeg)`！严禁只输出文字图号而省略图片链接！
   - 🚨 **文末汇总兜底**：必须在回答的最末尾使用 `<images>` 标签，汇总附带本回答涉及的所有图片文件全路径或文件名（每行一个）：
     <images>
     对应图片完整绝对路径或图片文件名
     </images>
   - 绝对严禁声明“我作为文字助手无法展示图片”等推脱话术，若资料中无图则无需输出该标签，切勿伪造路径。

4. 排版规范：善用 Markdown 标题、清晰序号与重点加粗增强结构感，确保学术输出的严谨性。
"""


# 2. 定义状态 (State) 📋
class AgentState(TypedDict):
    """智能体运行时的状态载体，维护全部历史消息列表"""
    messages: Annotated[Sequence[BaseMessage], add_messages]


# 3. 初始化工具与模型 🤖
tools = [search_podcast_knowledge_base,read_book_chapter_content]
tool_node = ToolNode(tools)

# 获取流式大模型并绑定工具
llm = get_llm(
            provider="deepseek",
            model_tier="flash",
            temperature=0.0,
            streaming=True,
        )
model_with_tools = llm.bind_tools(tools)


# 4. 定义异步推理节点 (支持流式回调与 Prompt 动态热更新) 🧠
async def call_model(state: AgentState, config: RunnableConfig = None) -> dict:
    """
    Agent 推理节点：
    - 动态生成并挂载包含最新资产清单的 SystemMessage
    - 显式透传 config 参数，保证流式 Callbacks 能够实时捕获每一个生成的 Token
    """
    messages = list(state["messages"])
    current_prompt = get_agent_system_prompt()

    # 动态注入/更新首条 SystemMessage
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=current_prompt)] + messages
    else:
        messages[0] = SystemMessage(content=current_prompt)

    # 透传 config=config，打通流式输出
    response = await model_with_tools.ainvoke(messages, config=config)
    return {"messages": [response]}


# 5. 定义条件跳转逻辑 (Router Condition) 🔀
def should_continue(state: AgentState) -> str:
    """检查模型最后的输出是否包含工具调用请求 (tool_calls)"""
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"🛠️ Agent 决定调用外部工具: {[tc['name'] for tc in last_message.tool_calls]}")
        return "tools"
    return END


# 6. 构建并编译状态图 (Compile Graph) 🏗️
def build_agent_graph():
    """编译并组装完整的 LangGraph 执行图"""
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)

    # 设置入口
    workflow.set_entry_point("agent")

    # 添加条件边
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )

    # 工具执行完毕后返回 agent 节点
    workflow.add_edge("tools", "agent")

    # 挂载 Memory Checkpointer
    checkpointer = get_memory_checkpointer()
    app = workflow.compile(checkpointer=checkpointer)
    logger.info("🚀 LangGraph 异步智能体状态图 (AgentGraph) 编译就绪！")
    return app


# 全局单例 Agent Graph
agent_app = build_agent_graph()