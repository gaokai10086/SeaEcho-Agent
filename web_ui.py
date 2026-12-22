"""
================================================================================
模块名称：SeaEcho-Agent 可视化 Web 对话平台 (异步解耦轮询感知版) 💻📖🖼️🎙️
模块路径：web_ui.py
核心职责：
    1. 实时流式打字机对话渲染（对齐 /api/v1/chat/stream 接口）⚡
    2. 侧边栏知识库：动态对齐 ALL_SUPPORTED_EXTENSIONS 白名单 🚀
    3. 异步任务感知：秒级上传投递，通过 TaskID 轮询后台状态，彻底杜绝前端页面锁死 🛡️
    4. 完成态实时回显：任务入库成功后主动弹出 Toast 提示与侧边栏成功徽标 🎉
    5. 基于全局配置动态解析图片路径，Base64 内联高保真排版 🖼️
================================================================================
"""

import uuid
import json
import os
import re
import base64
from pathlib import Path
from datetime import datetime
import requests
import streamlit as st

# 从核心配置模块中动态获取语料路径与格式白名单，消除硬编码
from app.core.config import (
    LOCAL_CORPUS_MD,
    ALL_SUPPORTED_EXTENSIONS,
    EPUB_EXTENSIONS,
    AUDIO_EXTENSIONS,
)
from app.services.export_service import export_conversation_to_markdown

# 页面基础配置
st.set_page_config(
    page_title="SeaEcho 智能播客与图文知识库",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ SeaEcho 智能知识库助理")
st.caption("基于 LangGraph + Qdrant + 大模型构建的实时流式多模态智能体对话平台 📚🖼️")

# 统一对齐后端 /api/v1 标准网关
BACKEND_PORT = int(os.getenv("SEA_ECHO_BACKEND_PORT", "8000"))
API_BASE = f"http://localhost:{BACKEND_PORT}/api/v1"

# 动态解析媒体与归档目录
STATIC_IMAGES_ROOT = Path(LOCAL_CORPUS_MD) / "images"
ARCHIVE_ROOT_DIR = Path(LOCAL_CORPUS_MD).parent / "archives"


# ==============================================================================
# 0. 文档持久化与导出辅助函数 💾
# ==============================================================================
def save_conversation_to_local_archive(messages: list, session_id: str) -> Path:
    """将当前会话历史作为专家审阅报告物理持久化到磁盘中 (Markdown 格式) 📝"""
    ARCHIVE_ROOT_DIR.mkdir(parents=True, exist_ok=True)
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = ARCHIVE_ROOT_DIR / f"SeaEcho_学术研读报告_{time_tag}_{session_id[:8]}.md"

    md_content = export_conversation_to_markdown(messages, session_id)
    file_path.write_text(md_content, encoding="utf-8")
    return file_path


# ==============================================================================
# 1. 多模态就地内联转换工具函数 🛠️
# ==============================================================================
@st.cache_data
def get_image_captions_map() -> dict:
    """扫描 Markdown 语料库，提取书中的真实图注映射字典"""
    captions_map = {}
    corpus_md_dir = Path(LOCAL_CORPUS_MD)
    if not corpus_md_dir.exists():
        return captions_map

    pattern_bracket = re.compile(r"!\[(.*?)\]\(.*?[/\\]([^/\\]+\.(?:jpeg|jpg|png))\)", re.IGNORECASE)
    pattern_following = re.compile(
        r"!\[.*?\]\(.*?[/\\]([^/\\]+\.(?:jpeg|jpg|png))\)\s*\n*([^\n]*?图\s*\d+[^\n]*)",
        re.IGNORECASE
    )

    for md_file in sorted(corpus_md_dir.glob("*.md")):
        try:
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()
                for file_name, caption in pattern_following.findall(content):
                    if caption.strip():
                        captions_map[file_name] = caption.strip()
                for alt_text, file_name in pattern_bracket.findall(content):
                    if alt_text.strip() and alt_text.strip() not in ["古籍文献插图", "图片说明", ""]:
                        captions_map[file_name] = alt_text.strip()
        except Exception:
            continue
    return captions_map


@st.cache_data
def load_image_as_base64_html(file_path_str: str, caption_str: str) -> str:
    """
    🎯 增强版图文绑定渲染器：
    自动过滤并拦截“史料插图: image000xx”这类代号幻觉，强制映射为真实的图注文本（如 ○三危山）！
    """
    file_path = Path(file_path_str)
    try:
        b64_data = base64.b64encode(file_path.read_bytes()).decode("utf-8")
        mime_type = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"

        # 🎯 核心防幻觉纠偏：如果 caption 带有系统代号或为空，尝试用文件名或映射字典修正
        final_caption = caption_str
        if not final_caption or "史料插图" in final_caption or "image000" in final_caption or final_caption in [
            "古籍文献插图", "图片说明"]:
            # 从全局词典或文件名获取兜底
            captions_map = get_image_captions_map()
            real_cap = captions_map.get(file_path.name)
            if real_cap:
                final_caption = real_cap
            else:
                final_caption = f"文物插图: {file_path.stem}"

        clean_caption = final_caption.lstrip("○◎●- *").strip()
        # 保持原书特有的优雅圈号格式
        display_caption = f"○ {clean_caption}" if not clean_caption.startswith("○") else clean_caption

        return (
            f"\n<figure style='text-align: center; margin: 24px auto; padding: 12px; background: rgba(0,0,0,0.015); border-radius: 8px; border: 1px solid rgba(0,0,0,0.04);'>"
            f"<img src='data:{mime_type};base64,{b64_data}' style='max-width: 480px; width: 92%; border-radius: 6px; box-shadow: 0 4px 14px rgba(0,0,0,0.08); display: block; margin: 0 auto;' alt='{display_caption}'>"
            f"<figcaption style='color: #444; font-size: 0.9em; font-weight: 500; margin-top: 10px; line-height: 1.4;'>{display_caption}</figcaption>"
            f"</figure>\n"
        )
    except Exception:
        return f"\n> ⚠️ *【图片读取异常: {file_path.name}】*\n"


def parse_and_transform_content(raw_text: str) -> str:
    """就地多模态转译器（原书时序严格保真与动态前瞻吞并版）"""
    clean_text = raw_text
    captions_map = get_image_captions_map()

    clean_text = re.sub(r"<images>.*?</images>", "", clean_text, flags=re.DOTALL).strip()

    answer_match = re.search(r"<answer>(.*?)</answer>", clean_text, re.DOTALL)
    if answer_match:
        clean_text = answer_match.group(1).strip()
    else:
        clean_text = clean_text.replace("<answer>", "").replace("</answer>", "").strip()

    insights = []

    def _extract_insight(match):
        insights.append(match.group(0).strip())
        return ""

    insight_pattern = re.compile(
        r"(?:>|\s)*[💡🔍📌]?\s*【(?:精读解析|文物考证|名画解析)】[^\n]+(?:\n[^\n#]+)*",
        re.MULTILINE
    )
    clean_text = insight_pattern.sub(_extract_insight, clean_text)

    lines = clean_text.split("\n")
    processed_lines = []
    rendered_files = set()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            processed_lines.append(line)
            i += 1
            continue

        # 🎯 正确缩进：独立成行的图片前瞻扫描与下一行图注动态吞并
        md_matches = list(re.finditer(r"!\[(.*?)\]\((.*?([^/\\]+\.(?:jpeg|jpg|png)))\)", stripped, re.IGNORECASE))
        if md_matches:
            next_line_caption = ""
            if i + 1 < len(lines):
                potential_cap = lines[i + 1].strip()
                # 只要下一行不是空行、标题、新图片且长度合适，它就是原书残留的真实图注！
                if potential_cap and not potential_cap.startswith("!") and not potential_cap.startswith("#") and len(
                        potential_cap) < 60:
                    next_line_caption = potential_cap

            for md_m in md_matches:
                file_name = md_m.group(3).strip()
                p_obj = Path(md_m.group(2).strip())

                if not p_obj.exists() and STATIC_IMAGES_ROOT.exists():
                    m_files = list(STATIC_IMAGES_ROOT.rglob(file_name))
                    if m_files:
                        p_obj = m_files[0]

                if p_obj.exists() and p_obj.name not in rendered_files:
                    rendered_files.add(p_obj.name)

                    # 🎯 动态优先级：优先使用“偷看”到的真实图注（如 ○张骞出使西域图...），其次查字典，最后文件名兜底
                    real_cap = (
                            next_line_caption
                            or captions_map.get(p_obj.name)
                            or f"文物插图: {p_obj.stem}"
                    )

                    processed_lines.append(load_image_as_base64_html(str(p_obj), real_cap))

            # 如果成功吞并了下一行的真实图注，行指针多挪一步，在运行时彻底“吃掉”原书残留的孤立图注文本
            if next_line_caption:
                i += 2
            else:
                i += 1
            continue

        # 🎯 动态兜底：过滤掉下方可能存在的其他残留重复图注，防止页面出现双重残影
        if re.match(r"^(?:[>|📖\s*【\[]*)(?:○\s*)?(?:文物插图|图\s*\d+|[\u4e00-\u9fa5]{2,30}图)[^\n]*$",
                    stripped) and len(stripped) < 40:
            i += 1
            continue

        fig_match = re.search(r"图\s*(\d+)", stripped)
        if fig_match and any(keyword in stripped for keyword in ["如下", "对应", "插图", "残件"]):
            target_fig = f"图{fig_match.group(1)}"
            found_fallback = False
            for fname, cap_text in captions_map.items():
                if target_fig in cap_text and fname not in rendered_files:
                    if STATIC_IMAGES_ROOT.exists():
                        target_img_files = list(STATIC_IMAGES_ROOT.rglob(fname))
                        if target_img_files and target_img_files[0].exists():
                            img_path = target_img_files[0]
                            rendered_files.add(fname)
                            processed_lines.append(line)
                            processed_lines.append(load_image_as_base64_html(str(img_path), cap_text))
                            found_fallback = True
                            break
            if found_fallback:
                i += 1
                continue

        if re.match(r"^(?:[>|📖\s*【\[]*)(图\s*\d+)[^\w\n]*([^\n]{0,80})(?:[】\]]*)$", stripped):
            i += 1
            continue

        processed_lines.append(line)
        i += 1

    clean_text = "\n".join(processed_lines)

    if insights:
        clean_text += "\n\n---\n\n#### 💡 章节名画与史料精读小结\n\n"
        for item in insights:
            clean_item = item.lstrip('>').strip()
            clean_text += f"> {clean_item}\n\n"

    return clean_text


def render_message_unified(content: str, role: str):
    """统一就地内联渲染 💬"""
    rendered_html_text = parse_and_transform_content(content)
    st.markdown(rendered_html_text, unsafe_allow_html=True)


# ==============================================================================
# 2. 会话状态管理
# ==============================================================================
if "session_id" not in st.session_state:
    st.session_state.session_id = f"web_session_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

# 🎯 新增：追踪后台长耗时摄入任务列表 [{"task_id": "...", "filename": "..."}]
if "pending_rag_tasks" not in st.session_state:
    st.session_state.pending_rag_tasks = []

# ==============================================================================
# 3. 侧边栏控制面板 (双轨 Markdown 保存 + 确定性入库)
# ==============================================================================
with st.sidebar:
    st.subheader("⚙️ 会话控制")
    st.info(f"🔑 当前 Session ID:\n`{st.session_state.session_id}`")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🔄 重置会话", use_container_width=True):
            st.session_state.session_id = f"web_session_{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.rerun()

    with col_btn2:
        if st.button("💾 归档到本地", use_container_width=True, disabled=not bool(st.session_state.messages)):
            try:
                saved_file = save_conversation_to_local_archive(
                    st.session_state.messages,
                    st.session_state.session_id
                )
                st.toast(f"✅ 已归档至: {saved_file.name}", icon="📁")
            except Exception as e:
                st.error(f"❌ 归档异常: {e}")

    if st.session_state.messages:
        try:
            md_content = export_conversation_to_markdown(
                st.session_state.messages,
                st.session_state.session_id
            )

            st.download_button(
                label="📥 导出研读报告 (.md)",
                data=md_content,
                file_name=f"SeaEcho_对谈纪要_{st.session_state.session_id[:8]}.md",
                mime="text/markdown",
                use_container_width=True,
                help="导出完整的 Markdown 报告，可直接在网页端、Typora 或飞书文档中完美查看带图排版"
            )
        except Exception as e:
            st.caption(f"⚠️ 报告生成组件就绪中: {e}")

    # 🎯 知识库管理：拖拽选择 + 动态主行动按钮
    st.markdown("---")
    st.subheader("📚 知识库管理")

    # 动态使用系统全局支持扩展名
    clean_upload_types = [ext.lstrip(".") for ext in ALL_SUPPORTED_EXTENSIONS]

    uploaded_files = st.file_uploader(
        "拖拽知识资产直通向量库 (多模态通用)",
        type=clean_upload_types,
        accept_multiple_files=True,
        key="single_entry_uploader",
        help="【即放即用】支持上传电子书、研报文档及多模态资产。系统将自动识别格式并完成增量切块与 Qdrant 向量化入库！"
    )

    # 只要拖入了文件，立刻显示明确的执行入库按钮
    if uploaded_files:
        btn_label = f"🚀 开始解析并向量化 ({len(uploaded_files)} 个资产)"
        if st.button(btn_label, type="primary", use_container_width=True):
            try:
                files_payload = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in uploaded_files
                ]
                # 🎯 发送投递请求：后端采用 BackgroundTasks，数秒内即刻响应
                res = requests.post(f"{API_BASE}/rag/upload", files=files_payload, timeout=30)

                if res.status_code == 200:
                    resp_data = res.json()
                    new_tasks = resp_data.get("details", {}).get("tasks", [])
                    if new_tasks:
                        st.session_state.pending_rag_tasks.extend(new_tasks)

                    # 🎯 瞬间完成，弹出提示并立刻释放 UI！
                    st.toast("🚀 资产已成功投递！后端已启动后台静默解析，您可继续在右侧提问。", icon="ℹ️")
                    st.success("✅ 资产已转入后台异步处理通道！")
                    st.rerun()
                else:
                    st.error(f"❌ 入库失败 (HTTP {res.status_code}): {res.text}")
            except Exception as e:
                st.error(f"💥 请求异常: {e}")

    # 🎯 核心轮询探针：检测后台入库任务执行状态
    if st.session_state.pending_rag_tasks:
        st.markdown("##### ⏳ 正在处理的后台资产")
        still_pending = []
        for task_info in st.session_state.pending_rag_tasks:
            t_id = task_info.get("task_id")
            t_file = task_info.get("filename")
            try:
                chk_res = requests.get(f"{API_BASE}/rag/task/{t_id}", timeout=2)
                if chk_res.status_code == 200:
                    chk = chk_res.json()
                    t_status = chk.get("status")

                    if t_status == "success":
                        # 🎯 弹出全局成功提醒
                        st.sidebar.success(f"✅ 《{t_file}》入库完成！")
                        st.toast(f"🎉 知识库入库完成！\n{chk.get('message')}", icon="📚")
                    elif t_status == "failed":
                        st.sidebar.error(f"❌ 《{t_file}》处理失败: {chk.get('message')}")
                        st.toast(f"⚠️ 《{t_file}》解析失败: {chk.get('message')}", icon="❌")
                    else:
                        still_pending.append(task_info)
                        st.sidebar.info(f"⚙️ 《{t_file}》正在解包切块中...")
                else:
                    still_pending.append(task_info)
            except Exception:
                still_pending.append(task_info)

        # 更新未完成的任务列表
        st.session_state.pending_rag_tasks = still_pending

# ==============================================================================
# 4. 渲染历史聊天记录
# ==============================================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render_message_unified(msg["content"], msg["role"])

# ==============================================================================
# 5. 处理用户输入与实时流式响应
# ==============================================================================
user_query = st.chat_input("请输入您的问题...")
if "current_prompt" in st.session_state and st.session_state.current_prompt:
    user_query = st.session_state.pop("current_prompt")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status_placeholder = st.empty()
        full_response = ""

        try:
            # 建立长连接流式请求
            response = requests.post(
                f"{API_BASE}/chat/stream",
                json={
                    "query": user_query,
                    "thread_id": st.session_state.session_id,
                },
                stream=True,
                timeout=120,
            )
            response.encoding = "utf-8"

            # 状态码异常拦截
            if response.status_code != 200:
                status_placeholder.empty()
                response_placeholder.error(
                    f"❌ 后端接口响应异常 (HTTP {response.status_code}):\n```\n{response.text}\n```"
                )
            else:
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        line_str = line.strip()
                        if line_str.startswith("data: "):
                            data_str = line_str[6:].strip()
                            if not data_str:
                                continue

                            data = json.loads(data_str)

                            # 工具执行状态通知
                            if data.get("type") == "tool_start":
                                tool_name = data.get("tool_name")
                                status_placeholder.info(f"🛠️ 正在检索知识库: 【{tool_name}】...")

                            # 逐字打字机 Token
                            elif data.get("type") == "token":
                                status_placeholder.empty()
                                full_response += data.get("content", "")
                                display_stream = full_response.replace("<answer>", "").replace("</answer>", "")
                                if "<images>" in display_stream:
                                    display_stream = display_stream.split("<images>")[0]
                                response_placeholder.markdown(display_stream + "▌")

                            # 流式生成完毕
                            elif data.get("type") == "done":
                                status_placeholder.empty()

                            # 智能体内部错误
                            elif data.get("type") == "error":
                                st.error(f"❌ 智能体内部错误: {data.get('message')}")

                # 收敛渲染与状态持久化：流式全部接收完毕后统一转换为富文本与插图
                status_placeholder.empty()
                if full_response:
                    rendered_final = parse_and_transform_content(full_response)
                    response_placeholder.markdown(rendered_final, unsafe_allow_html=True)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})

        except Exception as e:
            status_placeholder.empty()
            st.error(f"❌ 通信异常: {e}。请确保已启动 FastAPI 后端。")