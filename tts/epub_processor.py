"""
================================================================================
模块名称：EPUB 解析与分块智能排版处理器 (Spine骨架保序与全文本无损版) 📖🖼️
模块路径：tts/epub_processor.py
核心职责：
    1. 遵循 EPUB 原生 Spine 骨架顺序进行书籍阅读流遍历，杜绝文档错位与跳漏
    2. 扁平化遍历所有最小块级元素（p, h1-h6, blockquote, img），杜绝外层嵌套 div 吞噬正文
    3. 物理提取内嵌图像并落盘至 LOCAL_TTS_IMAGES，并原子绑定邻近图注
    4. 采用多线程并发调用 DeepSeek 大模型排版，严格执行【防篡改红线指令】
================================================================================
"""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple, Optional, Union

import ebooklib
from bs4 import BeautifulSoup, Tag
from ebooklib import epub

from app.core.config import LOCAL_CORPUS_TXT, LOCAL_CORPUS_MD, LOCAL_TTS_IMAGES
from app.core.llm import get_llm
from tts.tts_prompts import CHAPTER_MARKDOWN_PROMPT, TTS_SYSTEM_PROMPT
from langchain_core.messages import HumanMessage, SystemMessage

# ==========================================
# 缓存目录初始化 📂
# ==========================================
CHUNK_CACHE_DIR = Path("data/cache/tts_chunks")
CHUNK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_TTS_IMAGES.mkdir(parents=True, exist_ok=True)
LOCAL_CORPUS_TXT.mkdir(parents=True, exist_ok=True)
LOCAL_CORPUS_MD.mkdir(parents=True, exist_ok=True)


def _get_cache_path(book_stem: str) -> Path:
    return CHUNK_CACHE_DIR / f"{book_stem}_chunks_cache.json"


def _load_chunk_cache(cache_path: Path) -> dict:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_chunk_to_cache(cache_path: Path, chunk_idx: int, formatted_text: str, lock: threading.Lock):
    with lock:
        cache_data = _load_chunk_cache(cache_path)
        cache_data[str(chunk_idx)] = formatted_text
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)


def _pack_elements_into_chunks(paragraphs: List[str], max_chunk_len: int = 3000) -> List[str]:
    chunks = []
    curr_chunk = []
    curr_len = 0

    for p in paragraphs:
        p_len = len(p)
        if curr_len + p_len > max_chunk_len and curr_chunk:
            chunks.append("\n\n".join(curr_chunk))
            curr_chunk = [p]
            curr_len = p_len
        else:
            curr_chunk.append(p)
            curr_len += p_len

    if curr_chunk:
        chunks.append("\n\n".join(curr_chunk))
    return chunks


def deduplicate_global_headers(md_text: str) -> str:
    seen_headers = set()
    output_lines = []
    for line in md_text.split("\n"):
        header_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if header_match:
            header_content = header_match.group(2).strip()
            if header_content in seen_headers:
                continue
            seen_headers.add(header_content)
        output_lines.append(line)
    return "\n".join(output_lines)


def clean_and_format_with_llm(chunk_input: Union[str, dict], llm) -> str:
    if isinstance(chunk_input, dict):
        text = chunk_input.get("raw_text") or chunk_input.get("chapter_content") or chunk_input.get("text") or str(chunk_input)
    else:
        text = str(chunk_input)

    if not text.strip():
        return ""

    system_instruction = (
        "你是一个高精度的学术文献排版引擎。你的任务是对文本进行结构化清洗，但必须遵守【绝对保真红线】。\n"
        "1. 智能净网：发挥你的语义优势，识别并剔除 CIP数据、ISBN、版权声明、印张定价等所有无用的出版物元数据垃圾。\n"
        "2. 标题提权：将真正的章节标题（如'第一章'、'1. xxx'）规范化为 Markdown 标题（##, ###），并智能修复被排版切断的标题断行。\n"
        "3. 🚫【绝对保真红线】：严禁进行任何形式的摘要、浓缩或改写！正文的叙述段落必须一字不落地保留原样！\n"
        "4. 🚫【多模态保护】：原文中出现的图片标记（形如 `![说明文字](/path/xxx.jpeg)`）必须原封不动地保留在它原本的段落位置，绝对不可遗漏！"
    )

    messages = [
        SystemMessage(content=system_instruction),
        HumanMessage(content=f"请对以下文本块进行智能清洗与无损排版：\n\n{text}"),
    ]

    try:
        response = llm.invoke(messages)
        res = str(response.content).strip()

        if res.startswith("```markdown"):
            res = res[11:]
        if res.startswith("```"):
            res = res[3:]
        if res.endswith("```"):
            res = res[:-3]
        return res.strip()
    except Exception as e:
        err_msg = str(e)
        if "402" in err_msg or "Insufficient Balance" in err_msg:
            print("  🚨【致命错误】DeepSeek API 账户余额不足，请充值后重试！")
            raise RuntimeError("DeepSeek API 欠费，已阻断批处理") from e
        if "401" in err_msg or "invalid_api_key" in err_msg:
            print("  🚨【致命错误】DeepSeek API Key 无效，请检查 .env 配置！")
            raise RuntimeError("DeepSeek API Key 无效") from e
        print(f"  ⚠️ 排版异常: {e}")
        return text


# ==============================================================================
# EPUB 核心解析主函数 (Spine 保序与无损提取) 🔄
# ==============================================================================
def process_epub_dual_outputs(
        epub_path: Path,
        txt_output_dir: Path = LOCAL_CORPUS_TXT,
        md_output_dir: Path = LOCAL_CORPUS_MD,
        max_chars: Optional[int] = None,
        max_workers: int = 4
) -> Tuple[bool, str, str, int]:
    book_stem = epub_path.stem
    clean_txt_path = txt_output_dir / f"{book_stem}.txt"
    final_md_path = md_output_dir / f"book_{book_stem}.md"
    cache_path = _get_cache_path(book_stem)
    cache_lock = threading.Lock()

    print(f"📖 正在解析电子书并启动 AI 排版: 《{book_stem}》...")

    try:
        book = epub.read_epub(str(epub_path))

        # 1. 物理保存内嵌图片
        book_img_dir = LOCAL_TTS_IMAGES / book_stem
        book_img_dir.mkdir(parents=True, exist_ok=True)
        image_manifest = {}

        for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
            try:
                raw_name = item.get_name()
                img_name = Path(raw_name).name
                save_disk_path = book_img_dir / img_name
                save_disk_path.write_bytes(item.get_content())
                image_manifest[img_name] = str(save_disk_path)
                image_manifest[raw_name] = str(save_disk_path)
            except Exception:
                continue

        # 🎯 2. 关键修复：严格按照 EPUB 的 Spine（书籍脊梁骨架）顺序读取，保证阅读流绝对保序
        spine_ids = [item[0] for item in book.spine if isinstance(item, tuple)]
        ordered_docs = []
        for sid in spine_ids:
            doc = book.get_item_with_id(sid)
            if doc and doc.get_type() == ebooklib.ITEM_DOCUMENT:
                ordered_docs.append(doc)

        # 兜底：若 Spine 解析为空，回退至全局文档列表
        if not ordered_docs:
            ordered_docs = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

        # 3. 提取原生原子文本与多模态标记
        all_paragraphs = []
        processed_img_srcs = set()

        for doc_item in ordered_docs:
            try:
                raw_bytes = doc_item.get_content()
                if not raw_bytes: continue
                soup = BeautifulSoup(raw_bytes, "html.parser")
            except Exception:
                continue

            body = soup.body if soup.body else soup
            # 🎯 关键修复：直接查找所有最小块级语义元素，不再依赖有缺陷的 recursive=False
            for elem in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "img", "image"]):
                _extract_raw_element(elem, image_manifest, all_paragraphs, processed_img_srcs)

        if max_chars is not None and max_chars > 0:
            total_len = 0
            trimmed = []
            for p in all_paragraphs:
                trimmed.append(p)
                total_len += len(p)
                if total_len >= max_chars: break
            all_paragraphs = trimmed

        raw_full_text = "\n\n".join(all_paragraphs)
        with open(clean_txt_path, "w", encoding="utf-8") as f:
            f.write(raw_full_text)

        # 4. 切块并召唤大模型排版
        chunks = _pack_elements_into_chunks(all_paragraphs, max_chunk_len=3000)
        total_chunks = len(chunks)

        chunk_cache = _load_chunk_cache(cache_path)
        pending_chunks = [(idx, chunk) for idx, chunk in enumerate(chunks) if str(idx) not in chunk_cache]

        if chunk_cache:
            print(f"🔄 发现断点缓存: 已排版 {len(chunk_cache)}/{total_chunks} 块，剩余 {len(pending_chunks)} 块待排版")
        else:
            print(f"🤖 即将启动 DeepSeek 智能语义排版: 共 {total_chunks} 个文本块...")

        if pending_chunks:
            layout_llm = get_llm(
                provider="deepseek",
                model_tier="flash",
                temperature=0.1,
                streaming=False,
            )

            safe_workers = min(max_workers, 3)
            with ThreadPoolExecutor(max_workers=safe_workers) as executor:
                future_map = {
                    executor.submit(clean_and_format_with_llm, chunk, layout_llm): (idx, chunk)
                    for idx, chunk in pending_chunks
                }
                completed_count = len(chunk_cache)
                for future in as_completed(future_map):
                    idx, _ = future_map[future]
                    completed_count += 1
                    try:
                        formatted_md = future.result()
                        _save_chunk_to_cache(cache_path, idx, formatted_md, cache_lock)
                        print(f"  [{completed_count}/{total_chunks}] 文本块 #{idx + 1} AI 智能排版完成 (已暂存)")
                    except Exception as e:
                        print(f"  ⚠️ 文本块 #{idx + 1} 处理异常: {e}")

        # 5. 组装 AI 处理完的高质量结果
        final_cache = _load_chunk_cache(cache_path)
        ordered_sections = [final_cache.get(str(i), "") for i in range(total_chunks)]
        combined_raw_md = "\n\n".join([sec for sec in ordered_sections if sec])
        final_clean_md = deduplicate_global_headers(combined_raw_md)

        with open(final_md_path, "w", encoding="utf-8") as f:
            f.write(final_clean_md)

        if cache_path.exists():
            cache_path.unlink(missing_ok=True)

        print(f"✅ 《{book_stem}》AI 智能清洗排版与 MD 生成完成！")
        return True, clean_txt_path.name, final_md_path.name, len(image_manifest)

    except Exception as e:
        print(f"❌ 解析/排版失败: {e}")
        return False, "", "", 0


def _extract_raw_element(elem, image_manifest, all_paragraphs, processed_img_srcs):
    """扁平化提取叶子节点，杜绝任何嵌套误杀"""
    if not isinstance(elem, Tag):
        return

    tag_name = elem.name.lower()

    # 处理图片
    if tag_name in ["img", "image"]:
        src = elem.get("src") or elem.get("xlink:href") or elem.get("href") or ""
        src_name = Path(src).name
        local_path = image_manifest.get(src_name) or image_manifest.get(src)

        if local_path and local_path not in processed_img_srcs:
            processed_img_srcs.add(local_path)
            alt = (elem.get("alt") or elem.get("title") or "").strip()

            if not alt or alt in ["古籍文献插图", "图片说明", ""]:
                nxt = elem.find_next_sibling(["p", "div", "span"])
                if nxt and re.match(r"^图\s*\d+", nxt.get_text().strip()):
                    alt = nxt.get_text().strip()

            if not alt:
                alt = f"史料插图: {Path(local_path).stem}"

            all_paragraphs.append(f"![{alt}]({local_path})")
        return

    # 防止 p 标签内部还套有 p 标签导致重复提取
    if tag_name == "p" and elem.find("p"):
        return

    text = elem.get_text().strip()
    if not text:
        return

    all_paragraphs.append(text)