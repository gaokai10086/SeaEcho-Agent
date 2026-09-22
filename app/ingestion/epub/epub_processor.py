"""
================================================================================
模块名称：EPUB 典籍解析与多模态保序重构处理器 (Head-Tail 物理靶向精准降本版) 📖🖼️
模块路径：app/ingestion/epub/epub_processor.py
核心职责：
    1. 遵循 EPUB 原生 Spine（书脊骨架）严格保序遍历，杜绝文档错位与跳读
    2. 扁平化提取最小语义块（p, h1-h6, blockquote, img），防止 div 嵌套吞噬正文
    3. 物理抽取内嵌高清图版并落盘，生成结构化 List[MediaAsset] 多模态资产契约
    4. 依托通用 ChunkCacheManager 实现线程安全断点续跑与自愈清理
    5. 🎯 Head-Tail 边缘靶向调度：前 3 块与后 3 块大模型精准去噪，中间正文本地毫秒级零成本放行
================================================================================
"""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict

import ebooklib
from bs4 import BeautifulSoup, Tag
from ebooklib import epub
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import (
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_EPUB_IMAGES,
    LOCAL_CACHE_DIR,
)
from app.core.logger import logger
from app.core.cache import ChunkCacheManager
from app.ingestion.base import MediaAsset  # 引入统一的多模态数据资产契约
from app.ingestion.epub.llm_processor import EPUBLLMProcessor
from app.ingestion.epub.prompts import EPUB_LAYOUT_SYSTEM_PROMPT, CHAPTER_MARKDOWN_PROMPT

# 资产目录预建
LOCAL_EPUB_IMAGES.mkdir(parents=True, exist_ok=True)
LOCAL_CORPUS_TXT.mkdir(parents=True, exist_ok=True)
LOCAL_CORPUS_MD.mkdir(parents=True, exist_ok=True)


def _pack_elements_into_chunks(paragraphs: List[str], max_chunk_len: int = 3000) -> List[str]:
    """将原子段落按照长度上限贪心打包为切片列表"""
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
    """消除跨切片拼接产生的全局重复 Markdown 标题"""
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


def _convert_md_to_clean_txt(md_text: str) -> str:
    """
    将排版清洗后的 Markdown 降级转换为高保真纯文本 (供 TTS 或纯文本检索) 📄✨
    """
    # 1. 转换图片语法: ![图注内容](路径) -> 保留图注文字，剥离本地物理路径
    text = re.sub(r"!\[(.*?)\]\(.*?\)", r"\1", md_text)
    # 2. 剥离各级 Markdown 标题符号 (# ## ###)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # 3. 剥离加粗与斜体语法标记 (* 或 _)
    text = re.sub(r"[\*_]{1,3}(.*?)[\*_]{1,3}", r"\1", text)
    # 4. 剥离 Markdown 引用块符号 (>)
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)
    # 5. 压缩多余连续空行，保持段落间双换行的呼吸感
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_and_format_with_llm(
    chunk_input: Union[str, dict],
    processor: EPUBLLMProcessor,
    chunk_idx: int,
    total_chunks: int,
    threshold_k: int = 3
) -> str:
    """
    🎯 物理坐标智能哨兵排版：
    前 3 块与后 3 块调用真实大模型清洗版权页，中间 90% 走本地正则极速通过！
    """
    if isinstance(chunk_input, dict):
        text = chunk_input.get("raw_text") or chunk_input.get("chapter_content") or chunk_input.get("text") or str(chunk_input)
    else:
        text = str(chunk_input)

    if not text.strip():
        return ""

    # 归一化物理切片序号 (分子，从 1 开始)
    curr_num = chunk_idx + 1

    # 🎯 物理绝对判定
    is_head = curr_num <= threshold_k
    is_tail = curr_num > (total_chunks - threshold_k) if total_chunks > (threshold_k * 2) else False

    # 1. 命中头尾高危区：调用真实 DeepSeek 过滤版权页与排版
    if is_head or is_tail:
        tag = f"头部卷首 [{curr_num}/{total_chunks}]" if is_head else f"尾部版权 [{curr_num}/{total_chunks}]"
        logger.info(f"🤖 [Head-Tail 哨兵] 文本块 #{curr_num}/{total_chunks} 命中{tag}，调用大模型精准过滤...")

        prompt_content = CHAPTER_MARKDOWN_PROMPT.format(chapter_content=text)
        messages = [
            SystemMessage(content=EPUB_LAYOUT_SYSTEM_PROMPT),
            HumanMessage(content=prompt_content),
        ]

        try:
            # 获取真实的 LLM 实例（无论包装层如何设计）
            real_llm = getattr(processor.layout_llm, "real_llm", processor.layout_llm)
            response = real_llm.invoke(messages)
            res = str(response.content).strip()

            # 防御性剥离 markdown 代码围栏
            if res.startswith("```markdown"):
                res = res[11:]
            elif res.startswith("```"):
                res = res[3:]
            if res.endswith("```"):
                res = res[:-3]
            return res.strip()
        except Exception as e:
            err_msg = str(e)
            if "402" in err_msg or "Insufficient Balance" in err_msg:
                logger.error("🚨【致命错误】DeepSeek API 账户余额不足，请充值后重试！")
                raise RuntimeError("DeepSeek API 欠费，已阻断批处理") from e
            if "401" in err_msg or "invalid_api_key" in err_msg:
                logger.error("🚨【致命错误】DeepSeek API Key 无效，请检查 .env 配置！")
                raise RuntimeError("DeepSeek API Key 无效") from e
            logger.warning(f"⚠️ 边缘大模型调用异常，降级为本地规则: {e}")

    # 2. ⚡ 中间 90% 的常规正文：直接调用本地零成本正则清洗 (0 Token 消耗，0 毫秒延迟)
    return processor.format_to_markdown(text)


# ==============================================================================
# EPUB 核心解析主函数 (Spine 保序与无损提取) 🔄
# ==============================================================================
def process_epub_dual_outputs(
    epub_path: Path,
    txt_output_dir: Path = LOCAL_CORPUS_TXT,
    md_output_dir: Path = LOCAL_CORPUS_MD,
    max_chars: Optional[int] = None,
    max_workers: int = 3
) -> Tuple[bool, str, str, List[MediaAsset]]:
    """
    EPUB 解包与 AI 结构化排版核心执行函数

    :return: (成功状态, txt文件名, md文件名, 多模态资产列表 List[MediaAsset])
    """
    book_stem = epub_path.stem
    clean_txt_path = txt_output_dir / f"{book_stem}.txt"
    final_md_path = md_output_dir / f"book_{book_stem}.md"

    # 1. 优雅委托通用缓存管理器
    cache_manager = ChunkCacheManager(
        cache_dir=LOCAL_CACHE_DIR / "epub_chunks",
        task_identifier=book_stem
    )

    logger.info(f"📖 正在解析电子书并启动 AI 排版: 《{book_stem}》...")

    try:
        book = epub.read_epub(str(epub_path))

        # 2. 物理抽取并保存内嵌图片
        book_img_dir = LOCAL_EPUB_IMAGES / book_stem
        book_img_dir.mkdir(parents=True, exist_ok=True)
        image_manifest: Dict[str, str] = {}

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

        # 3. 严格遵循 Spine 书脊骨架保序遍历
        spine_ids = [item[0] for item in book.spine if isinstance(item, tuple)]
        ordered_docs = []
        for sid in spine_ids:
            doc = book.get_item_with_id(sid)
            if doc and doc.get_type() == ebooklib.ITEM_DOCUMENT:
                ordered_docs.append(doc)

        if not ordered_docs:
            ordered_docs = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))

        # 4. 提取最小语义块与图注绑定，同时构建多模态资产对象
        all_paragraphs: List[str] = []
        processed_img_srcs = set()
        media_assets: List[MediaAsset] = []

        for doc_item in ordered_docs:
            try:
                raw_bytes = doc_item.get_content()
                if not raw_bytes:
                    continue
                soup = BeautifulSoup(raw_bytes, "html.parser")
            except Exception:
                continue

            body = soup.body if soup.body else soup
            for elem in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "img", "image"]):
                _extract_raw_element(
                    elem=elem,
                    image_manifest=image_manifest,
                    all_paragraphs=all_paragraphs,
                    processed_img_srcs=processed_img_srcs,
                    media_assets=media_assets,
                )

        # 采样截断支持 (用于快速测试冒烟)
        if max_chars is not None and max_chars > 0:
            total_len = 0
            trimmed = []
            for p in all_paragraphs:
                trimmed.append(p)
                total_len += len(p)
                if total_len >= max_chars:
                    break
            all_paragraphs = trimmed

        # 5. 切块并接入大模型并发排版
        chunks = _pack_elements_into_chunks(all_paragraphs, max_chunk_len=3000)
        total_chunks = len(chunks)

        cached_data = cache_manager.load_cache()
        pending_chunks = [(idx, chunk) for idx, chunk in enumerate(chunks) if str(idx) not in cached_data]

        if cached_data:
            logger.info(
                f"🔄 发现断点缓存: 已排版 {len(cached_data)}/{total_chunks} 块，剩余 {len(pending_chunks)} 块待排版"
            )
        else:
            logger.info(f"🤖 启动 DeepSeek 智能语义排版: 共 {total_chunks} 个文本块...")

        if pending_chunks:
            processor = EPUBLLMProcessor()
            # 🎯 显式注入分母（总块数），同步处理器状态
            if hasattr(processor, "init_session"):
                processor.init_session(total_chunks)

            safe_workers = min(max_workers, 3)
            with ThreadPoolExecutor(max_workers=safe_workers) as executor:
                # 🎯 显式将 processor 与真实的物理分子 idx、分母 total_chunks 传入 Worker
                future_map = {
                    executor.submit(
                        clean_and_format_with_llm,
                        chunk,
                        processor,
                        idx,
                        total_chunks
                    ): (idx, chunk)
                    for idx, chunk in pending_chunks
                }
                completed_count = len(cached_data)
                for future in as_completed(future_map):
                    idx, _ = future_map[future]
                    completed_count += 1
                    try:
                        formatted_md = future.result()
                        cache_manager.save_chunk(idx, formatted_md)
                        logger.info(f"  [{completed_count}/{total_chunks}] 文本块 #{idx + 1} AI 智能排版完成 (已暂存)")
                    except Exception as e:
                        logger.warning(f"  ⚠️ 文本块 #{idx + 1} 处理异常: {e}")

        # 6. 组装最终 Markdown 并消除跨块重复标题
        final_cache = cache_manager.load_cache()
        ordered_sections = [final_cache.get(str(i), "") for i in range(total_chunks)]
        combined_raw_md = "\n\n".join([sec for sec in ordered_sections if sec])
        final_clean_md = deduplicate_global_headers(combined_raw_md)

        # 写入清洗排版后的 Markdown 资产
        with open(final_md_path, "w", encoding="utf-8") as f:
            f.write(final_clean_md)

        # 7. 派生生成清洗好的高品质纯文本 TXT
        clean_pure_text = _convert_md_to_clean_txt(final_clean_md)
        with open(clean_txt_path, "w", encoding="utf-8") as f:
            f.write(clean_pure_text)

        # 8. 任务完成后打扫战场，清除临时缓存
        cache_manager.cleanup()

        logger.info(
            f"✅ 《{book_stem}》AI 智能清洗排版完成！"
            f"已生成高质量 .md 与 .txt 资产，捕获多模态图版 {len(media_assets)} 幅"
        )
        return True, clean_txt_path.name, final_md_path.name, media_assets

    except Exception as e:
        logger.error(f"❌ 解析/排版失败: {e}")
        return False, "", "", []


def _extract_raw_element(
    elem,
    image_manifest: Dict[str, str],
    all_paragraphs: List[str],
    processed_img_srcs: set,
    media_assets: List[MediaAsset],
):
    """扁平化提取最小语义叶子节点，处理多模态图片绑定与契约组装 🖼️"""
    if not isinstance(elem, Tag):
        return

    tag_name = elem.name.lower()

    if tag_name in ["img", "image"]:
        src = elem.get("src") or elem.get("xlink:href") or elem.get("href") or ""
        src_name = Path(src).name
        local_path = image_manifest.get(src_name) or image_manifest.get(src)

        if local_path and local_path not in processed_img_srcs:
            processed_img_srcs.add(local_path)
            alt = (elem.get("alt") or elem.get("title") or "").strip()

            # 智能嗅探相邻兄弟节点，绑定“图1-1 某某结构”图注
            if not alt or alt in ["古籍文献插图", "图片说明", ""]:
                nxt = elem.find_next_sibling(["p", "div", "span"])
                if nxt and re.match(r"^图\s*\d+", nxt.get_text().strip()):
                    alt = nxt.get_text().strip()

            if not alt:
                alt = f"史料插图: {Path(local_path).stem}"

            # 1. 在正文流中保留 Markdown 多模态锚点
            all_paragraphs.append(f"![{alt}]({local_path})")

            # 2. 同步实例化 MediaAsset，构建结构化对象列表
            media_assets.append(
                MediaAsset(
                    file_name=Path(local_path).name,
                    file_path=str(local_path),
                    caption=alt,
                    media_type="image",
                    extra={"origin_src": src},
                )
            )
        return

    # 防重策略：避免嵌套 <p> 造成段落双重提取
    if tag_name == "p" and elem.find("p"):
        return

    text = elem.get_text().strip()
    if not text:
        return

    all_paragraphs.append(text)