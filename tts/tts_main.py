"""
TTS 电子书批处理流水线 (图文多模态与安全并发版) 📚🖼️
支持：多级非空缓存检查 ➔ EPUB 文本与图片提取 ➔ DeepSeek 章节排版与 AI 导读注入 ➔ 云端语音合成
"""

import os
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from app.core.config import (
    LOCAL_TTS_INPUT_EPUB,
    LOCAL_TTS_PROMPT_PATH,
    LOCAL_TTS_RECORD_FILE,
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_CORPUS_ROOT,
    REMOTE_TTS_INPUT,
    REMOTE_TTS_PROMPT,
    REMOTE_TTS_OUTPUT,
    REMOTE_TTS_SCRIPT,
    REMOTE_PYTHON_BIN,
    init_all_directories,
)
from app.core.logger import logger
from app.core.remote_client import AutoDLClient
from app.core.tracker import TaskTracker
from tts.epub_processor import (
    process_epub_dual_outputs,
    clean_and_format_with_llm,
    deduplicate_global_headers,
    _pack_elements_into_chunks,
)
from tts.llm_processor import TTSLLMProcessor


def is_valid_file(file_path: Path) -> bool:
    """校验文件是否存在且内容非空（大小大于 0）🛡️"""
    return file_path.exists() and file_path.stat().st_size > 0


class TTSPipeline:
    def __init__(self):
        """初始化目录结构、任务追踪器、远程客户端与大模型处理器 ⚙️"""
        init_all_directories()
        self.tracker = TaskTracker(LOCAL_TTS_RECORD_FILE)
        self.client = AutoDLClient()
        self.llm = TTSLLMProcessor()

    def _format_txt_to_structured_md(self, txt_content: str, max_workers: int = 3) -> str:
        """调用 DeepSeek 多线程将纯文本重构为结构化排版 Markdown 🤖⚡"""
        paragraphs = [p.strip() for p in txt_content.split("\n") if p.strip()]
        chunks = _pack_elements_into_chunks(paragraphs, max_chunk_len=3500)
        total_chunks = len(chunks)

        safe_workers = min(max_workers, 3)
        logger.info(f"🤖 启动 DeepSeek 正文重构排版: 共 {total_chunks} 个文本块，并发线程数: {safe_workers}")

        formatted_results = []
        layout_llm = self.llm.layout_llm

        with ThreadPoolExecutor(max_workers=safe_workers) as executor:
            future_map = {
                executor.submit(clean_and_format_with_llm, chunk, layout_llm): idx
                for idx, chunk in enumerate(chunks)
            }
            completed_count = 0
            for future in as_completed(future_map):
                completed_count += 1
                idx = future_map[future]
                try:
                    formatted_md = future.result()
                    logger.info(f"  [{completed_count}/{total_chunks}] 文本块 #{idx + 1} 重构排版完成")
                    if formatted_md:
                        formatted_results.append((idx, formatted_md))
                except Exception as e:
                    logger.info(f"  ⚠️ 文本块 #{idx + 1} 排版异常: {e}")

        formatted_results.sort(key=lambda x: x[0])
        all_md_sections = [md for _, md in formatted_results if md]
        combined_raw_md = "\n\n".join(all_md_sections)
        return deduplicate_global_headers(combined_raw_md)

    def _generate_and_inject_guide(self, book_name: str, clean_txt_path: Path, final_md_path: Path):
        """生成 AI 导读并结合结构化正文合成终极 MD 文件 🧠"""
        try:
            with open(clean_txt_path, "r", encoding="utf-8") as f:
                raw_txt_content = f.read()

            # 1. 检查是否存在已排版的正文，若无则调用大模型从 .txt 重构排版 📝
            original_md = ""
            if is_valid_file(final_md_path):
                with open(final_md_path, "r", encoding="utf-8") as f:
                    original_md = f.read()

            if not original_md.strip():
                logger.info(f"📑 未发现现有排版正文，正在从 [{clean_txt_path.name}] 重构章节排版...")
                original_md = self._format_txt_to_structured_md(raw_txt_content, max_workers=3)

            # 2. 生成全书 AI 导读（安全采样前 4,000 字符，确保响应极速不挂起）🧭
            logger.info(f"🧭 正在调用 DeepSeek 为《{book_name}》生成全书 AI 导读...")
            sample_len = 4000
            sampled_text = raw_txt_content[:sample_len] if len(raw_txt_content) > sample_len else raw_txt_content

            # 🎯 【核心拦截 1】：剥离采样文本中的图片标签，避免污染 AI 导读
            sampled_text_no_img = re.sub(r"!\[.*?\]\(.*?\)", "", sampled_text)

            ai_guide_content = self.llm.generate_book_guide(sampled_text_no_img, book_title=book_name)

            # 🎯 【核心拦截 2】：强力清洗 AI 导读结果，确保导读部分绝对没有图片
            ai_guide_content = re.sub(r"!\[.*?\]\(.*?\)", "", ai_guide_content).strip()

            # 3. 组合并写入终极 Markdown 资产 📦
            combined_content = (
                f"{ai_guide_content}\n\n"
                f"---\n\n"
                f"# 📜 校对正文\n\n"
                f"{original_md}"
            )

            with open(final_md_path, "w", encoding="utf-8") as f:
                f.write(combined_content)

            logger.info(f"✅ 书籍全局 AI 导读与结构化正文整合成功: {final_md_path.name}")
        except Exception as e:
            logger.error(f"❌ AI 导读与排版整合异常: {str(e)}")

    def process_single_book(self, epub_file: Path, max_chars_test: int = None, only_text: bool = False) -> bool:
        """处理单本书籍：逆向多级非空缓存检查 ➔ 本地解析/排版 ➔ AI 导读注入 ➔ (可选)云端合成 ➔ 下载 🔄"""
        book_name = epub_file.stem
        epub_filename = epub_file.name
        logger.info(f"正在处理电子书: 📖《{book_name}》")

        clean_txt_path = LOCAL_CORPUS_TXT / f"{book_name}.txt"
        final_md_path = LOCAL_CORPUS_MD / f"book_{book_name}.md"

        if only_text and is_valid_file(final_md_path) and is_valid_file(clean_txt_path):
            logger.info(f"⏩ 发现终极排版笔记 [{final_md_path.name}] 已就绪，跳过任务")
            self.tracker.update_status(epub_filename, status="text_completed")
            return True

        clean_filename = clean_txt_path.name

        if is_valid_file(clean_txt_path):
            logger.info(f"⏩ 本地已存在清洗文本 [{clean_txt_path.name}]，跳过 EPUB 解析")
            self._generate_and_inject_guide(book_name, clean_txt_path, final_md_path)
        else:
            self.tracker.update_status(epub_filename, status="cleaning")
            logger.info(f"📦 正在解析并清洗 EPUB: {epub_filename}...")
            success, clean_filename, md_filename, img_count = process_epub_dual_outputs(
                epub_path=epub_file,
                txt_output_dir=LOCAL_CORPUS_TXT,
                md_output_dir=LOCAL_CORPUS_MD,
                max_chars=max_chars_test,
                max_workers=3
            )
            if not success:
                err_msg = "EPUB 解析或排版失败"
                logger.error(f"❌ 《{book_name}》{err_msg}")
                self.tracker.update_status(epub_filename, status="failed", error_message=err_msg)
                return False

            self._generate_and_inject_guide(book_name, clean_txt_path, final_md_path)

        if only_text:
            self.tracker.update_status(epub_filename, status="text_completed")
            logger.info(f"✅ 《{book_name}》文本与 DeepSeek 排版 MD 生成完毕 (跳过语音合成)")
            return True

        prompt_wav_path = Path(LOCAL_TTS_PROMPT_PATH)
        output_audio_name = f"{book_name}.wav"
        remote_txt_target = f"{REMOTE_TTS_INPUT}/{clean_filename}"
        remote_audio_target = f"{REMOTE_TTS_OUTPUT}/{output_audio_name}"
        local_audio_path = LOCAL_CORPUS_ROOT / output_audio_name

        try:
            with self.client:
                self.tracker.update_status(epub_filename, status="uploading")
                logger.info("📤 正在上传清洗文本与参考音频到云端...")
                self.client.upload_file(clean_txt_path, remote_txt_target)

                prompt_name = prompt_wav_path.name
                if is_valid_file(prompt_wav_path):
                    self.client.upload_file(prompt_wav_path, f"{REMOTE_TTS_PROMPT}/{prompt_name}")
                else:
                    logger.info(f"ℹ️ 本地未找到参考音频，直接复用云端: {prompt_name}")

                self.tracker.update_status(epub_filename, status="synthesizing")
                logger.info("🧠 正在远程执行 TTS 语音合成并监听进度...")

                cmd = (
                    f"{REMOTE_PYTHON_BIN} -u {REMOTE_TTS_SCRIPT} "
                    f"--txt_name {clean_filename} "
                    f"--prompt_name {prompt_name} "
                    f"--out_name {output_audio_name} "
                    f"--workers 1"
                )

                pbar = None
                for log_line in self.client.execute_command_stream(cmd):
                    if log_line.startswith("START_TOTAL:"):
                        try:
                            total_cnt = int(log_line.split(":")[1].strip())
                            pbar = tqdm(total=total_cnt, desc="🎙️ Mac 实时合成进度", unit="段")
                        except Exception:
                            pass
                    elif log_line.startswith("PROGRESS:"):
                        if pbar:
                            pbar.update(1)
                    else:
                        if log_line:
                            tqdm.write(f"☁️ [云端] {log_line}")

                if pbar:
                    pbar.close()

                self.tracker.update_status(epub_filename, status="downloading")
                logger.info("📥 正在下载生成的音频文件到本地...")
                self.client.download_file(remote_audio_target, local_audio_path)

            self.tracker.update_status(epub_filename, status="completed")
            logger.info(f"🎉 《{book_name}》全流程处理完成！音频保存至: {local_audio_path.name}")
            return True

        except Exception as e:
            err_msg = f"云端处理异常: {str(e)}"
            logger.error(f"❌ 《{book_name}》{err_msg}")
            self.tracker.update_status(epub_filename, status="failed", error_message=err_msg)
            return False

    def run_batch(self, only_text: bool = False, max_chars_test: int = None):
        """批量扫描并处理 EPUB 书籍 📂"""
        all_epubs = list(LOCAL_TTS_INPUT_EPUB.glob("*.epub"))
        if not all_epubs:
            logger.warning(f"📂 {LOCAL_TTS_INPUT_EPUB} 目录下未找到任何 .epub 文件")
            return

        unprocessed = [f for f in all_epubs if not self.tracker.is_done(f.name)]
        logger.info(f"📊 扫描发现 {len(all_epubs)} 本书籍，其中待处理: {len(unprocessed)} 本")

        for epub_file in unprocessed:
            self.process_single_book(epub_file, max_chars_test=max_chars_test, only_text=only_text)


if __name__ == "__main__":
    pipeline = TTSPipeline()
    #   max_chars_test=20000 切片截取
    pipeline.run_batch(only_text=True)