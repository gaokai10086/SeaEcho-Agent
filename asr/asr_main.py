"""
ASR 播客与音频批处理流水线 🎙️
支持：MLX Whisper 本地极速转写 ➔ 标准 LRC 时间戳提取 ➔ 纯文本纠错 ➔ 康奈尔/时间线导读 ➔ 多模态 Markdown 组装
"""

import os
import threading
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

from app.core.config import (
    LOCAL_ASR_INPUT_AUDIO,
    LOCAL_ASR_RECORD_FILE,
    init_all_directories,
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_CORPUS_LRC
)
from app.core.logger import logger
from app.core.remote_client import AutoDLClient
from app.core.tracker import TaskTracker
from asr.llm_formatter import ASRLLMProcessor

def is_valid_file(file_path: Path) -> bool:
    """校验文件是否存在且内容非空（大小大于 0）🛡️"""
    return file_path.exists() and file_path.stat().st_size > 0


def seconds_to_lrc_timestamp(seconds: float) -> str:
    """将秒数转换为标准 [mm:ss.xx] LRC 格式 ⏱️"""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"[{mins:02d}:{secs:05.2f}]"


class LocalWhisperModel:
    """本地 MLX Whisper 模型封装类（专为 Mac Apple Silicon 优化） 🍎"""

    def __init__(self, model_size: str = "small"):
        import mlx_whisper  # 局部导入 📦
        self.mlx_whisper = mlx_whisper
        self.model_path = f"mlx-community/whisper-{model_size}-mlx"
        self.initial_prompt = "这是一段标准的简体中文语音转写记录，包含了完整的逗号、句号等标点符号。"
        logger.info(f"✅ 本地 MLX Whisper 引擎准备就绪 (模型: {self.model_path})")

    def _start_background_timer(self, interval: int = 5):
        stop_event = threading.Event()

        def timer_worker():
            start_tick = time.time()
            while not stop_event.is_set():
                if stop_event.wait(timeout=interval):
                    break
                elapsed = time.time() - start_tick
                logger.info(f"⏳ 仍在本地极速转写中，已耗时: {elapsed:.0f} 秒...")

        timer_thread = threading.Thread(target=timer_worker, daemon=True)
        timer_thread.start()
        return stop_event

    def transcribe(self, audio_path: str) -> List[Dict[str, Any]]:
        """执行本地转写并返回携带精细时间戳的 segments 列表 🚀"""
        logger.info(f"🚀 开始使用 Mac GPU 极速转写音频: {audio_path}")
        start_time = time.time()
        stop_event = self._start_background_timer(interval=5)

        try:
            result = self.mlx_whisper.transcribe(
                audio_path,
                path_or_hf_repo=self.model_path,
                language="zh",
                initial_prompt=self.initial_prompt
            )
        finally:
            stop_event.set()

        total_elapsed = time.time() - start_time
        logger.info(f"🎉 本地转写完成！总耗时: {total_elapsed:.1f} 秒")
        return result.get("segments", [])


class ASRPipeline:
    def __init__(self, use_remote: bool = False):
        init_all_directories()
        self.use_remote = use_remote
        self.tracker = TaskTracker(LOCAL_ASR_RECORD_FILE)
        self.supported_extensions = {".wav", ".mp3", ".m4a", ".flac", ".mp4"}
        self.llm = ASRLLMProcessor()

        if self.use_remote:
            self.client = AutoDLClient()
            self.local_model = None
        else:
            self.client = None
            self.local_model = LocalWhisperModel(model_size="small")

    def _segments_to_lrc_and_text(self, segments: List[Dict[str, Any]]) -> Tuple[str, str]:
        """将 Whisper 的碎片段合并为自然句的 LRC 时间戳文本与纯文本 🧱"""
        lrc_lines = []
        pure_texts = []

        current_sentence = ""
        sentence_start_time = 0.0

        # 定义断句的标点符号集合 (不包括逗号)
        end_punctuations = set("。！？.!?")

        for seg in segments:
            start_time = seg.get("start", 0.0) if isinstance(seg, dict) else getattr(seg, "start", 0.0)
            text = (seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")).strip()
            if not text:
                continue

            # 如果缓冲区是空的，记录这句（组合句）的起始时间
            if not current_sentence:
                sentence_start_time = start_time

            # 拼接碎渣子（如果需要的话，可以在中间加空格，但中文通常直接相连）
            current_sentence += text

            # 触发断句落盘的两个条件：
            # 1. 碰到句末标点（。！？）
            # 2. 或者当前攒的句子已经太长了（比如超过 40 个字），强制换行防溢出
            if (current_sentence[-1] in end_punctuations) or len(current_sentence) > 40:
                timestamp = seconds_to_lrc_timestamp(sentence_start_time)
                lrc_lines.append(f"{timestamp} {current_sentence}")
                pure_texts.append(current_sentence)

                # 清空缓冲区，准备装下一句
                current_sentence = ""

        # 兜底：处理录音结尾最后一个没有标点的残句
        if current_sentence:
            timestamp = seconds_to_lrc_timestamp(sentence_start_time)
            lrc_lines.append(f"{timestamp} {current_sentence}")
            pure_texts.append(current_sentence)

        return "\n".join(lrc_lines), "".join(pure_texts)

    def _save_all_transcripts(
            self,
            base_name: str,
            lrc_content: str,
            corrected_text: str,
            ai_guide_content: str
    ) -> Tuple[Path, Path, Path]:
        """持久化保存 LRC 时间戳文件、纯文本 TXT 与终极 Markdown 资产 💾"""
        lrc_path = LOCAL_CORPUS_LRC / f"{base_name}.lrc"
        txt_path = LOCAL_CORPUS_TXT / f"{base_name}.txt"
        md_path = LOCAL_CORPUS_MD / f"podcast_{base_name}.md"

        # 1. 保存 LRC 文件（供播放器与时间轴检索）
        with open(lrc_path, "w", encoding="utf-8") as f:
            f.write(lrc_content)

        # 2. 保存纠错后的纯文本（供无时间戳的全文检索）
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(corrected_text)

        # 3. 组装终极 Markdown 资产（导读 + 带时间戳的校对正文）
        full_md_content = (
            f"{ai_guide_content}\n\n"
            f"---\n\n"
            f"# 📜 校对正文 \n\n"
            f"```lrc\n"
            f"{lrc_content}\n"
            f"```\n"
        )
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(full_md_content)

        return lrc_path, txt_path, md_path

    def _transcribe_local(self, audio_file: Path) -> Tuple[str, str]:
        """本地执行转写并提取 (LRC文本, 纯文本) 💻"""
        if self.local_model is None:
            self.local_model = LocalWhisperModel(model_size="small")

        segments = self.local_model.transcribe(str(audio_file))
        return self._segments_to_lrc_and_text(segments)

    def process_single_audio(self, audio_file: Path) -> bool:
        """处理单条音频：多级检查 ➔ 语音转写(含时间戳) ➔ 纠错 ➔ 导读 ➔ 双模态落盘 🔄"""
        audio_name = audio_file.stem
        audio_filename = audio_file.name
        lrc_path = LOCAL_CORPUS_LRC / f"{audio_name}.lrc"
        txt_path = LOCAL_CORPUS_TXT / f"{audio_name}.txt"
        md_path = LOCAL_CORPUS_MD / f"podcast_{audio_name}.md"

        logger.info(f"\n{'=' * 25} 正在处理音频: 🎙️《{audio_filename}》 {'=' * 25}")

        # 1. 终极产物检查
        if is_valid_file(md_path) and is_valid_file(lrc_path):
            logger.info(f"⏩ 发现最终笔记与 LRC 已就绪，跳过当前任务: {md_path.name}")
            self.tracker.update_status(audio_filename, status="completed")
            return True

        try:
            # 2. 中间转写产物检查
            if is_valid_file(lrc_path) and is_valid_file(txt_path):
                logger.info(f"⏩ 发现已有 LRC 与 TXT，跳过语音识别: {lrc_path.name}")
                with open(lrc_path, "r", encoding="utf-8") as f:
                    lrc_content = f.read().strip()
                with open(txt_path, "r", encoding="utf-8") as f:
                    pure_text = f.read().strip()
            else:
                self.tracker.update_status(audio_filename, status="transcribing")
                # 目前本地运行 mlx_whisper
                lrc_content, pure_text = self._transcribe_local(audio_file)

            # 3. 调用 LLM 进行纯文本正文纠错
            self.tracker.update_status(audio_filename, status="correcting")
            logger.info("🔍 正在调用 DeepSeek 进行上下文保真纠错与断句...")
            corrected_text = self.llm.correct_and_format_transcript(pure_text)

            # 4. 调用 LLM 生成时间线/康奈尔导读大纲
            self.tracker.update_status(audio_filename, status="generating_guide")
            logger.info("✨ 正在调用 DeepSeek 生成结构化导读大纲...")
            # 取样前 1.5 万字生成导读，防止超长阻塞
            sample_for_guide = corrected_text[:15000] if len(corrected_text) > 15000 else corrected_text
            ai_guide_content = self.llm.generate_guide(sample_for_guide, audio_title=audio_name)

            # 5. 保存三份核心资产
            lrc_p, txt_p, md_p = self._save_all_transcripts(
                base_name=audio_name,
                lrc_content=lrc_content,
                corrected_text=corrected_text,
                ai_guide_content=ai_guide_content
            )
            logger.info(f"✅ 资产组装完成: {lrc_p.name} | {txt_p.name} | {md_p.name}")
            self.tracker.update_status(audio_filename, status="completed")
            return True

        except Exception as e:
            err_msg = f"处理异常: {str(e)}"
            logger.error(f"❌ 🎙️《{audio_filename}》{err_msg}")
            self.tracker.update_status(audio_filename, status="failed", error_message=err_msg)
            return False

    def run_batch(self):
        """批量扫描并处理音频 📂"""
        all_audios = [
            f for f in LOCAL_ASR_INPUT_AUDIO.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_extensions
        ]

        if not all_audios:
            logger.warning(f"📂 {LOCAL_ASR_INPUT_AUDIO} 目录下未找到任何支持的音频文件！")
            return

        unprocessed = [f for f in all_audios if not self.tracker.is_done(f.name)]
        logger.info(f"📊 扫描发现 {len(all_audios)} 个音频文件，待处理: {len(unprocessed)} 个")

        for audio_file in unprocessed:
            self.process_single_audio(audio_file)


if __name__ == "__main__":
    pipeline = ASRPipeline(use_remote=False)
    pipeline.run_batch()