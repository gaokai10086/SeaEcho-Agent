"""Markdown 文档 TTS 流水线：从 .md 提取正文并触发云端语音合成 🎙️"""

import os
import re
from pathlib import Path
from tqdm import tqdm

from app.core.config import (
    LOCAL_TTS_INPUT_MD,          # Markdown 待播报输入目录 📂
    LOCAL_CORPUS_TXT,         # 提取后用于朗读的纯文本缓存目录 📄
    LOCAL_TTS_PROMPT_PATH,       # 参考音色音频路径 🎵
    LOCAL_MD_TTS_OUTPUT_AUDIO,   # Markdown 专属音频输出目录 🎧
    LOCAL_TTS_RECORD_FILE,       # 任务状态记录文件 📝
    REMOTE_TTS_INPUT,            # 云端文本输入目录 ☁️
    REMOTE_TTS_PROMPT,           # 云端音色目录 ☁️
    REMOTE_TTS_OUTPUT,           # 云端音频输出目录 ☁️
    REMOTE_TTS_SCRIPT,           # 云端合成脚本路径 ⚙️
    REMOTE_PYTHON_BIN,           # 云端 Python 解释器 🐍
    init_all_directories,
)
from app.core.remote_client import AutoDLClient
from app.core.tracker import TaskTracker


class MarkdownTTSPipeline:
    def __init__(self):
        init_all_directories()
        self.tracker = TaskTracker(LOCAL_TTS_RECORD_FILE)
        self.client = AutoDLClient()

    @staticmethod
    def _extract_body_text(md_content: str) -> str:
        """从 Markdown 文档中提取正文并清洗格式标记 🧹"""
        # 1. 以 --- 分割，提取正文（分割线之后的部分）
        parts = md_content.split("---")
        raw_body = parts[-1].strip() if len(parts) > 1 else md_content.strip()

        # 2. 清洗常用 Markdown 标记以获得自然的朗读纯文本
        cleaned = raw_body
        cleaned = re.sub(r"#+\s*", "", cleaned)                # 去除标题标记 (#, ##, ...)
        cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)    # 去除加粗 (**)
        cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)        # 去除斜体 (*)
        cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned, flags=re.MULTILINE) # 去除无序列表符
        cleaned = re.sub(r"^\s*\d+\.\s+", "", cleaned, flags=re.MULTILINE) # 去除有序列表编号
        cleaned = re.sub(r">\s*", "", cleaned)                 # 去除引用符号 (>)
        cleaned = re.sub(r"\n{2,}", "\n\n", cleaned)           # 压缩多余空行

        return cleaned.strip()

    def process_single_md(self, md_file: Path) -> bool:
        """处理单篇 Markdown 文件：解析正文 ➔ 写入纯文本 ➔ 云端合成 ➔ 下载音频 🔄"""
        base_name = md_file.stem  #  文件名后缀
        md_filename = md_file.name  #  文件名
        print(f"\n{'=' * 25} 正在处理 Markdown: 📄《{md_filename}》 {'=' * 25}")

        clean_txt_path = LOCAL_CORPUS_TXT / f"{base_name}.txt"
        output_audio_name = f"{base_name}.wav"
        local_audio_path = LOCAL_MD_TTS_OUTPUT_AUDIO / output_audio_name
        prompt_wav_path = Path(LOCAL_TTS_PROMPT_PATH)

        try:
            # 1. 读取与清洗 Markdown 正文 📖
            self.tracker.update_status(md_filename, status="cleaning")
            with open(md_file, "r", encoding="utf-8") as f:
                raw_md = f.read()

            body_text = self._extract_body_text(raw_md)
            if not body_text:
                raise ValueError("正文内容为空，无法进行语音合成")

            with open(clean_txt_path, "w", encoding="utf-8") as f:
                f.write(body_text)
            print(f"✅ 正文提取完成，已生成纯文本: {clean_txt_path.name}")

            # 2. 云端交互与推理阶段 ☁️
            remote_txt_target = f"{REMOTE_TTS_INPUT}/{clean_txt_path.name}"
            remote_audio_target = f"{REMOTE_TTS_OUTPUT}/{output_audio_name}"

            with self.client:
                # A. 上传文本与参考音频 📤
                self.tracker.update_status(md_filename, status="uploading")
                print("📤 正在上传清洗文本与参考音频到云端...")
                self.client.upload_file(clean_txt_path, remote_txt_target)

                prompt_name = prompt_wav_path.name
                if prompt_wav_path.exists():
                    self.client.upload_file(prompt_wav_path, f"{REMOTE_TTS_PROMPT}/{prompt_name}")
                else:
                    print(f"ℹ️ 本地未找到音频，将直接复用云端已存在的: {prompt_name}")

                # B. 远程触发合成并实时监听进度 🎙️
                self.tracker.update_status(md_filename, status="synthesizing")
                print("🧠 正在远程执行 TTS 语音合成并开启实时监控...")

                cmd = (
                    f"{REMOTE_PYTHON_BIN} -u {REMOTE_TTS_SCRIPT} "
                    f'--txt_name "{clean_txt_path.name}" '
                    f'--prompt_name "{prompt_name}" '
                    f'--out_name "{output_audio_name}" '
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

                # C. 下载生成的完整音频 📥
                self.tracker.update_status(md_filename, status="downloading")
                print("\n📥 正在下载生成的音频文件到专属目录...")
                self.client.download_file(remote_audio_target, local_audio_path)

            # 3. 完成打点 🏁
            self.tracker.update_status(md_filename, status="completed")
            print(f"🎉 📄《{md_filename}》处理完毕！音频保存至: {local_audio_path}")
            return True

        except Exception as e:
            err_msg = f"处理异常: {str(e)}"
            print(f"❌ 📄《{md_filename}》{err_msg}")
            self.tracker.update_status(md_filename, status="failed", error_message=err_msg)
            return False

    def run_batch(self):
        """批量扫描并处理待播放 Markdown 文件夹 📂"""
        all_mds = list(LOCAL_TTS_INPUT_MD.glob("*.md"))
        if not all_mds:
            print(f"📂 {LOCAL_TTS_INPUT_MD} 目录下未找到任何 .md 文件")
            return

        unprocessed = [f for f in all_mds if not self.tracker.is_done(f.name)]
        print(f"📊 扫描发现 {len(all_mds)} 篇 Markdown 文档，待处理: {len(unprocessed)} 篇")

        for md_file in unprocessed:
            self.process_single_md(md_file)


if __name__ == "__main__":
    pipeline = MarkdownTTSPipeline()
    pipeline.run_batch()