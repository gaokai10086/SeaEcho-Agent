"""通用任务跟踪器：基于本地 JSON 文件管理任务处理状态 🧭"""

import json
from datetime import datetime
from pathlib import Path
from typing import Union, Optional, Dict, Any


class TaskTracker:
    """通用任务状态跟踪器 📝"""

    # 🎯 默认的状态说明文档，持久化保存在 JSON 中
    DEFAULT_SCHEMA_GUIDE = {
        "status_options": {
            "pending": "待处理：调度器会抓取并执行",
            "synthesizing": "处理中：任务正在云端/本地运行",
            "completed": "已完成：调度器自动跳过",
            "failed": "失败：执行出错，需排查后重置"
        },
        "description": "带有下划线前缀 '_' 的键均为系统元数据或说明，不作为任务文件处理。"
    }

    def __init__(self, record_file: Union[str, Path]):
        # 将 record_file 设为必填参数，实例化时必须显式指定路径 📍
        self.record_file = Path(record_file)
        self.records = self._load()
        self._ensure_schema_guide()

    def _ensure_schema_guide(self):
        """确保 JSON 中始终存在状态指引说明 📖"""
        if "_schema_guide" not in self.records:
            self.records["_schema_guide"] = self.DEFAULT_SCHEMA_GUIDE
            self._save()

    def _load(self) -> dict:
        """读取已完成记录 📖"""
        if self.record_file.exists():
            try:
                with open(self.record_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        """保存记录到本地 JSON 💾"""
        self.record_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.record_file, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def update_status(
        self,
        filename: str,
        status: str,
        error_message: Optional[str] = None,
        note: Optional[str] = None
    ):
        """
        更新任务状态及详细信息 📝
        :param filename: 文件名（如 "音频_01.mp3" 或 "书籍_01.epub"）
        :param status: 状态字符串（pending, synthesizing, completed, failed 等）
        :param error_message: 失败时的异常信息
        :param note: 人工或系统填写的自定义备注
        """
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        task_info = self.records.get(filename, {})
        task_info["status"] = status
        task_info["updated_at"] = now_str

        if error_message:
            task_info["error_message"] = error_message
        elif status == "completed":
            task_info["error_message"] = None

        # 记录自定义备注 📌
        if note is not None:
            task_info["_note"] = note

        self.records[filename] = task_info
        self._save()

    def is_done(self, filename: str) -> bool:
        """判断任务是否已全部成功完成 ✅"""
        task_info = self.records.get(filename)
        if isinstance(task_info, dict):
            return task_info.get("status") == "completed"
        elif isinstance(task_info, bool):
            return task_info
        return False

    def mark_done(self, filename: str, note: Optional[str] = None):
        """便捷标记为已完成 🏁"""
        self.update_status(filename, status="completed", note=note)

    def get_status(self, filename: str) -> str:
        """获取当前文件的最新状态 🔍"""
        task_info = self.records.get(filename)
        if isinstance(task_info, dict):
            return task_info.get("status", "pending")
        return "pending"

    def get_all_tasks(self) -> Dict[str, Any]:
        """获取所有有效任务项（自动过滤掉 _ 开头的说明字段） 📂"""
        return {
            k: v for k, v in self.records.items()
            if not k.startswith("_")
        }