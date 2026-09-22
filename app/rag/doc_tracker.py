"""
语料库文件变更与入库状态追踪器 📂
支持：mtime + MD5 双重增量校验 ➔ 变更检测 ➔ 脏记录清理 ➔ JSON 状态持久化
"""

import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Tuple, Set, List

from app.core.config import LOCAL_CORPUS_MD, LOCAL_CACHE_DIR
from app.core.logger import logger

# 统一存放于全局缓存目录下的 RAG 状态追踪文件 💾
DEFAULT_DOC_TRACKER_FILE = LOCAL_CACHE_DIR / "rag_corpus_tracker.json"


class CorpusDocTracker:
    #  自动创建存放json记录的换成目录
    def __init__(self, record_file: Path = DEFAULT_DOC_TRACKER_FILE):
        self.record_file = record_file
        self.record_file.parent.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, Dict[str, Any]] = self._load_records()

    #  从本地磁盘读取接送状态记录文件，如果记录的文件不存在，内容为空或json 格式损坏，会捕获异常并返回空字典，防止程序启动时崩溃
    def _load_records(self) -> Dict[str, Dict[str, Any]]:
        """从本地磁盘读取状态记录 JSON 文件 📖"""
        if self.record_file.exists() and self.record_file.stat().st_size > 0:
            try:
                with open(self.record_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"读取 RAG 语料状态文件异常，已重置为空: {e}")
                return {}
        return {}

    #  将内存中维护的最新状态字典以格式化的 json 写回磁盘，实现状态落盘
    def save_records(self) -> None:
        """将当前内存中的状态记录持久化写入磁盘 💾"""
        try:
            with open(self.record_file, "w", encoding="utf-8") as f:
                json.dump(self.records, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存 RAG 语料状态记录失败: {e}")

    #  以流式方式计算文件的MD5内容哈希值
    @staticmethod
    def calculate_file_hash(file_path: Path) -> str:
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()

    #   执行两极高效过滤算法，判断该文件是否需要重新切分与向量化
    def check_file_status(self, file_path: Path) -> Tuple[bool, str]:
        file_key = file_path.name
        current_mtime = file_path.stat().st_mtime

        # 1. 检查是否存在历史记录，如果文件名未在记录中，直接判断为新文件
        if file_key not in self.records:
            return True, "new_file"

        cached_info = self.records[file_key]

        # 2. 第一级校验：修改时间戳比对
        if cached_info.get("mtime") == current_mtime:
            return False, "unchanged"

        # 3. 第二级校验：时间戳发生变动时，计算内容哈希
        current_hash = self.calculate_file_hash(file_path)
        if cached_info.get("hash") == current_hash:
            # 仅时间变动但内容未变，静默修正 mtime 记录即可
            self.records[file_key]["mtime"] = current_mtime
            return False, "mtime_updated_only"

        return True, "content_modified"

    #  将md文件成功切分并写入向量库后，将该文件的当前mtime,hash,父id,子切片数量登记到内存中，为下一次扫描提供对比基准
    def record_processed_file(self, file_path: Path, parent_id: str, child_count: int) -> None:
        """
        记录已成功切分入库的文件元数据 📝
        :param file_path: 目标文件路径
        :param parent_id: 绑定的全局父文档 UUID
        :param child_count: 生成的子切片数量
        """
        file_key = file_path.name
        self.records[file_key] = {
            "mtime": file_path.stat().st_mtime,
            "hash": self.calculate_file_hash(file_path),
            "parent_id": parent_id,
            "child_count": child_count,
            "path": str(file_path),
        }

    #  对比 json 历史记录中的文件与磁盘上实际存在的文件，如果发现某文件在磁盘上已被物理删除，自动从记录中抹除掉该条目并落盘
    def clean_deleted_files(self, existing_file_names: Set[str]) -> List[str]:
        """
        清理在磁盘上已被物理删除但仍残留在 JSON 中的孤儿记录 🧹
        :param existing_file_names: 当前磁盘上实际存在的文件名集合
        :return: 被清理的文件名列表
        """
        tracked_keys = list(self.records.keys())
        removed_keys = []

        for file_key in tracked_keys:
            if file_key not in existing_file_names:
                del self.records[file_key]
                removed_keys.append(file_key)
                logger.info(f"🗑️ 检测到本地文件已删除，已同步清理记录: {file_key}")

        if removed_keys:
            self.save_records()

        return removed_keys