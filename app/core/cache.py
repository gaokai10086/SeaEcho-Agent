"""
================================================================================
模块名称：通用线程安全切片断点缓存管理器 🛡️💾
模块路径：app/core/cache.py
核心职责：
    1. 提供基于 JSON 文件的切片级结果持久化 (支持断点续跑)
    2. 内置线程互斥锁 (threading.Lock)，杜绝并发写入竞争冲突
    3. 支持通用增量读取、写入与任务完成后的缓存自愈清理
================================================================================
"""

import json
import threading
from pathlib import Path
from typing import Dict, Any, Optional
from app.core.logger import logger


class ChunkCacheManager:
    """通用的分块断点缓存管理器 (线程并发安全)"""

    def __init__(self, cache_dir: Path, task_identifier: str):
        """
        :param cache_dir: 缓存根目录 (如 data/cache/chunks)
        :param task_identifier: 当前任务唯一标识 (如书名、音频名)，用于隔离生成文件名
        """
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / f"{task_identifier}_chunks_cache.json"
        self._lock = threading.Lock()

    def load_cache(self) -> Dict[str, Any]:
        """线程安全读取全部已暂存的切片数据"""
        with self._lock:
            if self.cache_file.exists() and self.cache_file.stat().st_size > 0:
                try:
                    with open(self.cache_file, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception as e:
                    logger.warning(f"⚠️ 读取缓存文件失败 [{self.cache_file.name}], 将回退为空缓存: {e}")
                    return {}
            return {}

    def save_chunk(self, chunk_idx: int, content: str):
        """线程安全保存单个切片结果"""
        with self._lock:
            # 重新加载最新数据，防止其他并发进程写冲突
            cache_data = {}
            if self.cache_file.exists() and self.cache_file.stat().st_size > 0:
                try:
                    with open(self.cache_file, "r", encoding="utf-8") as f:
                        cache_data = json.load(f)
                except Exception:
                    cache_data = {}

            cache_data[str(chunk_idx)] = content
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)

    def is_chunk_cached(self, chunk_idx: int) -> bool:
        """判断特定序号的切片是否已成功缓存"""
        data = self.load_cache()
        return str(chunk_idx) in data

    def cleanup(self):
        """全流程顺利跑完后，清理临时断点缓存文件"""
        with self._lock:
            if self.cache_file.exists():
                try:
                    self.cache_file.unlink(missing_ok=True)
                    logger.info(f"🧹 任务完成，临时缓存已清除: {self.cache_file.name}")
                except Exception as e:
                    logger.warning(f"⚠️ 清理临时缓存文件失败: {e}")