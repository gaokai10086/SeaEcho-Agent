"""
全局统一日志记录器 📝
负责集中配置控制台日志与文件日志格式、级别。
"""

import sys
import logging
from typing import Optional


def setup_logger(
    name: str = "SeaEcho",
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    创建并配置标准 Logger 实例 🛠️
    """
    logger_instance = logging.getLogger(name)
    logger_instance.setLevel(level)

    # 避免重复添加 Handler 导致日志重复打印
    if not logger_instance.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # 控制台输出 Handler 🖥️
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger_instance.addHandler(console_handler)

        # 可选：文件落盘 Handler 💾
        if log_file:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger_instance.addHandler(file_handler)

    return logger_instance


# 暴露全局默认 logger 实例供全项目统一引用 🌐
logger = setup_logger("SeaEcho-Core")