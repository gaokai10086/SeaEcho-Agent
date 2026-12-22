"""
================================================================================
模块名称：测试运行基座 (pytest 全局夹具与隔离环境引导) 🧪🧰
模块路径：app/tests/conftest.py
核心职责：
    1. 把项目根目录加入模块搜索路径，保证 `app.*` 可被直接导入
    2. 在任何 app 模块导入【之前】，把数据湖重定向到一次性的隔离目录，
       确保自动化测试绝不读写真实的 SeaEcho-data（语料、任务总账本、原始文件池）
    3. 提供可复用夹具：隔离数据目录、临时 PDFIngestor、任务总账本

说明：
    - app/core/config.py 通过 load_dotenv(override=True) 加载 .env，会覆盖外部环境变量，
      因此这里在导入前把 override 关掉，再用 DATA_BASE_DIR 注入隔离目录 (仅作用于测试进程)。
    - 如需对真实数据目录做人工验收，可显式设置 SEA_ECHO_TEST_USE_REAL_DATA=1。
================================================================================"""

import os
import sys
import tempfile
from pathlib import Path

import dotenv
import pytest

# ---------------------------------------------------------------------------
# 1. 模块搜索路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# 2. 数据目录隔离 (必须发生在导入 app.core.config 之前)
# ---------------------------------------------------------------------------
_USE_REAL_DATA = os.getenv("SEA_ECHO_TEST_USE_REAL_DATA") == "1"

if not _USE_REAL_DATA:
    # 向量库统一指向测试专用集合，避免自动化测试污染生产集合 (测试结束后由集成用例删除)
    os.environ.setdefault("QDRANT_PODCAST_COLLECTION", "seaecho_pdf_integration_test")

if not _USE_REAL_DATA and not os.getenv("DATA_BASE_DIR"):
    _isolated_root = Path(tempfile.mkdtemp(prefix="seaecho_test_data_"))
    os.environ["DATA_BASE_DIR"] = str(_isolated_root)

    _original_load_dotenv = dotenv.load_dotenv

    def _load_dotenv_keep_env(*args, **kwargs):
        """测试进程内：已存在的环境变量优先于 .env (保证隔离数据目录生效)"""
        kwargs["override"] = False
        return _original_load_dotenv(*args, **kwargs)

    dotenv.load_dotenv = _load_dotenv_keep_env

from app.core.config import (  # noqa: E402  (必须在上述隔离引导之后导入)
    LOCAL_CORPUS_TXT,
    LOCAL_CORPUS_MD,
    LOCAL_RAW_INPUTS,
    LOCAL_INGESTION_RECORD_FILE,
    DATA_ROOT,
    init_all_directories,
)
from app.core.tracker import TaskTracker  # noqa: E402


@pytest.fixture(scope="session")
def isolated_data_root() -> Path:
    """本次测试会话使用的隔离数据湖根目录"""
    init_all_directories()
    return Path(DATA_ROOT)


@pytest.fixture()
def pdf_ingestor(isolated_data_root):
    """使用隔离语料目录与独立任务总账本的 PDFIngestor (每个用例互不干扰)"""
    from app.ingestion.pdf.ingestor import PDFIngestor

    tmp_root = Path(tempfile.mkdtemp(prefix="pdf_case_", dir=str(isolated_data_root)))
    tracker_file = tmp_root / "records" / "ingestion_record.json"
    tmp_root.joinpath("txt").mkdir()
    tmp_root.joinpath("md").mkdir()
    ingestor = PDFIngestor(
        txt_dir=tmp_root / "txt",
        md_dir=tmp_root / "md",
        tracker=TaskTracker(tracker_file),
    )
    ingestor.tracker_file = tracker_file  # 便于用例直接读取总账本断言任务状态
    return ingestor
