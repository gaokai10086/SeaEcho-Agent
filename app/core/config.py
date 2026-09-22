"""
================================================================================
模块名称：全局基础配置中心 (Global Infrastructure Configuration) 🧭
模块路径：app/core/config.py
核心职责：
    1. 统一加载环境配置 (.env / Api.env)
    2. 统筹本地数据湖路径 (原始输入、切片缓存、统一任务总账本、语料资产)
    3. 管理大模型 (DeepSeek / Gemini) 与 Embedding / Qdrant 向量库连接
    4. 声明云端 AutoDL 远程任务参数
    5. 提供基础存储目录自动自愈工具 (init_all_directories)
================================================================================
"""

import os
import warnings
from pathlib import Path
from dotenv import load_dotenv

# 过滤底层无害警告 🛡️
warnings.filterwarnings("ignore", category=RuntimeWarning, module="qdrant_client")

# =====================================================================
# 1. 基础路径与环境变量加载 📍
# =====================================================================
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent  # 项目根目录 🏠

# 自动优先加载 Api.env 或 .env
ENV_PATH = PROJECT_ROOT / "Api.env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=True)
else:
    load_dotenv(override=True)

# 本地数据存储主目录（支持环境变量注入，默认回退到同级目录） 📂
_data_base_dir = os.getenv("DATA_BASE_DIR")
if _data_base_dir:
    DATA_ROOT = Path(_data_base_dir)
else:
    DATA_ROOT = PROJECT_ROOT.parent / "SeaEcho-data"


# =====================================================================
# 2. 统一多模态数据池、任务总账本与语料资产配置 📚
# =====================================================================
# 🎯 核心统一输入池：所有原始文件（.epub / .pdf / .mp3 / .wav）统统放在这里！
LOCAL_RAW_INPUTS = DATA_ROOT / "input_raw"

# 🎯 核心统一总账本：全局单一状态文件
LOCAL_RECORD_DIR = DATA_ROOT / "records"
LOCAL_INGESTION_RECORD_FILE = LOCAL_RECORD_DIR / "ingestion_record.json"


# 语料与资产输出目录
LOCAL_CORPUS_ROOT = DATA_ROOT / "corpus"
LOCAL_CORPUS_TXT = LOCAL_CORPUS_ROOT / "txt"        # 高保真清洗后纯文本 📄
LOCAL_CORPUS_MD = LOCAL_CORPUS_ROOT / "md"          # 结构化排版 Markdown 资产 📝
LOCAL_CORPUS_LRC = LOCAL_CORPUS_ROOT / "lrc"        # 音频字幕对齐文件 🎵
LOCAL_CORPUS_DIR = LOCAL_CORPUS_MD                  # RAG 默认扫描的知识库目录

# 辅助缓存与内嵌插图存储目录
LOCAL_CACHE_DIR = DATA_ROOT / "cache"               # 切片缓存与中间态 🗄️
#  # 统一多模态媒体静态资产池
LOCAL_ASSETS_DIR = DATA_ROOT / "assets"                     # 多模态媒体资产根目录
LOCAL_IMAGES_DIR = LOCAL_ASSETS_DIR / "images"             # 全局多模态插图池 (EPUB/PDF/Crawler)
LOCAL_EPUB_IMAGES = LOCAL_IMAGES_DIR / "epub"              # EPUB 内嵌图版目录
LOCAL_PDF_IMAGES = LOCAL_IMAGES_DIR / "pdf"                # PDF 研报图表抽取目录

# 向后兼容别名（防止历史代码抛出 NameError）
LOCAL_TTS_IMAGES = LOCAL_EPUB_IMAGES

# 本地 TTS 参考音色库
LOCAL_TTS_ROOT = DATA_ROOT / "tts"
LOCAL_TTS_PROMPT_DIR = LOCAL_TTS_ROOT / "prompt_wav"
_prompt_env = os.getenv("LOCAL_TTS_PROMPT_PATH")
LOCAL_TTS_PROMPT_PATH = Path(_prompt_env) if _prompt_env else LOCAL_TTS_PROMPT_DIR / "wuye_fly_clean.wav"

# 本地 ASR 运行根目录
LOCAL_ASR_ROOT = DATA_ROOT / "asr"


# =====================================================================
# 3. 云端 AutoDL 连接与路径配置 ☁️
# =====================================================================
SFTP_HOST = os.getenv("SFTP_HOST")
SFTP_PORT = int(os.getenv("SFTP_PORT", 22))
SFTP_USER = os.getenv("SFTP_USER")
SFTP_PASS = os.getenv("SFTP_PASS")

SSH_HOST = SFTP_HOST
SSH_PORT = SFTP_PORT
SSH_USER = SFTP_USER
SSH_PASSWORD = SFTP_PASS

REMOTE_PYTHON_BIN = os.getenv("REMOTE_PYTHON_BIN", "/root/miniconda3/bin/python")
REMOTE_PROJECT_ROOT = os.getenv("REMOTE_PROJECT_ROOT", "/root/cloud-ssd/my_audio_project")
REMOTE_DATA_ROOT = os.getenv("REMOTE_DATA_ROOT", "/root/autodl-tmp/my_audio_project/data")

# 云端 TTS 路径
REMOTE_TTS_BASE = f"{REMOTE_DATA_ROOT}/tts"
REMOTE_TTS_INPUT = f"{REMOTE_TTS_BASE}/input"
REMOTE_TTS_PROMPT = f"{REMOTE_TTS_BASE}/pt_table"
REMOTE_TTS_OUTPUT = f"{REMOTE_TTS_BASE}/output"
REMOTE_TTS_SCRIPT = f"{REMOTE_PROJECT_ROOT}/IndexTTS_Api.py"

# 云端 ASR 路径
REMOTE_ASR_BASE = f"{REMOTE_DATA_ROOT}/asr"
REMOTE_ASR_INPUT = f"{REMOTE_ASR_BASE}/input"
REMOTE_ASR_OUTPUT = f"{REMOTE_ASR_BASE}/output"
REMOTE_ASR_SCRIPT = f"{REMOTE_PROJECT_ROOT}/Whisper_ASR_Api.py"


# =====================================================================
# 4. 大语言模型 (LLM) 基础配置 🤖
# =====================================================================
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "deepseek").lower()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
LLM_BASE_URL = os.getenv("BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL_FLASH: str = os.getenv("DEEPSEEK_MODEL_FLASH", "deepseek-chat")
DEEPSEEK_MODEL_PRO: str = os.getenv("DEEPSEEK_MODEL_PRO", "deepseek-reasoner")

# Google Gemini
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_FLASH: str = os.getenv("GEMINI_MODEL_FLASH", "gemini-2.0-flash-exp")
GEMINI_MODEL_PRO: str = os.getenv("GEMINI_MODEL_PRO", "gemini-1.5-pro")


# =====================================================================
# 5. 向量化数据库 (Embedding & Qdrant) 🧠
# =====================================================================
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPUAI_EMBEDDING_MODEL = os.getenv("ZHIPUAI_EMBEDDING_MODEL", "embedding-3")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_PODCAST_COLLECTION = os.getenv("QDRANT_PODCAST_COLLECTION", "seaecho_podcast_dev")
QDRANT_NL2SQL_COLLECTION = os.getenv("QDRANT_NL2SQL_COLLECTION", "seaecho_nl2sql_dev")

RAG_TOP_K: int = 6

# ==============================================================================
# 🎯 核心业务常量：全系统支持的多模态数据格式白名单
# ==============================================================================
# 音视频资产格式（预留 ASR / 防御）
AUDIO_EXTENSIONS: set = {".mp3", ".wav", ".mp4", ".m4a", ".aac", ".flac"}

# 典籍电子书格式
EPUB_EXTENSIONS: set = {".epub"}

# 通用文档与研报格式
DOCUMENT_EXTENSIONS: set = {".md", ".txt", ".pdf"}

# 全系统唯一总支持集合（供前端上传组件与后端路由共享）
ALL_SUPPORTED_EXTENSIONS: list = sorted(list(
    AUDIO_EXTENSIONS | EPUB_EXTENSIONS | DOCUMENT_EXTENSIONS
))


# =====================================================================
# 6. 本地目录初始化自愈函数 📁
# =====================================================================
def init_all_directories():
    """自动创建系统运行所需的全部核心文件夹 🛠️"""
    folders = [
        LOCAL_RAW_INPUTS,
        LOCAL_RECORD_DIR,
        LOCAL_CORPUS_ROOT,
        LOCAL_CORPUS_TXT,
        LOCAL_CORPUS_MD,
        LOCAL_CORPUS_LRC,
        LOCAL_ASSETS_DIR,
        LOCAL_CACHE_DIR
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)