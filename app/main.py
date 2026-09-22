"""
================================================================================
模块名称：FastAPI 主服务启动入口 (Application Server Entry) 🚀
模块路径：app/main.py
核心职责：
    1. 基于 Lifespan 异步上下文管理器管理应用启动预检与目录初始化 ⚙️
    2. 配置全局 CORS 跨域中间件 🌐
    3. 静态资源挂载：将本地图片目录通过 /static/images 暴露给 Web 端 🖼️
    4. 统一版本前缀 /api/v1 挂载 Chat 与 RAG 路由 📚
    5. 提供健康检查接口 (/health) 与根路径重定向 (/docs) 🩺
================================================================================
"""

import os
import warnings
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

# 过滤底层警告
warnings.filterwarnings("ignore", category=RuntimeWarning, module="qdrant_client")

from app.core.config import (
    LOCAL_CORPUS_DIR,
    LOCAL_CORPUS_MD,
    LOCAL_RAW_INPUTS,
)
from app.core.logger import logger
from app.api.v1.chat_endpoint import router as chat_router
from app.api.v1.rag_endpoint import router as rag_router


# =============================================================================
# 1. 应用生命周期管理器 (Lifespan Context Manager) ⚙️
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 官方推荐的生命周期管理钩子
    负责服务启动前的物理目录创建、数据依赖预检与关闭后的资源回收
    """
    logger.info("⚙️ [Lifespan Startup] 开始初始化系统核心语料存储目录...")
    try:
        # 确保关键路径物理存在
        for path_dir in [LOCAL_CORPUS_DIR, LOCAL_CORPUS_MD, LOCAL_RAW_INPUTS]:
            Path(path_dir).mkdir(parents=True, exist_ok=True)

        # 确保多模态图片静态目录存在
        images_dir = Path(LOCAL_CORPUS_MD) / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        logger.info("✅ [Lifespan Startup] 核心数据目录与多模态资产路径全部就绪！")
    except Exception as e:
        logger.error(f"❌ [Lifespan Startup] 目录初始化异常: {e}", exc_info=True)
        raise e

    yield  # 此时 FastAPI 处于正常服务接收请求阶段

    logger.info("🛑 [Lifespan Shutdown] FastAPI 服务生命周期结束，安全释放资源。")


# =============================================================================
# 2. FastAPI 应用实例化 🚀
# =============================================================================
app = FastAPI(
    title="SeaEcho-Agent 智能体知识库平台",
    description="基于 LangGraph + Qdrant + DeepSeek 构建的专业级 RAG 多模态智能体平台",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# 配置跨域中间件（允许 Streamlit 等 Web 前端跨端口调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态多模态文件目录（便于前端直接通过 URL 访问图片）
static_images_path = Path(LOCAL_CORPUS_MD) / "images"
static_images_path.mkdir(parents=True, exist_ok=True)
app.mount(
    "/static/images",
    StaticFiles(directory=str(static_images_path)),
    name="static_images"
)

# 挂载 API 业务路由 (统一挂载 /api/v1 前缀)
app.include_router(chat_router, prefix="/api/v1")
app.include_router(rag_router, prefix="/api/v1")


# =============================================================================
# 3. 基础探针与重定向路由 🩺
# =============================================================================
@app.get("/", include_in_schema=False)
async def root():
    """根路径自动跳转至交互式 API 调试文档 📑"""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
async def health_check():
    """服务健康检查探针：供 start_all.py 轮询探测 🩺"""
    return {
        "status": "healthy",
        "service": "SeaEcho-Agent",
        "version": "1.0.0"
    }


# =============================================================================
# 4. 开发调试本地启动入口
# =============================================================================
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("SERVER_PORT", 8000))
    reload_flag = os.getenv("DEBUG", "true").lower() == "true"

    logger.info(f"🌐 服务即将启动: http://{host}:{port} (在线文档: http://{host}:{port}/docs)")
    uvicorn.run(app, host=host, port=port, reload=False,access_log=True)