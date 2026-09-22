"""
================================================================================
模块名称：知识库管理与增量同步路由网关 (任务状态追踪版) 📚📖🖼️
模块路径：app/api/v1/rag_endpoint.py
核心职责：
    1. 提供 /sync 接口：触发 RAGPipeline 扫描本地语料库增量 🔄
    2. 提供 /upload 接口：秒级落盘并派发带 task_id 的后台入库任务 📤
    3. 提供 /task/{task_id} 接口：为前端提供高频轮询探针，保障完成态感知 🔍
    4. 异步后台任务 (BackgroundTasks)：彻底释放 HTTP 响应，杜绝 Streamlit 前端锁死 ⚡
================================================================================
"""

import uuid
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from app.core.config import (
    LOCAL_RAW_INPUTS,
    ALL_SUPPORTED_EXTENSIONS,
)
from app.core.logger import logger
from app.ingestion.pipeline import IngestionPipeline
from app.rag.pipeline import RAGPipeline

router = APIRouter(prefix="/rag", tags=["RAG Admin"])

ingestion_pipeline = IngestionPipeline()
rag_pipeline = RAGPipeline()

# 🎯 全局任务状态账本 (内存轻量注册表)
TASK_STATUS: Dict[str, Dict[str, Any]] = {}


class SyncResponse(BaseModel):
    """知识库同步统一响应模型 📋"""
    status: str = Field(..., description="执行状态：success / error")
    message: str = Field(..., description="业务提示信息")
    details: Dict[str, Any] = Field(default_factory=dict, description="详细统计指标")


def _background_ingest_worker(task_id: str, file_path: Path):
    """
    在独立后台线程中执行的重型长耗时任务，全程记录任务状态
    """
    try:
        TASK_STATUS[task_id]["status"] = "processing"
        logger.info(f"🚀 [后台任务启动] 任务ID [{task_id}] 正在调度: {file_path.name}")

        doc = ingestion_pipeline.ingest_file(file_path)
        if doc:
            inserted = rag_pipeline.index_documents([doc])
            # 标记成功并记录切片产出
            TASK_STATUS[task_id].update({
                "status": "success",
                "message": f"《{file_path.name}》已成功持久化 {inserted} 个切片至向量库！",
                "inserted_chunks": inserted
            })
            logger.info(f"🎉 [后台任务完成] 任务ID [{task_id}] 《{file_path.name}》入库成功！")
        else:
            TASK_STATUS[task_id].update({
                "status": "failed",
                "message": f"文件未能成功产出标准化文档资产"
            })
            logger.warning(f"⚠️ [后台任务] 任务ID [{task_id}] 《{file_path.name}》未能产出有效 IngestionDocument")
    except Exception as e:
        logger.error(f"❌ [后台任务异常] 任务ID [{task_id}] 《{file_path.name}》处理失败: {e}", exc_info=True)
        TASK_STATUS[task_id].update({
            "status": "failed",
            "message": f"解析处理异常: {str(e)}"
        })


@router.get("/task/{task_id}", summary="查询后台任务执行状态")
async def get_task_status(task_id: str):
    """
    供前端周期性轮询，获取异步入库任务的执行状态与完成详情 🔍
    """
    task = TASK_STATUS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"未查询到任务: {task_id}")
    return task


@router.post("/sync", response_model=SyncResponse, summary="手动触发全量增量同步")
async def sync_knowledge_base():
    """手动触发本地已就绪语料库的增量同步扫描与向量写入 🔄"""
    logger.info("📚 收到知识库增量同步指令...")
    try:
        run_report = await asyncio.to_thread(rag_pipeline.run)
        return SyncResponse(
            status="success",
            message=f"知识库增量同步完成！本次处理切片: {run_report.get('processed_chunks', 0)} 个",
            details=run_report
        )
    except Exception as e:
        logger.error(f"❌ 知识库同步失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"增量入库执行异常: {str(e)}")


@router.post("/upload", response_model=SyncResponse, summary="上传多源资产并全自动入库")
async def upload_and_ingest(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """
    接收资产文件并秒级异步响应 📤
    - 校验白名单并快速落盘
    - 为每个文件生成 task_id 并加入后台异步队列
    - 即刻返回 task_id 凭据供前端监听完成通知
    """
    if not files:
        raise HTTPException(status_code=400, detail="上传文件列表为空")

    saved_files: List[str] = []
    rejected_unsupported: List[str] = []
    task_manifest: List[Dict[str, str]] = []
    supported_set = set(ALL_SUPPORTED_EXTENSIONS)

    try:
        raw_target_dir = Path(LOCAL_RAW_INPUTS)
        raw_target_dir.mkdir(parents=True, exist_ok=True)

        for file in files:
            if not file.filename:
                continue

            safe_filename = Path(file.filename).name
            suffix = Path(safe_filename).suffix.lower()

            if suffix not in supported_set:
                rejected_unsupported.append(safe_filename)
                logger.warning(f"🚫 [格式拒绝] 未知或不支持的资产类型: {safe_filename}，已拦截。")
                continue

            file_path = raw_target_dir / safe_filename
            content = await file.read()
            with open(file_path, "wb") as f:
                f.write(content)

            saved_files.append(safe_filename)
            logger.info(f"💾 原始资产成功落盘至 [input_raw]: {safe_filename}")

            # 🎯 为任务生成全局唯一追踪凭据
            task_id = f"task_{uuid.uuid4().hex[:10]}"
            TASK_STATUS[task_id] = {
                "task_id": task_id,
                "filename": safe_filename,
                "status": "pending",
                "message": "任务已排队，等待处理"
            }
            task_manifest.append({"task_id": task_id, "filename": safe_filename})

            # 派发后台异步执行
            background_tasks.add_task(_background_ingest_worker, task_id, file_path)

        msg = f"已成功接收 {len(saved_files)} 份知识资产，已生成异步追踪任务并在后台入库！"
        if rejected_unsupported:
            msg += f" (拦截未知格式: {rejected_unsupported})"

        return SyncResponse(
            status="success",
            message=msg,
            details={
                "saved_files": saved_files,
                "rejected_files": rejected_unsupported,
                "tasks": task_manifest,
                "status": "processing_in_background"
            }
        )
    except Exception as e:
        logger.error(f"❌ 文件上传初始化失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"文件处理异常: {str(e)}")