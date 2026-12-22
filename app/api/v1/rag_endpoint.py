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

import json
import uuid
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from app.core.config import (
    LOCAL_RAW_INPUTS,
    LOCAL_INGESTION_RECORD_FILE,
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

# 时间戳格式：与 TaskTracker 写入 updated_at 的格式保持一致，便于字符串比较
_TASK_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


class SyncResponse(BaseModel):
    """知识库同步统一响应模型 📋"""
    status: str = Field(..., description="执行状态：success / error")
    message: str = Field(..., description="业务提示信息")
    details: Dict[str, Any] = Field(default_factory=dict, description="详细统计指标")


def _format_page_list(pages: List[Any]) -> str:
    """把页码列表格式化为可读写法：[2, 3, 7] ➔ "2、3、7" """
    return "、".join(str(p) for p in pages) if pages else "未知"


def _resolve_failure_message(file_path: Path, started_at: str) -> str:
    """
    解析器未能产出 IngestionDocument 时，回查任务总账本中本次运行记录的失败原因 🔍
    (IngestionPipeline.ingest_file 以返回 None 表示失败，具体原因由各解析插件写入总账本；
     此处只读账本文件，不实例化 TaskTracker，避免其构造过程中的写回副作用)
    """
    try:
        if Path(LOCAL_INGESTION_RECORD_FILE).is_file():
            with open(LOCAL_INGESTION_RECORD_FILE, "r", encoding="utf-8") as f:
                record = json.load(f).get(file_path.name)
            if (
                    isinstance(record, dict)
                    and record.get("status") == "failed"
                    and str(record.get("updated_at", "")) >= started_at
                    and record.get("error_message")
            ):
                return f"解析失败: {record['error_message']}"
    except Exception as e:
        logger.warning(f"⚠️ 回查任务总账本失败原因时出错 ({file_path.name}): {e}")
    return f"文件未能成功产出标准化文档资产（格式 {file_path.suffix.lower()} 可能尚未接入解析插件）"


def _background_ingest_worker(task_id: str, file_path: Path):
    """
    在独立后台线程中执行的重型长耗时任务，全程记录任务状态
    """
    try:
        started_at = datetime.now().strftime(_TASK_TIMESTAMP_FORMAT)
        TASK_STATUS[task_id]["status"] = "processing"
        logger.info(f"🚀 [后台任务启动] 任务ID [{task_id}] 正在调度: {file_path.name}")

        doc = ingestion_pipeline.ingest_file(file_path)
        if doc:
            inserted = rag_pipeline.index_documents([doc])
            # 标记成功并记录切片产出
            message = f"《{file_path.name}》已成功持久化 {inserted} 个切片至向量库！"
            task_details: Dict[str, Any] = {"inserted_chunks": inserted}

            # 解析不完整的文档 (如混合型 PDF 的扫描页) 必须在任务状态中显式告知，不得静默标记为完整成功
            failed_pages = doc.metadata.get("failed_pages") or []
            if doc.metadata.get("parse_complete") is False:
                message += (
                    f" 注意：该文档解析不完整，第 {_format_page_list(failed_pages)} 页未能提取文本，"
                    f"其内容未进入知识库。"
                )
                task_details["parse_complete"] = False
                task_details["failed_pages"] = failed_pages

            TASK_STATUS[task_id].update({
                "status": "success",
                "message": message,
                **task_details
            })
            logger.info(f"🎉 [后台任务完成] 任务ID [{task_id}] 《{file_path.name}》入库成功！")
        else:
            failure_message = _resolve_failure_message(file_path, started_at)
            TASK_STATUS[task_id].update({
                "status": "failed",
                "message": failure_message
            })
            logger.warning(f"⚠️ [后台任务] 任务ID [{task_id}] 《{file_path.name}》未能产出有效 IngestionDocument: {failure_message}")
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