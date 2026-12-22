"""
================================================================================
模块名称：PDF 解析与向量入库情况核查脚本 (只读) 📋🔍
模块路径：evaluation/audit_pdf_index.py
核心职责：
    对照“原始 PDF → 标准化语料 → 切片 → 向量库记录”，输出金标测试集目标文档的入库画像：
      1. 原始 PDF：页数、SHA-256、能否被项目解析器打开
      2. 解析结果：实际解析页数、失败页/空白页、有效字符数 (复用 PDFIngestor，写入临时目录，
         不触碰 SeaEcho-data)
      3. 切片结果：父块/子块数量、页码未知的子块数量、跨页子块数量
      4. 入库状态：任务总账本记录、语料文件是否落盘 (只读检查)
      5. (可选 --live) 向量库：该文档的切片数量、向量维度、payload 样例 (只读查询，不写入/删除)

用法：
    python -m evaluation.audit_pdf_index --pdf /path/to/原始.pdf
    python -m evaluation.audit_pdf_index --pdf /path/to/原始.pdf --live --output audit.json

说明：
    - 本脚本不做任何写库、删除或重建 Collection 的操作；--live 仅执行 count / scroll / get_collection。
    - 若文档尚未入库，脚本会如实报告“向量库中未找到”，不会伪造入库成功的结果。
================================================================================
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _quiet_logging() -> None:
    import logging

    logging.disable(logging.CRITICAL)


def audit(pdf_path: Path, live: bool, collection: Optional[str], sample_size: int = 3) -> Dict[str, Any]:
    _quiet_logging()
    import pymupdf

    from app.core.config import (
        LOCAL_CORPUS_MD,
        LOCAL_CORPUS_TXT,
        LOCAL_INGESTION_RECORD_FILE,
        QDRANT_PODCAST_COLLECTION,
        QDRANT_URL,
    )
    from app.core.tracker import TaskTracker
    from app.ingestion.pdf.ingestor import PDFIngestor
    from app.ingestion.pdf.parsers.pymupdf_parser import compute_file_hash, extract_pages
    from app.rag.data_loader import HierarchicalDocSplitter

    report: Dict[str, Any] = {"pdf_file": pdf_path.name}

    # 1. 原始 PDF
    with pymupdf.open(str(pdf_path)) as doc:
        report["raw_pdf"] = {
            "page_count": doc.page_count,
            "sha256": compute_file_hash(pdf_path),
            "encrypted": bool(doc.is_encrypted),
            "engine": f"pymupdf {pymupdf.VersionBind}",
        }

    # 2. 解析结果 (临时目录，不写入真实数据湖)
    with tempfile.TemporaryDirectory(prefix="seaecho_audit_") as tmp:
        tmp_dir = Path(tmp)
        ingestor = PDFIngestor(
            txt_dir=tmp_dir / "txt", md_dir=tmp_dir / "md", tracker=TaskTracker(tmp_dir / "record.json"),
        )
        document = ingestor.ingest(pdf_path)
    if document is None:
        report["ingestion"] = {"status": "failed"}
        return report
    meta = document.metadata
    report["ingestion"] = {
        "status": "success",
        "source_id": document.source_id,
        "title": document.title,
        "page_count": meta.get("page_count"),
        "parsed_page_count": meta.get("parsed_page_count"),
        "failed_pages": meta.get("failed_pages"),
        "blank_pages": meta.get("blank_pages"),
        "parse_complete": meta.get("parse_complete"),
        "total_chars": meta.get("total_chars"),
        "ocr_used": meta.get("ocr_used"),
    }

    # 3. 切片结果
    parent, children = HierarchicalDocSplitter().split_ingestion_document(document)
    known = [c for c in children if c.metadata.get("page_start") is not None]
    report["chunks"] = {
        "parent_count": 1 if parent.page_content.strip() else 0,
        "parent_page_range": [parent.metadata.get("page_start"), parent.metadata.get("page_end")],
        "child_count": len(children),
        "child_page_known": len(known),
        "child_page_unknown": len(children) - len(known),
        "child_cross_page": sum(1 for c in known if c.metadata["page_end"] > c.metadata["page_start"]),
        "child_metadata_keys": sorted(children[0].metadata.keys()) if children else [],
    }

    # 4. 正式数据湖中的落盘与任务状态 (只读)
    record: Dict[str, Any] = {}
    if Path(LOCAL_INGESTION_RECORD_FILE).is_file():
        try:
            record = json.loads(Path(LOCAL_INGESTION_RECORD_FILE).read_text(encoding="utf-8")).get(
                pdf_path.name, {}
            )
        except (OSError, json.JSONDecodeError):
            record = {}
    report["data_lake"] = {
        "corpus_txt_exists": (Path(LOCAL_CORPUS_TXT) / f"{document.source_id}.txt").is_file(),
        "corpus_md_exists": (Path(LOCAL_CORPUS_MD) / f"{document.source_id}.md").is_file(),
        "raw_copy_exists": (Path(LOCAL_CORPUS_TXT).parent.parent / "input_raw" / pdf_path.name).is_file(),
        "ingestion_record": record or None,
    }

    # 5. 向量库 (只读)
    report["vector_store"] = {"checked": False}
    if live:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models

        target_collection = collection or QDRANT_PODCAST_COLLECTION
        client = QdrantClient(url=QDRANT_URL)
        try:
            source_filter = models.Filter(
                must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=document.source_id))]
            )
            counted = client.count(collection_name=target_collection, exact=True, count_filter=source_filter).count
            info = client.get_collection(collection_name=target_collection)
            vectors = info.config.params.vectors
            size = vectors.size if hasattr(vectors, "size") else None
            points, _ = client.scroll(
                collection_name=target_collection, scroll_filter=source_filter,
                limit=max(sample_size, 1), with_payload=True,
            )
            samples = []
            for point in points:
                payload = dict(point.payload or {})
                if "page_content" in payload and payload["page_content"]:
                    payload["page_content"] = payload["page_content"][:80] + "…"
                samples.append({"point_id": point.id, "payload": payload})
            parent_count = client.count(
                collection_name=target_collection, exact=True,
                count_filter=models.Filter(must=[
                    models.FieldCondition(key="metadata.source", match=models.MatchValue(value=document.source_id)),
                    models.FieldCondition(key="metadata.is_parent", match=models.MatchValue(value=True)),
                ]),
            ).count
            report["vector_store"] = {
                "checked": True,
                "url": QDRANT_URL,
                "collection": target_collection,
                "vector_size": size,
                "distance": getattr(info.config.params.vectors, "distance", None),
                "points_of_document": counted,
                "parent_points": parent_count,
                "child_points": counted - parent_count,
                "payload_samples": samples,
            }
        finally:
            client.close()
    return report


def _print(report: Dict[str, Any]) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PDF 解析与向量入库情况核查 (只读)")
    parser.add_argument("--pdf", required=True, help="原始 PDF 路径")
    parser.add_argument("--live", action="store_true", help="额外只读查询向量库中该文档的记录")
    parser.add_argument("--collection", default=None, help="向量库集合名 (默认取项目配置)")
    parser.add_argument("--output", default=None, help="将核查结果写入 JSON 文件")
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf)
    if not pdf_path.is_file():
        print(f"❌ PDF 不存在: {pdf_path}")
        return 1
    report = audit(pdf_path, args.live, args.collection)
    _print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0 if report.get("ingestion", {}).get("status") == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
