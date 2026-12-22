"""
================================================================================
模块名称：PDF 文档摄入全链路集成测试 (真实服务) 🧪🔗
模块路径：app/tests/test_pdf_integration.py
核心目标：在真实的 Qdrant / 智谱 Embedding / DeepSeek 服务上验证完整业务闭环
    上传 ➔ 任务状态 ➔ TXT/Markdown ➔ IngestionDocument ➔ 父子块 ➔ 向量库元数据 ➔ 检索问答 ➔ 页码溯源
    以及：重复上传、失败重试、解析不完整提示、同名不同内容、EPUB 回归

运行条件 (缺一则整体跳过，不会误报通过)：
    1. 项目 .env 中配置了可用的 QDRANT_URL / ZHIPUAI_API_KEY / DEEPSEEK_API_KEY
    2. Qdrant 服务可连通
    3. 默认使用隔离数据目录与测试专用集合 seaecho_pdf_integration_test (见 conftest.py)，不污染生产数据

真实业务文档 (可选)：设置环境变量 SEA_ECHO_TEST_PDF=/path/to/真实.pdf，
    将额外执行一次“真实 PDF 摄入 + 检索”用例，并与自动生成样本的结果区分记录。

运行方式：
    cd SeaEcho-Agent && python -m pytest app/tests/test_pdf_integration.py -v -s
================================================================================
"""

import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from app.core.config import (
    DEEPSEEK_API_KEY,
    LOCAL_CORPUS_MD,
    LOCAL_RAW_INPUTS,
    LOCAL_CORPUS_TXT,
    QDRANT_PODCAST_COLLECTION,
    QDRANT_URL,
    ZHIPUAI_API_KEY,
)

TEST_COLLECTION = "seaecho_pdf_integration_test"
REAL_PDF_ENV = "SEA_ECHO_TEST_PDF"


def _qdrant_available() -> bool:
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=QDRANT_URL, timeout=5)
        try:
            client.get_collections()
        finally:
            client.close()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not (ZHIPUAI_API_KEY and DEEPSEEK_API_KEY and _qdrant_available()),
    reason="需要可用的 Qdrant、智谱 Embedding 与 DeepSeek 服务 (读取项目 .env)",
)

# 用于校验答案页码的引用写法：[第12页] / 第 12-13 页 / 第12页
_PAGE_CITATION = re.compile(r"第\s*(\d+)(?:\s*[-~—至]\s*(\d+))?\s*页")


def _cited_pages(answer: str) -> List[int]:
    pages: List[int] = []
    for start, end in _PAGE_CITATION.findall(answer):
        start, end = int(start), int(end or start)
        pages.extend(range(min(start, end), max(start, end) + 1))
    return pages


# ---------------------------------------------------------------------------
# 夹具
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def live():
    """延迟导入 API 层 (导入时会连接 Qdrant 并初始化流水线)，并提供 TestClient 与清理逻辑"""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.api.v1 import rag_endpoint

    client = TestClient(app)
    ctx = SimpleNamespace(
        client=client,
        endpoint=rag_endpoint,
        pipeline=rag_endpoint.ingestion_pipeline,
        rag=rag_endpoint.rag_pipeline,
        qdrant=rag_endpoint.rag_pipeline.vector_manager.client,
        evidence={},  # 供实施报告引用的真实输出
    )

    def scroll(source: str) -> List[Dict[str, Any]]:
        from qdrant_client.http import models

        points, _ = ctx.qdrant.scroll(
            collection_name=QDRANT_PODCAST_COLLECTION,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))]
            ),
            limit=500,
            with_payload=True,
        )
        return [p.payload for p in points]

    def drop_sources(sources: List[str]):
        from qdrant_client.http import models

        ctx.qdrant.delete(
            collection_name=QDRANT_PODCAST_COLLECTION,
            points_selector=models.Filter(
                should=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=s)) for s in sources]
            ),
        )

    ctx.scroll = scroll
    ctx.drop_sources = drop_sources

    # 起始状态必须干净：若测试集合中有残留先清空
    if QDRANT_PODCAST_COLLECTION == TEST_COLLECTION:
        ctx.qdrant.delete_collection(TEST_COLLECTION)
        rag_endpoint.rag_pipeline.vector_manager._ensure_collection_exists()

    yield ctx

    # 清理：只删除本次测试写入的文档；仅当集合是测试专用集合时才整体删除
    ctx.drop_sources(list(ctx.evidence.get("sources", [])))
    if QDRANT_PODCAST_COLLECTION == TEST_COLLECTION:
        ctx.qdrant.delete_collection(TEST_COLLECTION)


def _upload(live, path: Path) -> Dict[str, Any]:
    """通过现有 /api/v1/rag/upload 接口上传单个文件，并轮询到终态，返回任务记录"""
    with open(path, "rb") as f:
        response = live.client.post(
            "/api/v1/rag/upload",
            files=[("files", (path.name, f, "application/octet-stream"))],
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["details"]["saved_files"] == [path.name]

    task_id = body["details"]["tasks"][0]["task_id"]
    for _ in range(120):
        task = live.client.get(f"/api/v1/rag/task/{task_id}").json()
        if task["status"] in {"success", "failed"}:
            return task
    raise AssertionError(f"任务 {task_id} 长时间未进入终态")


def _raw(name: str) -> Path:
    target = Path(LOCAL_RAW_INPUTS) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


# ---------------------------------------------------------------------------
# 1~8：PDF 全链路
# ---------------------------------------------------------------------------
class TestPdfEndToEnd:
    def test_01_upload_pdf_and_query_task_status(self, live):
        from app.tests import pdf_test_fixtures as fx

        fx.build_rich_text_pdf(_raw("中国建筑史.pdf"))
        task = _upload(live, _raw("中国建筑史.pdf"))
        assert task["status"] == "success", task
        assert task["inserted_chunks"] > 1
        assert "parse_complete" not in task  # 完整解析的文档不携带不完整标记
        live.evidence["upload_task"] = task

    def test_02_txt_and_markdown_outputs(self, live):
        txt = Path(LOCAL_CORPUS_TXT) / "pdf_中国建筑史.txt"
        md = Path(LOCAL_CORPUS_MD) / "pdf_中国建筑史.md"
        assert txt.is_file() and md.is_file()
        txt_text, md_text = txt.read_text(encoding="utf-8"), md.read_text(encoding="utf-8")
        assert [int(n) for n in re.findall(r"===== 第 (\d+) 页 =====", txt_text)] == [1, 2, 3, 4]
        assert [int(n) for n in re.findall(r"<!-- page: (\d+) -->", md_text)] == [1, 2, 3, 4]
        from app.tests import pdf_test_fixtures as fx

        for sentence in fx.PAGE_TEXTS.values():
            assert sentence in txt_text and sentence in md_text
        live.evidence["txt_head"] = txt_text[:260]
        live.evidence["md_head"] = md_text[:260]

    def test_03_ingestion_document_structure(self, live):
        doc = live.pipeline.ingest_file(_raw("中国建筑史.pdf"))
        assert doc.source_id == "pdf_中国建筑史" and doc.source_type == "pdf"
        assert doc.metadata["page_count"] == doc.metadata["parsed_page_count"] == 4
        assert doc.metadata["parse_complete"] is True and doc.metadata["ocr_used"] is False
        assert doc.media_assets == []
        live.evidence["document"] = doc.model_dump()

    def test_04_parent_and_child_chunks(self, live):
        doc = live.pipeline.ingest_file(_raw("中国建筑史.pdf"))
        parent, children = live.rag.splitter.split_ingestion_document(doc)
        assert parent.metadata["is_parent"] is True and len(children) >= 4
        assert all(c.metadata["page_start"] and c.metadata["page_end"] for c in children)
        assert all("<!--" not in c.page_content for c in children)
        live.evidence["parent_chunk"] = parent.model_dump()
        live.evidence["child_chunk"] = children[1].model_dump()
        live.evidence["chunk_page_ranges"] = [(c.metadata["page_start"], c.metadata["page_end"]) for c in children]

    def test_05_vector_store_records_carry_pages(self, live):
        records = live.scroll("pdf_中国建筑史")
        assert records, "向量库中未找到 PDF 文档的切片"
        for payload in records:
            meta = payload["metadata"]
            assert isinstance(meta["page_start"], int) and isinstance(meta["page_end"], int)
            assert meta["asset_type"] == "pdf" and meta["asset_title"] == "中国建筑史"
            assert 1 <= meta["page_start"] <= meta["page_end"] <= 4
        live.evidence["sources"] = live.evidence.get("sources", []) + ["pdf_中国建筑史"]
        live.evidence["vector_record"] = next(p for p in records if p["metadata"].get("is_parent") is False)

    def test_06_retrieval_returns_real_page_numbers(self, live):
        """佛光寺大殿只出现在第 2 页：命中它的切片页码必须来自解析元数据并覆盖第 2 页"""
        from app.tests import pdf_test_fixtures as fx

        results = live.rag.vector_manager.similarity_search_with_score("梁思成在哪里发现了佛光寺大殿？", k=6)
        hits = [(doc, score) for doc, score in results if fx.PAGE_TEXTS[2] in doc.page_content]
        assert hits, "检索未命中包含答案的切片"
        doc, score = hits[0]
        assert doc.metadata["source"] == "pdf_中国建筑史"
        assert doc.metadata["page_start"] <= 2 <= doc.metadata["page_end"]
        live.evidence["retrieval"] = {
            "query": "梁思成在哪里发现了佛光寺大殿？",
            "score": round(score, 4),
            "page_start": doc.metadata["page_start"],
            "page_end": doc.metadata["page_end"],
            "content": doc.page_content[:80],
        }

    def test_07_agent_tool_output_contains_page_label(self, live):
        from app.tools.podcast_rag_tool import search_podcast_knowledge_base

        output = search_podcast_knowledge_base.invoke({"query": "梁思成在哪里发现了佛光寺大殿？"})
        assert "《中国建筑史》 (pdf)" in output
        label = re.search(r"📄 页码: 第 [\d-]+ 页", output)
        assert label and 2 in _cited_pages(label.group(0))
        live.evidence["tool_output_head"] = output[:200]

    def test_08_answer_cites_real_pages(self, live):
        import asyncio

        from app.rag.service import PodcastRAGService

        service = PodcastRAGService()
        answer = asyncio.run(_gather(service, "梁思成先生在哪里发现了佛光寺大殿？请标注页码。"))
        assert "<answer>" in answer and "佛光寺" in answer
        cited = _cited_pages(answer)
        assert cited and set(cited) <= {1, 2, 3, 4}, f"答案引用了不存在的页码: {answer}"
        assert 2 in cited, f"答案未标注真实来源页码: {answer}"
        live.evidence["answer"] = answer[:400]


async def _gather(service, query: str) -> str:
    return "".join([chunk async for chunk in service.query_stream(query)])


# ---------------------------------------------------------------------------
# 9：重复上传 / 失败重试 / 解析不完整 / 同名不同内容
# ---------------------------------------------------------------------------
class TestUploadEdgeCases:
    def test_09_duplicate_upload_is_idempotent(self, live):
        before = len(live.scroll("pdf_中国建筑史"))
        task = _upload(live, _raw("中国建筑史.pdf"))
        assert task["status"] == "success"
        assert len(live.scroll("pdf_中国建筑史")) == before, "重复上传导致切片重复或丢失"

    def test_10_failed_then_retry_succeeds(self, live):
        from app.tests import pdf_test_fixtures as fx

        fx.build_scanned_pdf(_raw("扫描件.pdf"))
        task = _upload(live, _raw("扫描件.pdf"))
        assert task["status"] == "failed" and "OCR" in task["message"]
        assert not (Path(LOCAL_CORPUS_MD) / "pdf_扫描件.md").exists()
        live.evidence["failed_task"] = task

        fx.build_rich_text_pdf(_raw("扫描件.pdf"))  # 换成有效 PDF 后重试
        task = _upload(live, _raw("扫描件.pdf"))
        assert task["status"] == "success"
        live.evidence["sources"] = live.evidence.get("sources", []) + ["pdf_扫描件"]

    def test_11_incomplete_parse_is_reported_not_hidden(self, live):
        from app.tests import pdf_test_fixtures as fx

        fx.build_mixed_pdf(_raw("图文混排.pdf"))
        task = _upload(live, _raw("图文混排.pdf"))
        assert task["status"] == "success" and task["inserted_chunks"] > 0
        assert task["parse_complete"] is False and task["failed_pages"] == [2]
        assert "解析不完整" in task["message"] and "第 2 页" in task["message"]
        live.evidence["incomplete_task"] = task
        live.evidence["sources"] = live.evidence.get("sources", []) + ["pdf_图文混排"]

    def test_12_corrupted_pdf_reports_clear_reason(self, live):
        from app.tests import pdf_test_fixtures as fx

        fx.build_corrupted_pdf(_raw("损坏.pdf"))
        task = _upload(live, _raw("损坏.pdf"))
        assert task["status"] == "failed" and "解析失败" in task["message"] and "损坏" in task["message"]

    def test_13_same_name_different_content_coexists_in_vector_store(self, live):
        from qdrant_client.http import models

        from app.tests import pdf_test_fixtures as fx

        name = "营造法式.pdf"
        stable_id = "pdf_营造法式"

        fx.build_text_pdf(_raw(name), [[fx.PAGE_TEXTS[3]]])
        assert _upload(live, _raw(name))["status"] == "success"
        stable_before = sorted(p["page_content"] for p in live.scroll(stable_id))
        assert stable_before

        # 同名但内容不同的新文件：进入带内容哈希后缀的独立 source_id，原文档切片不受影响
        fx.build_text_pdf(_raw(name), [[fx.PAGE_TEXTS[1]]])
        assert _upload(live, _raw(name))["status"] == "success"

        points, _ = live.qdrant.scroll(
            collection_name=QDRANT_PODCAST_COLLECTION,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="metadata.asset_title", match=models.MatchValue(value="营造法式"))]),
            limit=500, with_payload=True,
        )
        sources = {p.payload["metadata"]["source"] for p in points}
        hashed_ids = [src for src in sources if src.startswith(stable_id + "_")]
        assert len(hashed_ids) == 1 and stable_id in sources

        assert sorted(p["page_content"] for p in live.scroll(stable_id)) == stable_before, "原文档切片被误删"
        hashed_records = live.scroll(hashed_ids[0])
        assert any(fx.PAGE_TEXTS[1] in p["page_content"] for p in hashed_records)
        assert all(p["metadata"]["page_start"] == 1 for p in hashed_records if not p["metadata"].get("is_parent"))

        # 反向：重新上传原文件 (稳定命名) 并入库，带哈希后缀的另一份文档切片也不得被级联误删
        fx.build_text_pdf(_raw(name), [[fx.PAGE_TEXTS[3]]])
        assert _upload(live, _raw(name))["status"] == "success"
        assert len(live.scroll(hashed_ids[0])) == len(hashed_records), "重新上传原文件时误删了同名另一份文档"
        assert sorted(p["page_content"] for p in live.scroll(stable_id)) == stable_before
        live.evidence["sources"] = live.evidence.get("sources", []) + sorted(sources)


# ---------------------------------------------------------------------------
# 14：EPUB 回归 (真实 LLM 排版 + 导读 + 向量入库 + 检索)
# ---------------------------------------------------------------------------
def _build_epub(path: Path) -> Path:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("seaecho-regression-book")
    book.set_title("中国建筑史话")
    book.set_language("zh-CN")
    book.add_author("测试作者")
    chapters = []
    for index, (title, body) in enumerate([
        ("第一章 木构架", "中国古代建筑以木构架为主要承重结构，斗拱是最关键的力学构件。" * 3),
        ("第二章 佛光寺", "梁思成先生在山西五台山发现了建于唐代的佛光寺大殿。" * 3),
    ], start=1):
        chapter = epub.EpubHtml(title=title, file_name=f"chap_{index:02d}.xhtml", lang="zh-CN")
        chapter.content = f"<h1>{title}</h1><p>{body}</p>"
        book.add_item(chapter)
        chapters.append(chapter)
    book.toc = chapters
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapters]
    epub.write_epub(str(path), book)
    return path


class TestEpubRegression:
    def test_14_epub_upload_split_and_retrieve_unchanged(self, live):
        _build_epub(_raw("中国建筑史话.epub"))
        task = _upload(live, _raw("中国建筑史话.epub"))
        assert task["status"] == "success", task

        doc = live.pipeline.ingest_file(_raw("中国建筑史话.epub"))
        assert doc.source_id == "epub_中国建筑史话" and doc.source_type == "epub"
        assert "全书知见重构与导读大纲" in doc.raw_text
        assert (Path(LOCAL_CORPUS_MD) / "book_中国建筑史话.md").is_file()
        assert not (Path(LOCAL_CORPUS_MD) / "pdf_中国建筑史话.md").exists()

        parent, children = live.rag.splitter.split_ingestion_document(doc)
        assert parent.metadata["asset_type"] == "book" and "page_start" not in parent.metadata
        assert all("page_start" not in c.metadata for c in children)

        # 同一主题的 PDF 也在库中，故放宽召回数量后检查 EPUB 切片仍可被检索且元数据形态不变
        results = live.rag.vector_manager.similarity_search_with_score("斗拱在古建筑中起什么作用？", k=30)
        book_hits = [d for d, _ in results if d.metadata.get("asset_type") == "book"]
        assert book_hits, "EPUB 内容未能被检索到"
        assert any(d.metadata["source"] == "epub_中国建筑史话" for d in book_hits)
        assert all("page_start" not in d.metadata for d in book_hits)
        live.evidence["sources"] = live.evidence.get("sources", []) + ["epub_中国建筑史话"]


# ---------------------------------------------------------------------------
# 15：真实业务 PDF (可选)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not os.getenv(REAL_PDF_ENV), reason=f"未设置 {REAL_PDF_ENV}，跳过真实业务 PDF 用例")
def test_15_real_business_pdf(live):
    from app.tests import pdf_test_fixtures as fx  # noqa: F401  (保持导入路径一致)

    real = Path(os.environ[REAL_PDF_ENV])
    assert real.is_file(), f"真实 PDF 不存在: {real}"
    shutil.copyfile(real, _raw(real.name))
    task = _upload(live, _raw(real.name))
    assert task["status"] == "success", task
    meta = live.pipeline.ingest_file(_raw(real.name)).metadata
    assert meta["page_count"] > 0 and meta["parsed_page_count"] > 0
    live.evidence["real_pdf"] = {"file": real.name, "task": task, **{
        k: meta[k] for k in ("page_count", "parsed_page_count", "failed_pages", "blank_pages", "total_chars", "parse_complete")}}
    live.evidence["sources"] = live.evidence.get("sources", []) + [f"pdf_{Path(real.name).stem}"]


# ---------------------------------------------------------------------------
# 证据落盘：供实施报告引用 (仅在集成测试真实跑通后生成)
# ---------------------------------------------------------------------------
def test_99_write_evidence(live):
    out_dir = Path(os.getenv("SEA_ECHO_TEST_EVIDENCE_DIR", Path(LOCAL_CORPUS_MD).parent / "test_evidence"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pdf_integration_evidence.json").write_text(
        json.dumps(live.evidence, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
