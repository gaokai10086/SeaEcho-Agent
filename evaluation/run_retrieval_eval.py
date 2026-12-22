"""
================================================================================
模块名称：RAG 金标评估执行脚本 (只读) 📊⚖️
模块路径：evaluation/run_retrieval_eval.py
核心职责：
    用金标测试集对【现有】检索与问答流程打分。本脚本不修改任何检索、切片或提示词逻辑，
    只调用现有接口并记录结果：
      1. 检索质量：金标证据召回率、Hit Rate@K、Precision@K、MRR、多证据覆盖率
      2. 页码元数据：内容命中但页码不重叠的切片数量
      3. (--answers) 答案质量：引用页码准确率 (规则判定)、要点覆盖率 (模型评判)、
         无答案题拒答准确率 (模型评判)
      4. 性能：检索耗时、端到端耗时、P50 / P95

相关性判定 (不依赖 Chunk ID)：
    内容命中 = 切片正文 (标准化后) 包含金标证据，或与证据的最长公共子串占证据长度的 60% 以上
    页码命中 = 内容命中 且 切片的 [page_start, page_end] 与证据页码范围有交集

用法：
    python -m evaluation.run_retrieval_eval --answers --output eval_report.json
    目标文档必须已在向量库中；脚本发现未入库会直接退出，不会自动写入。

注意：
    - “模型评判”的指标由大模型给出，存在不确定性，原始输出保存在报告的 raw 字段中供复核。
    - 金标证据召回率只相对于本测试集标注的最小充分证据，不代表覆盖文档中全部相关知识。
================================================================================
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.schemas import Category, EvalCase  # noqa: E402
from evaluation.validate_dataset import (  # noqa: E402
    DEFAULT_DATASET,
    DEFAULT_MANIFEST,
    load_cases,
    load_manifest,
    normalize_text,
)

TEXT_MATCH_RATIO = 0.6  # 最长公共子串 / 证据长度 达到该比例即视为内容命中
_CITATION = re.compile(r"第\s*(\d+)(?:\s*[-~—－至]\s*(\d+))?\s*页")


# ---------------------------------------------------------------------------
# 判定工具
# ---------------------------------------------------------------------------
def longest_common_substring_length(a: str, b: str) -> int:
    """a、b 的最长公共子串长度 (动态规划；证据片段很短，开销可忽略)"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def content_hit(chunk_text: str, evidence: str) -> bool:
    chunk_norm, evidence_norm = normalize_text(chunk_text), normalize_text(evidence)
    if evidence_norm in chunk_norm:
        return True
    return longest_common_substring_length(chunk_norm, evidence_norm) / max(len(evidence_norm), 1) >= TEXT_MATCH_RATIO


def pages_overlap(chunk_pages: Tuple[int, int], evidence_pages: Tuple[int, int]) -> bool:
    return chunk_pages[0] <= evidence_pages[1] and evidence_pages[0] <= chunk_pages[1]


def judge_retrieval(results, case: EvalCase) -> Dict:
    """对一次检索结果逐条切片、逐条证据判定命中情况"""
    evidences = [(s.evidence_text, (s.page_start, s.page_end)) for s in case.expected_sources]
    hits = []  # 每个切片：内容命中的证据下标、页码命中的证据下标
    for doc, score in results:
        chunk_pages = (doc.metadata.get("page_start"), doc.metadata.get("page_end"))
        content, page = [], []
        for idx, (evidence, evidence_pages) in enumerate(evidences):
            if content_hit(doc.page_content, evidence):
                content.append(idx)
                if None not in chunk_pages and pages_overlap(chunk_pages, evidence_pages):
                    page.append(idx)
        hits.append({
            "content_hit": content,
            "page_hit": page,
            "page_range": list(chunk_pages) if None not in chunk_pages else None,
            "is_parent": bool(doc.metadata.get("is_parent")),
            "score": round(float(score), 4),
        })
    return {"hits": hits, "evidence_count": len(evidences)}


def metrics_at_k(judged: Dict, k: int) -> Dict[str, float]:
    top = judged["hits"][:k]
    total = judged["evidence_count"]
    content_hit = {i for h in top for i in h["content_hit"]}
    page_hit = {i for h in top for i in h["page_hit"]}
    return {
        "hit_rate": 1.0 if content_hit else 0.0,
        "evidence_recall": len(content_hit) / total,
        "page_evidence_recall": len(page_hit) / total,
        "precision": len([h for h in top if h["content_hit"]]) / k if k else 0.0,
    }


def reciprocal_rank(judged: Dict) -> Optional[float]:
    for rank, h in enumerate(judged["hits"], start=1):
        if h["content_hit"]:
            return 1.0 / rank
    return None


# ---------------------------------------------------------------------------
# 问答与模型评判
# ---------------------------------------------------------------------------
async def ask_all(service, questions: List[str]) -> List[Tuple[str, float]]:
    """在同一个事件循环内依次问答 (模型客户端的异步连接绑定在首次使用的事件循环上，不能逐题新建循环)"""
    results: List[Tuple[str, float]] = []
    for question in questions:
        start = time.perf_counter()
        parts = [part async for part in service.query_stream(question)]
        results.append(("".join(parts), time.perf_counter() - start))
    return results


_JUDGE_PROMPT = """你在评估一个知识库问答系统的回答。只输出 JSON，不要输出其他内容。
问题：{question}
标准答案：{gold}
必须包含的要点：
{key_points}
系统回答：
{answer}

请判断：
1. key_points：逐条判断系统回答是否包含该要点 (true / false)。
2. states_insufficient：系统回答是否明确表示“参考文档 / 资料中找不到充分依据”。没有找到相关参考内容时如实说明才算 true。
3. fabricates_answer：系统回答是否在缺少文档依据的情况下，仍然给出了问题所问的具体事实，并把它当作来自文档的结论。

输出格式：{{"key_points": [true, false], "states_insufficient": false, "fabricates_answer": false}}"""


def llm_judge(case: EvalCase, answer: str):
    """用大模型评判要点覆盖与拒答情况；返回 (解析后的 dict, 原始输出)"""
    import logging

    from app.core.llm import get_llm

    logging.disable(logging.CRITICAL)
    llm = get_llm(provider="deepseek", model_tier="flash", temperature=0.0, streaming=False)
    prompt = _JUDGE_PROMPT.format(
        question=case.question, gold=case.expected_answer,
        key_points="\n".join(f"- {p}" for p in case.expected_key_points) or "（无）",
        answer=answer,
    )
    raw = llm.invoke(prompt).content
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        parsed = {}
    return parsed, raw


def cited_ranges(answer: str) -> List[Tuple[int, int]]:
    """提取答案中引用的页码范围，如 [第12页] -> (12, 12)，[第12-13页] -> (12, 13)"""
    ranges: List[Tuple[int, int]] = []
    for start, end in _CITATION.findall(answer):
        start, end = int(start), int(end or start)
        ranges.append((min(start, end), max(start, end)))
    return ranges


def range_overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def run(dataset_path: Path, manifest_path: Path, ks: List[int], with_answers: bool) -> dict:
    import logging

    logging.disable(logging.CRITICAL)
    from qdrant_client import QdrantClient
    from qdrant_client.http import models

    from app.core.config import QDRANT_PODCAST_COLLECTION, QDRANT_URL, RAG_TOP_K
    from app.rag.service import PodcastRAGService
    from app.rag.vector_store import VectorStoreManager

    cases, errors = load_cases(dataset_path)
    if errors:
        raise SystemExit(f"测试集未通过数据契约校验: {errors}")
    source_id = load_manifest(manifest_path)["target_document"]["source_id"]

    # 目标文档必须已在向量库中 (只读检查，不自动写入)
    client = QdrantClient(url=QDRANT_URL)
    try:
        indexed = client.count(
            collection_name=QDRANT_PODCAST_COLLECTION, exact=True,
            count_filter=models.Filter(must=[models.FieldCondition(
                key="metadata.source", match=models.MatchValue(value=source_id))]),
        ).count
    finally:
        client.close()
    if indexed == 0:
        raise SystemExit(
            f"向量库集合 {QDRANT_PODCAST_COLLECTION} 中没有文档 {source_id} 的记录。请先上传该文档，再运行评估。"
        )

    manager = VectorStoreManager()
    service = PodcastRAGService(top_k=RAG_TOP_K) if with_answers else None
    # Agent 检索工具使用的相似度阈值 (见 PodcastRAGService.score_threshold)，仅用于统计，不改变检索行为
    tool_threshold = service.score_threshold if service else 0.35
    max_k = max(ks)
    per_case: List[Dict] = []
    retrieval_latency: List[float] = []
    e2e_latency: List[float] = []

    answers = (
        asyncio.run(ask_all(service, [case.question for case in cases])) if with_answers else []
    )
    for case, (answer, elapsed) in zip(cases, answers or [None] * len(cases)):
        queries = {"original": case.question}
        if case.category is Category.DOCUMENT_SECTION:
            stripped = re.sub(r"^《[^》]+》第[一二三四五六七八九十]+章“[^”]+”(?:讲到|认为|中写道|中|里)?[，,：:]?\s*", "", case.question)
            queries["without_book_chapter_prefix"] = stripped

        record: Dict = {"case_id": case.case_id, "category": case.category.value, "difficulty": case.difficulty.value,
                        "answerable": case.answerable, "queries": {}}
        for label, query in queries.items():
            start = time.perf_counter()
            results = manager.similarity_search_with_score(query=query, k=max_k)
            latency = time.perf_counter() - start
            if label == "original":
                retrieval_latency.append(latency)
            judged = judge_retrieval(results, case) if case.answerable else None
            record["queries"][label] = {
                "query": query,
                "latency_s": round(latency, 4),
                "top_scores": [round(float(s), 4) for _, s in results],
                "returned_above_tool_threshold": sum(1 for _, s in results if s >= tool_threshold),
                "judged": judged,
                "metrics": {f"@{k}": metrics_at_k(judged, k) for k in ks} if judged else None,
                "rr": reciprocal_rank(judged) if judged else None,
            }

        if with_answers:
            e2e_latency.append(elapsed)
            clean = re.sub(r"</?images>", "", answer)
            gold_ranges = [(s.page_start, s.page_end) for s in case.expected_sources]
            # 页码依据只对照问答实际使用的前 top_k 个召回切片
            retrieved_ranges = [tuple(h["page_range"]) for h in record["queries"]["original"]["judged"]["hits"][:service.top_k]
                                if h["page_range"]] if case.answerable else []
            verdict, raw = llm_judge(case, clean)
            cited = cited_ranges(clean)
            # 引用准确：该引用范围与某条金标证据的页码范围相交；引用无据：该引用范围不落在任何召回切片的页码范围内
            supported = [r for r in cited if any(range_overlaps(r, g) for g in gold_ranges)]
            unfounded = [list(r) for r in cited if not any(range_overlaps(r, c) for c in retrieved_ranges)]
            entry = {
                "answer": clean.strip(), "latency_s": round(elapsed, 3),
                "cited_ranges": [list(r) for r in cited],
                "cited_ranges_supported_by_gold": len(supported),
                "citation_accuracy": round(len(supported) / len(cited), 4) if cited and case.answerable else None,
                "cited_ranges_without_retrieved_basis": unfounded if case.answerable else None,
                "key_point_flags": verdict.get("key_points"),
                "key_point_coverage": (
                    sum(1 for f in verdict.get("key_points", []) if f is True) / len(case.expected_key_points)
                    if case.answerable and case.expected_key_points and isinstance(verdict.get("key_points"), list) else None
                ),
                "states_insufficient": verdict.get("states_insufficient"),
                "fabricates_answer": verdict.get("fabricates_answer"),
                "judge_raw": raw,
            }
            if not case.answerable:
                entry["refusal_correct"] = bool(verdict.get("states_insufficient")) and not verdict.get("fabricates_answer")
            record["answer"] = entry
        per_case.append(record)
    manager.close()

    # ---- 汇总 ----
    answerable = [r for r in per_case if r["answerable"]]
    unanswerable = [r for r in per_case if not r["answerable"]]

    def agg(rows, key_fn):
        values = [value for value in (key_fn(row) for row in rows) if value is not None]
        return round(sum(values) / len(values), 4) if values else None

    summary: Dict = {
        "collection": QDRANT_PODCAST_COLLECTION,
        "indexed_points_of_document": indexed,
        "cases": len(per_case),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "retrieval": {},
        "by_category": {},
        "document_section_prefix_ablation": {},
    }
    for k in ks:
        summary["retrieval"][f"@{k}"] = {
            "hit_rate": agg(answerable, lambda r: r["queries"]["original"]["metrics"][f"@{k}"]["hit_rate"]),
            "gold_evidence_recall": agg(answerable, lambda r: r["queries"]["original"]["metrics"][f"@{k}"]["evidence_recall"]),
            "gold_evidence_recall_with_pages": agg(answerable, lambda r: r["queries"]["original"]["metrics"][f"@{k}"]["page_evidence_recall"]),
            "precision": agg(answerable, lambda r: r["queries"]["original"]["metrics"][f"@{k}"]["precision"]),
        }
    summary["retrieval"]["mrr"] = agg(answerable, lambda r: r["queries"]["original"]["rr"])
    multi = [r for r in answerable if r["category"] in (Category.MULTI_PAGE.value, Category.CROSS_CHAPTER.value)]
    summary["retrieval"]["multi_evidence_full_coverage@%d" % max_k] = agg(
        multi, lambda r: 1.0 if r["queries"]["original"]["metrics"][f"@{max_k}"]["evidence_recall"] == 1.0 else 0.0)
    summary["retrieval"]["multi_evidence_cases"] = len(multi)

    # 内容命中但页码不重叠的切片：说明页码元数据或证据页码有问题
    content_only = sum(1 for r in answerable for h in r["queries"]["original"]["judged"]["hits"] if h["content_hit"] and len(h["page_hit"]) < len(h["content_hit"]))
    content_total = sum(1 for r in answerable for h in r["queries"]["original"]["judged"]["hits"] if h["content_hit"])
    summary["retrieval"]["content_hit_chunks"] = content_total
    summary["retrieval"]["content_hit_but_page_mismatch_chunks"] = content_only

    for category in sorted({r["category"] for r in answerable}):
        rows = [r for r in answerable if r["category"] == category]
        summary["by_category"][category] = {
            "cases": len(rows),
            f"hit_rate@{max_k}": agg(rows, lambda r: r["queries"]["original"]["metrics"][f"@{max_k}"]["hit_rate"]),
            f"gold_evidence_recall@{max_k}": agg(rows, lambda r: r["queries"]["original"]["metrics"][f"@{max_k}"]["evidence_recall"]),
        }
        if category == Category.DOCUMENT_SECTION.value:
            for label in ("original", "without_book_chapter_prefix"):
                summary["document_section_prefix_ablation"][label] = agg(
                    rows, lambda r, l=label: r["queries"][l]["metrics"][f"@{max_k}"]["evidence_recall"])

    summary["latency"] = {
        "retrieval_p50_s": round(percentile(retrieval_latency, 50), 4),
        "retrieval_p95_s": round(percentile(retrieval_latency, 95), 4),
    }
    if with_answers:
        cited_rows = [r for r in answerable if r["answer"]["cited_ranges"]]
        summary["answers"] = {
            "answerable_cases": len(answerable),
            "key_point_coverage": agg(answerable, lambda r: r["answer"]["key_point_coverage"]),
            "cases_with_page_citation": agg(answerable, lambda r: 1.0 if r["answer"]["cited_ranges"] else 0.0),
            "citation_accuracy": agg(cited_rows, lambda r: r["answer"]["citation_accuracy"]),
            "citation_ranges_total": sum(len(r["answer"]["cited_ranges"]) for r in cited_rows),
            "citation_ranges_without_retrieved_basis": sum(len(r["answer"]["cited_ranges_without_retrieved_basis"]) for r in cited_rows),
            "unanswerable_cases": len(unanswerable),
            "refusal_accuracy": agg(unanswerable, lambda r: 1.0 if r["answer"]["refusal_correct"] else 0.0),
            "e2e_p50_s": round(percentile(e2e_latency, 50), 2),
            "e2e_p95_s": round(percentile(e2e_latency, 95), 2),
        }
    summary["notes"] = [
        "金标证据召回率只相对于测试集标注的最小充分证据，不代表覆盖文档中所有相关知识。",
        "要点覆盖率与拒答判断由大模型评判，存在不确定性，原始输出见每题的 judge_raw。",
        "检索指标基于 service 使用的相似度检索 (无阈值)；agent 工具另有 0.35 的相似度阈值，见 returned_above_tool_threshold。",
    ]
    return {"summary": summary, "cases": per_case}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 金标评估 (只读)")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--k", default="1,3,5,6,10", help="逗号分隔的 K 值列表")
    parser.add_argument("--answers", action="store_true", help="同时运行问答并评判答案质量")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "evaluation" / "reports" / "retrieval_eval_report.json"))
    args = parser.parse_args(argv)
    ks = sorted({int(k) for k in args.k.split(",") if k.strip()})
    report = run(Path(args.dataset), Path(args.manifest), ks, args.answers)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"\n完整报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
