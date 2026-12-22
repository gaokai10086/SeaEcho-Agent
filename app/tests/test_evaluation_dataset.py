"""
================================================================================
模块名称：RAG 金标评估测试集模块测试 🧪⚖️
模块路径：app/tests/test_evaluation_dataset.py
核心目标：
    1. 数据契约 (schemas.py) 的跨字段约束
    2. 校验脚本 (validate_dataset.py) 能发现被篡改的证据，且运行过程只读
    3. 真实测试集 + 原始 PDF 的完整校验通过
    4. 无答案题在整本书中确实缺少依据

说明：涉及原始 PDF 的用例需要通过环境变量 SEA_ECHO_EVAL_PDF 指定 PDF 路径，未设置时跳过。
================================================================================
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import validate_dataset as vd  # noqa: E402
from evaluation.schemas import Category, EvalCase, ExpectedSource  # noqa: E402

PDF_PATH = Path(os.environ["SEA_ECHO_EVAL_PDF"]) if os.getenv("SEA_ECHO_EVAL_PDF") else None
requires_pdf = pytest.mark.skipif(PDF_PATH is None or not PDF_PATH.is_file(), reason="未设置 SEA_ECHO_EVAL_PDF，跳过需要原始 PDF 的用例")


def _source(**overrides) -> dict:
    base = {
        "source_id": "pdf_x", "source_type": "pdf", "title": "x", "chapter": "第一章", "section": "第一节",
        "page_start": 3, "page_end": 3, "evidence_text": "这是一段足够长的原文证据文本内容。",
    }
    base.update(overrides)
    return base


def _case(**overrides) -> dict:
    base = {
        "case_id": "PDF_001", "dataset_version": "1.0.0", "category": "exact_keyword_retrieval",
        "difficulty": "easy", "question": "测试问题？", "answerable": True, "expected_answer": "测试答案",
        "expected_key_points": ["要点"], "expected_sources": [_source()], "tags": [], "review_status": "pending",
    }
    base.update(overrides)
    return base


class TestSchemas:
    def test_valid_case(self):
        assert EvalCase.model_validate(_case()).case_id == "PDF_001"

    def test_case_id_format(self):
        with pytest.raises(ValueError, match="case_id"):
            EvalCase.model_validate(_case(case_id="PDF-1"))

    def test_page_order(self):
        with pytest.raises(ValueError, match="page_start"):
            ExpectedSource.model_validate(_source(page_start=9, page_end=3))

    def test_unanswerable_must_not_carry_sources(self):
        with pytest.raises(ValueError, match="不得包含金标来源"):
            EvalCase.model_validate(_case(answerable=False, category="unanswerable"))

    def test_unanswerable_must_not_carry_key_points(self):
        with pytest.raises(ValueError, match="不得包含关键事实"):
            EvalCase.model_validate(_case(answerable=False, category="unanswerable", expected_sources=[], expected_key_points=["要点"]))

    def test_unanswerable_requires_matching_category(self):
        with pytest.raises(ValueError, match="category"):
            EvalCase.model_validate(_case(answerable=False, expected_sources=[], expected_key_points=[]))

    def test_answerable_requires_evidence(self):
        with pytest.raises(ValueError, match="至少包含一条金标来源"):
            EvalCase.model_validate(_case(expected_sources=[]))

    def test_multi_page_requires_two_contributing_sources_on_distinct_pages(self):
        sources = [_source(contribution="甲"), _source(contribution="乙")]
        with pytest.raises(ValueError, match="不同页码"):
            EvalCase.model_validate(_case(category="multi_page_retrieval", expected_sources=sources))
        sources[1]["page_start"] = sources[1]["page_end"] = 5
        assert EvalCase.model_validate(_case(category="multi_page_retrieval", expected_sources=sources))

    def test_cross_chapter_requires_two_chapters(self):
        sources = [_source(chapter="第一章", contribution="甲"), _source(chapter="第一章", page_start=5, page_end=5, contribution="乙")]
        with pytest.raises(ValueError, match="不同章节"):
            EvalCase.model_validate(_case(category="cross_chapter_synthesis", expected_sources=sources))

    def test_review_status_defaults_to_pending(self):
        assert EvalCase.model_validate(_case()).review_status.value == "pending"


class TestValidatorUnit:
    def test_normalization_only_touches_layout_characters(self):
        assert vd.normalize_text("藏经洞就是位于莫高窟第16窟甬道\n北壁的第17窟。") == "藏经洞就是位于莫高窟第16窟甬道北壁的第17窟。"
        assert vd.normalize_text("“敦煌学”") == vd.normalize_text("\"敦煌学\"")

    def test_normalization_does_not_forgive_wrong_characters(self):
        assert vd.normalize_text("段先生在农村劳动") != vd.normalize_text("他在农村劳动")

    def test_similar_questions_detected(self):
        cases = [EvalCase.model_validate(_case()), EvalCase.model_validate(_case(case_id="PDF_002", question="测试问题？"))]
        assert vd.check_similar_questions(cases).status == "failed"

    def test_category_quota_checked(self):
        cases = [EvalCase.model_validate(_case(case_id=f"PDF_{i:03d}")) for i in range(1, 21)]
        assert vd.check_category_quota(cases).status == "failed"

    def test_placeholder_detected(self):
        case = EvalCase.model_validate(_case(expected_answer="此处填写标准答案"))
        assert vd.check_placeholder([case]).status == "failed"

    def test_fingerprint_required(self):
        assert vd.check_fingerprint({"target_document": {}}, None).status == "failed"


@requires_pdf
class TestValidatorWithRealDataset:
    def test_real_dataset_passes_every_check(self):
        results, summary = vd.run(vd.DEFAULT_DATASET, vd.DEFAULT_MANIFEST, str(PDF_PATH))
        failed = [r for r in results if r.status == "failed"]
        assert not failed, [(r.code, r.details) for r in failed]
        assert not [r for r in results if r.status == "skipped"]
        assert summary["total"] == 20 and summary["evidence_count"] >= 20
        assert summary["review_status_counts"] == {"pending": 20}

    def test_tampered_evidence_is_rejected(self, tmp_path: Path):
        lines = vd.DEFAULT_DATASET.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        record["expected_sources"][0]["evidence_text"] = record["expected_sources"][0]["evidence_text"] + "这是一句原文里不存在的篡改内容"
        tampered = tmp_path / "tampered.jsonl"
        tampered.write_text("\n".join([json.dumps(record, ensure_ascii=False)] + lines[1:]) + "\n", encoding="utf-8")
        results, _ = vd.run(tampered, vd.DEFAULT_MANIFEST, str(PDF_PATH))
        evidence_check = next(r for r in results if r.code == "C09")
        assert evidence_check.status == "failed" and record["case_id"] in evidence_check.details

    def test_wrong_page_number_is_rejected(self, tmp_path: Path):
        lines = vd.DEFAULT_DATASET.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        for source in record["expected_sources"]:
            source["page_start"] = source["page_end"] = source["page_start"] + 200
        misplaced = tmp_path / "misplaced.jsonl"
        misplaced.write_text("\n".join([json.dumps(record, ensure_ascii=False)] + lines[1:]) + "\n", encoding="utf-8")
        results, _ = vd.run(misplaced, vd.DEFAULT_MANIFEST, str(PDF_PATH))
        evidence_check = next(r for r in results if r.code == "C09")
        assert evidence_check.status == "failed"

    def test_validator_is_read_only(self):
        before = hashlib.sha256(vd.DEFAULT_DATASET.read_bytes()).hexdigest()
        vd.run(vd.DEFAULT_DATASET, vd.DEFAULT_MANIFEST, str(PDF_PATH))
        assert hashlib.sha256(vd.DEFAULT_DATASET.read_bytes()).hexdigest() == before

    def test_missing_pdf_is_reported_as_unverified_not_passed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("SEA_ECHO_EVAL_PDF", raising=False)
        monkeypatch.setattr(vd, "resolve_pdf", lambda *a, **k: None)
        results, _ = vd.run(vd.DEFAULT_DATASET, vd.DEFAULT_MANIFEST, None)
        statuses = {r.code: r.status for r in results}
        assert statuses["C09"] == "skipped" and statuses["C13"] == "skipped"

    def test_unanswerable_questions_lack_support_in_whole_book(self):
        """无答案题的核对：整本书 (含年表、后记、注释) 中不存在足以支持答案的关键词"""
        from app.ingestion.pdf.parsers.pymupdf_parser import extract_pages

        result = extract_pages(PDF_PATH)
        whole_book = vd.normalize_text("".join(p.text for p in result.pages))
        assert whole_book  # 文本提取成功
        for term in ("青金石", "罚款", "处罚"):
            assert term not in whole_book, f"书中出现了“{term}”，无答案题需要重新人工确认"

    def test_gold_questions_are_not_inside_the_book_verbatim(self):
        """独立性佐证：题目是重新表述的问题，而不是从书中原样摘出的句子"""
        from app.ingestion.pdf.parsers.pymupdf_parser import extract_pages

        whole_book = vd.normalize_text("".join(p.text for p in extract_pages(PDF_PATH).pages))
        cases, _ = vd.load_cases(vd.DEFAULT_DATASET)
        copied = [c.case_id for c in cases if vd.normalize_text(c.question) in whole_book]
        assert copied == []


class TestEvalRunnerJudgement:
    """评估脚本的判定函数 (纯函数，不需要向量库)"""

    def test_content_hit_requires_substantial_overlap(self):
        from evaluation.run_retrieval_eval import content_hit

        evidence = "藏经洞就是位于莫高窟第16窟甬道北壁的第17窟。"
        assert content_hit("前文……藏经洞就是位于莫高窟第16窟甬道\n北壁的第17窟。后文……", evidence)
        assert not content_hit("王圆箓在清理今编第16窟的积沙时发现了藏经洞，出土了五万余件文物。", evidence)

    def test_page_overlap(self):
        from evaluation.run_retrieval_eval import pages_overlap

        assert pages_overlap((61, 62), (62, 62))
        assert pages_overlap((12, 13), (12, 13))
        assert not pages_overlap((63, 64), (62, 62))

    def test_cited_ranges(self):
        from evaluation.run_retrieval_eval import cited_ranges

        text = "发现于[第70页]，后续见 [第211-212页]，另见第 12—13 页 的记载"
        assert cited_ranges(text) == [(70, 70), (211, 212), (12, 13)]

    def test_metrics_at_k(self):
        from evaluation.run_retrieval_eval import metrics_at_k

        judged = {"evidence_count": 2, "hits": [
            {"content_hit": [0], "page_hit": [0], "page_range": [1, 1], "is_parent": False, "score": 0.9},
            {"content_hit": [], "page_hit": [], "page_range": [9, 9], "is_parent": False, "score": 0.8},
            {"content_hit": [0, 1], "page_hit": [0, 1], "page_range": [2, 3], "is_parent": False, "score": 0.7},
        ]}
        at1 = metrics_at_k(judged, 1)
        assert at1 == {"hit_rate": 1.0, "evidence_recall": 0.5, "page_evidence_recall": 0.5, "precision": 1.0}
        at3 = metrics_at_k(judged, 3)
        assert at3["evidence_recall"] == 1.0 and at3["precision"] == pytest.approx(2 / 3)

    def test_duplicate_chunks_do_not_inflate_recall(self):
        from evaluation.run_retrieval_eval import metrics_at_k

        hit = {"content_hit": [0], "page_hit": [0], "page_range": [1, 1], "is_parent": False, "score": 0.9}
        judged = {"evidence_count": 1, "hits": [hit, dict(hit), dict(hit)]}
        assert metrics_at_k(judged, 3)["evidence_recall"] == 1.0
        judged_two = {"evidence_count": 2, "hits": [hit, dict(hit), dict(hit)]}
        assert metrics_at_k(judged_two, 3)["evidence_recall"] == 0.5
