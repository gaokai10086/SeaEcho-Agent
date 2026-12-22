"""
================================================================================
模块名称：金标评估测试集合法性与原文证据校验脚本 🧾🔍
模块路径：evaluation/validate_dataset.py
核心职责：
    对 JSONL 金标测试集执行自动化校验 (只读，不修改测试集，也不会改动 review_status)：
      1.  题目总数是否为 20
      2.  case_id 是否唯一
      3.  各类型题目数量是否符合配额
      4.  必填字段是否完整 (Pydantic 模型校验)
      5.  是否存在重复或明显相似的问题
      6.  source_id / 标题是否与目标文档一致
      7.  页码是否处于原始 PDF 有效页码范围
      8.  page_start 是否小于或等于 page_end
      9.  原文证据是否能够在对应 PDF 页面中逐字匹配
      10. 多证据题目是否包含至少两处必要证据
      11. 无答案测试是否错误包含金标来源
      12. 是否存在空答案、无效答案或占位内容
      13. 是否记录原始 PDF 的 SHA-256 指纹 (并与实际文件核对)
      14. 测试集是否与业务知识库扫描目录隔离

原文证据匹配规则：
    仅做合理的字符标准化 (Unicode NFKC、去空白、统一引号与破折号)，之后要求【精确子串匹配】。
    不做模糊匹配或编辑距离容忍，明显错误的证据不会被标记为正确。

用法：
    python -m evaluation.validate_dataset                       # 使用默认路径
    python -m evaluation.validate_dataset --pdf /path/to/原始.pdf --report report.json
    # PDF 路径也可通过环境变量 SEA_ECHO_EVAL_PDF 提供；未提供时第 9、13 项标记为“未核验”并以状态码 2 退出。

注意：自动化格式校验通过不代表人工审核通过，review_status 不会被本脚本修改。
================================================================================
"""

import argparse
import difflib
import hashlib
import json
import os
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.schemas import Category, EvalCase  # noqa: E402

# ---------------------------------------------------------------------------
# 默认路径与配额
# ---------------------------------------------------------------------------
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "pdf_dunhuang_v1.jsonl"
DEFAULT_MANIFEST = PROJECT_ROOT / "evaluation" / "manifests" / "pdf_dunhuang_v1.json"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

# 各类型题目数量要求 (任务书第五节)
EXPECTED_TOTAL = 20
CATEGORY_QUOTA: Dict[str, int] = {
    Category.EXACT_KEYWORD.value: 5,
    Category.SEMANTIC.value: 5,
    Category.DOCUMENT_SECTION.value: 3,
    Category.MULTI_PAGE.value: 3,
    Category.CROSS_CHAPTER.value: 2,
    Category.UNANSWERABLE.value: 2,
}

# 证据标准化后的最小长度 (过短的片段即使匹配也没有核验意义)
MIN_EVIDENCE_LENGTH = 12
# 问题之间相似度达到该阈值即视为“明显相似”
SIMILARITY_THRESHOLD = 0.75
# 占位 / 无效内容特征
PLACEHOLDER_PATTERNS = (
    "占位", "TODO", "TBD", "待补充", "待定", "示例问题", "示例答案", "实际原文编写",
    "依据原文编写", "lorem ipsum", "XXX", "xxx", "???", "待完善", "此处填写",
)

# 标点统一映射：把不同的排版变体归一为同一字符 (左右都做同样处理，不影响精确性)
_PUNCT_MAP = str.maketrans({
    "—": "-", "–": "-", "―": "-", "－": "-", "﹣": "-", "–": "-",
    "“": "\"", "”": "\"", "„": "\"", "「": "\"", "」": "\"",
    "‘": "'", "’": "'", "ˋ": "'", "｀": "'",
    "…": "...",
})


def normalize_text(text: str) -> str:
    """原文证据匹配用的字符标准化：NFKC + 去除全部空白 + 统一标点变体"""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_PUNCT_MAP)
    return "".join(text.split())


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 校验结果结构
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    code: str
    name: str
    status: str  # passed / failed / warning / skipped
    details: str = ""


@dataclass
class DocumentProfile:
    """目标文档画像 (来自原始 PDF 的实际解析)"""

    page_count: int
    page_texts: Dict[int, str]  # 物理页码 -> 标准化后的页面正文 (无可提取文本的页为空串)
    sha256: str


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_cases(dataset_path: Path) -> Tuple[List[EvalCase], List[str]]:
    """逐行读取 JSONL 并做模型校验；返回 (合法用例, 结构错误说明列表)"""
    cases: List[EvalCase] = []
    errors: List[str] = []
    for line_no, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
            cases.append(EvalCase.model_validate(record))
        except json.JSONDecodeError as e:
            errors.append(f"第 {line_no} 行不是合法 JSON: {e}")
        except Exception as e:  # pydantic.ValidationError 等
            case_id = record.get("case_id", "?") if isinstance(record, dict) else "?"
            errors.append(f"第 {line_no} 行 (case_id={case_id}) 未通过数据契约校验: {e}")
    return cases, errors


def load_manifest(manifest_path: Path) -> dict:
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def profile_document(pdf_path: Path) -> DocumentProfile:
    """用项目自身的 PDF 解析器读取原始 PDF，得到逐页正文与指纹"""
    import pymupdf  # noqa: F401  (触发依赖缺失时给出明确错误)

    from app.ingestion.pdf.parsers.pymupdf_parser import extract_pages

    result = extract_pages(pdf_path)
    return DocumentProfile(
        page_count=result.page_count,
        page_texts={p.page_number: normalize_text(p.text) for p in result.pages},
        sha256=result.content_hash,
    )


def resolve_pdf(args_pdf: Optional[str], manifest: dict) -> Optional[Path]:
    """定位原始 PDF：命令行参数 > 环境变量 > 数据集同目录下按清单文件名查找"""
    candidates = [
        args_pdf,
        os.getenv("SEA_ECHO_EVAL_PDF"),
        DEFAULT_DATASET.parent / manifest.get("target_document", {}).get("file_name", ""),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


# ---------------------------------------------------------------------------
# 各项检查
# ---------------------------------------------------------------------------
def check_total(cases: List[EvalCase]) -> CheckResult:
    count = len(cases)
    if count == EXPECTED_TOTAL:
        return CheckResult("C01", "题目总数", "passed", f"共 {count} 道")
    return CheckResult("C01", "题目总数", "failed", f"应为 {EXPECTED_TOTAL} 道，实际 {count} 道")


def check_unique_ids(cases: List[EvalCase]) -> CheckResult:
    seen: Dict[str, int] = {}
    for case in cases:
        seen[case.case_id] = seen.get(case.case_id, 0) + 1
    duplicates = sorted(k for k, v in seen.items() if v > 1)
    if duplicates:
        return CheckResult("C02", "case_id 唯一", "failed", f"重复的 case_id: {duplicates}")
    return CheckResult("C02", "case_id 唯一", "passed", f"{len(seen)} 个编号互不重复")


def check_category_quota(cases: List[EvalCase]) -> CheckResult:
    counts = {key: 0 for key in CATEGORY_QUOTA}
    for case in cases:
        counts[case.category.value] = counts.get(case.category.value, 0) + 1
    mismatch = {k: (v, CATEGORY_QUOTA.get(k, 0)) for k, v in counts.items() if v != CATEGORY_QUOTA.get(k, 0)}
    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    if mismatch:
        return CheckResult("C03", "类型数量配额", "failed", f"{summary}；与要求不符: {mismatch}")
    return CheckResult("C03", "类型数量配额", "passed", summary)


def check_required_fields(struct_errors: List[str]) -> CheckResult:
    if struct_errors:
        return CheckResult("C04", "必填字段完整", "failed", "; ".join(struct_errors))
    return CheckResult("C04", "必填字段完整", "passed", "全部记录通过 Pydantic 数据契约校验")


def _most_similar_pairs(questions: List[str]) -> List[Tuple[int, int, float]]:
    pairs = []
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            ratio = difflib.SequenceMatcher(None, questions[i], questions[j]).ratio()
            if ratio >= SIMILARITY_THRESHOLD:
                pairs.append((i, j, ratio))
    return sorted(pairs, key=lambda x: -x[2])


def check_similar_questions(cases: List[EvalCase]) -> CheckResult:
    questions = [case.question for case in cases]
    pairs = _most_similar_pairs(questions)
    if pairs:
        detail = "; ".join(
            f"{cases[i].case_id} ≈ {cases[j].case_id} (相似度 {r:.2f})" for i, j, r in pairs
        )
        return CheckResult("C05", "问题不重复", "failed", f"存在明显相似的问题: {detail}")
    return CheckResult("C05", "问题不重复", "passed", f"任意两题相似度均低于 {SIMILARITY_THRESHOLD}")


def check_source_identity(cases: List[EvalCase], manifest: dict) -> CheckResult:
    target = manifest.get("target_document", {})
    expected_source_id = target.get("source_id")
    expected_title = target.get("title")
    bad = []
    for case in cases:
        for source in case.expected_sources:
            if source.source_id != expected_source_id or source.title != expected_title:
                bad.append(f"{case.case_id}: source_id={source.source_id!r}, title={source.title!r}")
    if bad:
        return CheckResult(
            "C06", "来源标识一致", "failed",
            f"应全部为 source_id={expected_source_id!r}, title={expected_title!r}；不一致: {bad}",
        )
    sourced = sum(1 for case in cases if case.expected_sources)
    return CheckResult("C06", "来源标识一致", "passed", f"{sourced} 道有答案题的来源均为 {expected_source_id}")


def check_page_range(cases: List[EvalCase], profile: Optional[DocumentProfile], manifest: dict) -> List[CheckResult]:
    page_count = profile.page_count if profile else int(manifest.get("target_document", {}).get("page_count", 0))
    order_violations, bound_violations = [], []
    for case in cases:
        for source in case.expected_sources:
            if source.page_start > source.page_end:
                order_violations.append(case.case_id)
            if page_count and not (1 <= source.page_start <= source.page_end <= page_count):
                bound_violations.append(f"{case.case_id}: {source.page_start}-{source.page_end}")

    order = CheckResult(
        "C08", "页码区间顺序", "failed" if order_violations else "passed",
        f"page_start > page_end: {order_violations}" if order_violations else "全部 page_start ≤ page_end",
    )
    if not page_count:
        bounds = CheckResult("C07", "页码在有效范围内", "skipped", "无法确定 PDF 总页数")
    elif bound_violations:
        bounds = CheckResult("C07", "页码在有效范围内", "failed", f"超出 1-{page_count}: {bound_violations}")
    else:
        bounds = CheckResult("C07", "页码在有效范围内", "passed", f"全部处于 1-{page_count} 之间")
    return [bounds, order]


def check_evidence(cases: List[EvalCase], profile: Optional[DocumentProfile]) -> CheckResult:
    if profile is None:
        return CheckResult("C09", "原文证据可核验", "skipped", "未提供原始 PDF，无法核验原文证据")
    total, matched, problems = 0, 0, []
    for case in cases:
        for index, source in enumerate(case.expected_sources, start=1):
            total += 1
            evidence = normalize_text(source.evidence_text)
            if len(evidence) < MIN_EVIDENCE_LENGTH:
                problems.append(f"{case.case_id}#{index}: 证据过短 (不足 {MIN_EVIDENCE_LENGTH} 字)")
                continue
            haystack = "".join(
                profile.page_texts.get(page, "") for page in range(source.page_start, source.page_end + 1)
            )
            if evidence in haystack:
                matched += 1
            else:
                problems.append(
                    f"{case.case_id}#{index}: 在第 {source.page_start}-{source.page_end} 页未找到该证据"
                )
    if problems:
        return CheckResult("C09", "原文证据可核验", "failed", f"{matched}/{total} 条匹配；问题: {problems}")
    return CheckResult("C09", "原文证据可核验", "failed" if total == 0 else "passed", f"{matched}/{total} 条证据逐字匹配")


def check_multi_evidence(cases: List[EvalCase]) -> CheckResult:
    problems = []
    for case in cases:
        if case.category is not Category.MULTI_PAGE and case.category is not Category.CROSS_CHAPTER:
            continue
        contributing = [s for s in case.expected_sources if s.contribution]
        pages = {(s.page_start, s.page_end) for s in contributing}
        if len(contributing) < 2 or len(pages) < 2:
            problems.append(case.case_id)
    if problems:
        return CheckResult("C10", "多证据题含多处必要证据", "failed", f"必要证据不足: {problems}")
    count = sum(1 for c in cases if c.category in (Category.MULTI_PAGE, Category.CROSS_CHAPTER))
    return CheckResult("C10", "多证据题含多处必要证据", "passed", f"{count} 道多证据题均含 ≥2 处不同页码的必要证据")


def check_unanswerable(cases: List[EvalCase]) -> CheckResult:
    problems = []
    for case in cases:
        if case.category is Category.UNANSWERABLE:
            if case.answerable or case.expected_sources or case.expected_key_points:
                problems.append(f"{case.case_id}: 无答案题带有答案依据")
        elif not case.answerable:
            problems.append(f"{case.case_id}: 标记为不可回答但类别不是 unanswerable")
    if problems:
        return CheckResult("C11", "无答案题不含金标来源", "failed", "; ".join(problems))
    count = sum(1 for c in cases if c.category is Category.UNANSWERABLE)
    return CheckResult("C11", "无答案题不含金标来源", "passed", f"{count} 道无答案题的 expected_sources 与关键事实均为空")


def check_placeholder(cases: List[EvalCase]) -> CheckResult:
    problems = []
    for case in cases:
        for field_name in ("question", "expected_answer"):
            value = getattr(case, field_name)
            if not value.strip():
                problems.append(f"{case.case_id}: {field_name} 为空")
            for pattern in PLACEHOLDER_PATTERNS:
                if pattern in value:
                    problems.append(f"{case.case_id}: {field_name} 含占位内容“{pattern}”")
                    break
        for key_point in case.expected_key_points:
            if not key_point.strip():
                problems.append(f"{case.case_id}: expected_key_points 含空项")
    if problems:
        return CheckResult("C12", "无空答案或占位内容", "failed", "; ".join(problems))
    return CheckResult("C12", "无空答案或占位内容", "passed", "未发现空答案、无效答案或占位内容")


def check_fingerprint(manifest: dict, profile: Optional[DocumentProfile]) -> CheckResult:
    recorded = manifest.get("target_document", {}).get("sha256", "")
    if not recorded or len(recorded) != 64:
        return CheckResult("C13", "PDF SHA-256 指纹", "failed", "清单未记录有效的 SHA-256 指纹")
    if profile is None:
        return CheckResult("C13", "PDF SHA-256 指纹", "skipped", f"清单已记录指纹 {recorded[:12]}…，但无 PDF 可核对")
    if profile.sha256 != recorded:
        return CheckResult("C13", "PDF SHA-256 指纹", "failed", f"PDF 实际指纹 {profile.sha256} 与清单 {recorded} 不一致")
    return CheckResult("C13", "PDF SHA-256 指纹", "passed", f"PDF 实际指纹与清单一致: {recorded[:12]}…")


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def check_isolation(dataset_path: Path) -> CheckResult:
    """测试集目录不得落在业务知识库扫描目录内，反之亦然"""
    try:
        from app.core.config import LOCAL_CORPUS_MD, LOCAL_CORPUS_TXT, LOCAL_RAW_INPUTS
    except Exception as e:  # 配置不可用时无法判断
        return CheckResult("C14", "与知识库目录隔离", "skipped", f"无法读取知识库目录配置: {e}")

    knowledge_dirs = [Path(LOCAL_CORPUS_MD), Path(LOCAL_CORPUS_TXT), Path(LOCAL_RAW_INPUTS)]
    overlaps = []
    for knowledge_dir in knowledge_dirs:
        if _is_within(EVALUATION_DIR, knowledge_dir) or _is_within(knowledge_dir, EVALUATION_DIR):
            overlaps.append(str(knowledge_dir))
    # 反向检查：知识库目录中不得出现测试集文件的副本
    for knowledge_dir in knowledge_dirs:
        if knowledge_dir.is_dir() and (knowledge_dir / dataset_path.name).exists():
            overlaps.append(f"{knowledge_dir / dataset_path.name}")
    if overlaps:
        return CheckResult("C14", "与知识库目录隔离", "failed", f"测试集与知识库目录存在重叠: {overlaps}")
    return CheckResult("C14", "与知识库目录隔离", "passed", "evaluation/ 与 corpus、input_raw 目录互不包含")


# ---------------------------------------------------------------------------
# 统计信息 (供实施报告与人工审核使用)
# ---------------------------------------------------------------------------
def summarize(cases: List[EvalCase]) -> dict:
    category_counts: Dict[str, int] = {}
    difficulty_counts: Dict[str, int] = {}
    chapter_pages: Dict[str, List[int]] = {}
    all_pages: List[int] = []
    for case in cases:
        category_counts[case.category.value] = category_counts.get(case.category.value, 0) + 1
        difficulty_counts[case.difficulty.value] = difficulty_counts.get(case.difficulty.value, 0) + 1
        for source in case.expected_sources:
            chapter_pages.setdefault(source.chapter, [])
            for page in range(source.page_start, source.page_end + 1):
                if page not in chapter_pages[source.chapter]:
                    chapter_pages[source.chapter].append(page)
                all_pages.append(page)
    return {
        "total": len(cases),
        "category_counts": category_counts,
        "difficulty_counts": difficulty_counts,
        "chapters_covered": {chapter: sorted(pages) for chapter, pages in chapter_pages.items()},
        "page_min": min(all_pages) if all_pages else None,
        "page_max": max(all_pages) if all_pages else None,
        "evidence_count": sum(len(case.expected_sources) for case in cases),
        "review_status_counts": {
            status.value: sum(1 for c in cases if c.review_status is status)
            for status in dict.fromkeys(c.review_status for c in cases)
        },
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(dataset_path: Path, manifest_path: Path, pdf_arg: Optional[str]) -> Tuple[List[CheckResult], dict]:
    manifest = load_manifest(manifest_path)
    before_hash = sha256_of_file(dataset_path)
    cases, struct_errors = load_cases(dataset_path)

    pdf_path = resolve_pdf(pdf_arg, manifest)
    profile = profile_document(pdf_path) if pdf_path else None

    results = [
        check_total(cases),
        check_unique_ids(cases),
        check_category_quota(cases),
        check_required_fields(struct_errors),
        check_similar_questions(cases),
        check_source_identity(cases, manifest),
    ]
    results += check_page_range(cases, profile, manifest)
    results += [
        check_evidence(cases, profile),
        check_multi_evidence(cases),
        check_unanswerable(cases),
        check_placeholder(cases),
        check_fingerprint(manifest, profile),
        check_isolation(dataset_path),
        CheckResult(
            "C15", "校验过程只读", "passed" if sha256_of_file(dataset_path) == before_hash else "failed",
            "测试集文件在校验前后内容一致，review_status 未被改动",
        ),
    ]
    summary = summarize(cases)
    summary["pdf_verified"] = str(pdf_path) if pdf_path else None
    return results, summary


def _print_report(results: List[CheckResult], summary: dict) -> None:
    icons = {"passed": "✅", "failed": "❌", "warning": "⚠️", "skipped": "⏭️"}
    print("\n== 金标测试集校验结果 ==")
    for item in results:
        print(f"{icons[item.status]} [{item.code}] {item.name}: {item.details}")
    failed = sum(1 for r in results if r.status == "failed")
    skipped = sum(1 for r in results if r.status == "skipped")
    print(f"\n合计 {len(results)} 项: 通过 {len(results) - failed - skipped}, 失败 {failed}, 未核验 {skipped}")
    print("\n== 统计 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 金标评估测试集校验")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="JSONL 测试集路径")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="测试集清单路径")
    parser.add_argument("--pdf", default=None, help="原始 PDF 路径 (默认读取环境变量 SEA_ECHO_EVAL_PDF)")
    parser.add_argument("--report", default=None, help="将校验结果写入 JSON 文件")
    args = parser.parse_args(argv)

    dataset_path, manifest_path = Path(args.dataset), Path(args.manifest)
    if not dataset_path.is_file():
        print(f"❌ 测试集文件不存在: {dataset_path}")
        return 1
    if not manifest_path.is_file():
        print(f"❌ 测试集清单不存在: {manifest_path}")
        return 1

    results, summary = run(dataset_path, manifest_path, args.pdf)
    _print_report(results, summary)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(
            json.dumps(
                {"checks": [asdict(r) for r in results], "summary": summary},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    if any(r.status == "failed" for r in results):
        return 1
    if any(r.status == "skipped" for r in results):
        return 2  # 没有失败项，但存在未能核验的检查 (通常是缺少原始 PDF)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
