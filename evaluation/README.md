# SeaEcho-Agent RAG 金标评估测试集 (Gold Evaluation)

本目录存放 RAG 检索与问答效果的**金标评估测试集**及其校验工具。测试集独立于业务知识库：
评估问题、标准答案和证据**不得**导入业务知识库或参与 Embedding。

## 目录结构

```text
evaluation/
├── datasets/
│   └── pdf_dunhuang_v1.jsonl        # 金标测试集 (每行一道题)
├── manifests/
│   └── pdf_dunhuang_v1.json         # 版本、文档指纹、章节页码、分类统计
├── previews/
│   └── pdf_dunhuang_v1_preview.md   # 供人工审核的可读预览
├── reports/
│   └── baseline_isolated_*.json      # 评估运行产生的原始结果
├── schemas.py                       # 测试集数据契约 (Pydantic)
├── validate_dataset.py              # 测试集与原文证据校验脚本 (只读)
├── audit_pdf_index.py               # PDF 解析与向量入库情况核查脚本 (只读)
├── run_retrieval_eval.py            # 用测试集对现有检索与问答打分 (只读)
└── README.md
```

## 设计原则

1. **独立于召回结果**：测试题由“原始 PDF 逐页通读 → 选知识点 → 写问题与答案 → 逐字摘录证据并标注物理页码”产生，没有使用任何检索系统已召回的 Chunk。
2. **证据可核验**：每条 `evidence_text` 都是能在指定页面逐字找到的原文片段；校验脚本只做空白、引号等排版字符的标准化，之后要求精确匹配，不做模糊容忍。
3. **不依赖 Chunk ID**：金标以“原文片段 + 物理页码”表达，切片策略调整后测试集仍然有效。
4. **页码是 PDF 物理页码**：从 1 开始，与纸质书印刷页码无关。
5. **最小充分证据**：只标注回答问题所必需的原文，相关指标应称为“金标证据召回率”，不代表覆盖文档中全部相关知识。
6. **人工审核前不冻结**：`review_status` 初始为 `pending`，只能由人工修改；任何脚本都不会把它置为 `approved`。

## 测试题类别与数量 (V1.0.0，共 20 道)

| category | 含义 | 数量 |
|---|---|---:|
| `exact_keyword_retrieval` | 精确关键词检索 (人名、洞窟编号、术语等) | 5 |
| `semantic_retrieval` | 语义相似检索 (问题与原文表述不一致) | 5 |
| `document_section_retrieval` | 指定文档与章节检索 | 3 |
| `multi_page_retrieval` | 多段落及跨页检索 (至少两处必要证据) | 3 |
| `cross_chapter_synthesis` | 跨章节综合问答 (证据来自不同章节) | 2 |
| `unanswerable` | 文档无答案测试 | 2 |

单条记录的字段说明见 `schemas.py`。多证据题的每条来源带 `contribution` 字段，说明该证据对答案的贡献，用于区分“必要证据”和“顺便命中的片段”。

## 使用方法

在项目根目录、已激活虚拟环境的情况下执行。

### 校验测试集

```bash
# 方式一：通过环境变量指定原始 PDF
SEA_ECHO_EVAL_PDF=/path/to/《我心归处是敦煌：樊锦诗自述》.pdf python -m evaluation.validate_dataset

# 方式二：通过参数指定
python -m evaluation.validate_dataset --pdf /path/to/原始.pdf --report validate_report.json
```

退出状态码：`0` 全部通过；`1` 存在失败项；`2` 没有失败项，但有未能核验的检查（通常是缺少原始 PDF）。不提供 PDF 时，“原文证据可核验”和“SHA-256 核对”会被标记为**未核验**，而不会被视为通过。

校验内容共 14 项外加 1 项只读自检，覆盖任务要求的：题目总数、编号唯一、类型配额、必填字段、问题相似度、来源标识一致性、页码范围与顺序、原文证据匹配、多证据必要性、无答案题不含来源、占位内容、PDF 指纹、与知识库目录隔离。

### 核查 PDF 的解析与入库情况

```bash
python -m evaluation.audit_pdf_index --pdf /path/to/原始.pdf            # 解析与切片统计
python -m evaluation.audit_pdf_index --pdf /path/to/原始.pdf --live     # 另加向量库只读查询
```

解析统计在临时目录中完成，不写入 `SeaEcho-data`；`--live` 只执行查询，不写入、不删除、不重建任何集合。文档未入库时会如实报告“向量库中未找到”。

### 运行评估（需要目标文档已在向量库中）

```bash
python -m evaluation.run_retrieval_eval                       # 只评估检索
python -m evaluation.run_retrieval_eval --answers            # 同时运行问答并评判
```

脚本发现目标文档未入库会直接退出，不会自动写入。评估只调用现有接口，不修改检索、切片或提示词。

### 运行模块测试

```bash
SEA_ECHO_EVAL_PDF=/path/to/原始.pdf python -m pytest app/tests/test_evaluation_dataset.py -v
```

未设置 `SEA_ECHO_EVAL_PDF` 时，需要原始 PDF 的用例会跳过。

## 人工审核与冻结流程

1. 打开 `previews/pdf_dunhuang_v1_preview.md`，逐题核对准确性、难度、代表性和证据是否充分。
2. 审核通过的题目把 `review_status` 改为 `approved`，有问题的改为 `rejected` 并在 `note` 中写明原因；修改答案或证据后必须重新运行校验脚本。
3. 全部题目审核通过后，把清单中的 `status` 改为 `frozen`，并记录测试集文件的 SHA-256。冻结之后不得再修改题目、答案、证据或难度。
4. 需要补充题目时，创建新的数据集版本（例如 `pdf_dunhuang_v1_1.jsonl`），不要改动已冻结的版本。

## 后续评估指标的使用约定

| 指标 | 说明 |
|---|---|
| Recall@K / Hit Rate@K / MRR | 以“召回 Chunk 的内容与页码元数据是否覆盖金标证据”判定相关，不依赖 Chunk ID |
| 多证据覆盖率 | 多证据题中，被召回的必要证据占全部必要证据的比例 |
| 去重 | 多个重复 Chunk 命中同一证据时只计一次 |
| 父块 / 子块 | 父块扩展结果与子块召回结果分别评估 |
| Answer Correctness / Key Point Coverage | 以 `expected_answer` 与 `expected_key_points` 为参照 |
| Citation Accuracy | 答案引用的页码是否落在金标证据的页码范围内 |
| 无答案拒答准确率 | `unanswerable` 题单独统计，不计入常规正样本 Recall 的分母 |
| 性能 | 检索耗时、端到端耗时、P50 / P95 延迟 |

`document_section_retrieval` 类题目带有书名和章节信息，可用于评估按文档或章节过滤的能力；当前检索系统不支持章节过滤，应在评估结果中如实记录这一能力缺失。

## 扩展到其他文档

1. 把原始 PDF 放入知识库并完成入库，取得其 `source_id`。
2. 逐页阅读原书，按上面的流程编写题目，另存为新的 JSONL 文件。
3. 复制并修改清单文件（文档指纹、页数、类别配额），然后运行校验脚本。
