# SeaEcho-Agent：PDF 文档解析模块 V1.0 实施报告

- 日期：2026-12-21
- 范围：在现有插件化摄入架构上新增 PDF 解析能力（PyMuPDF），打通“上传 → 解析 → 持久化 → 切片 → 向量入库 → 检索问答 → 页码溯源”闭环
- 代码状态：全部改动位于本地工作区，**未提交、未推送** GitHub

---

## 1. 现有架构审查结果

| 审查项 | 实际情况 | 对本轮的影响 |
|---|---|---|
| `BaseIngestor` 接口 | 抽象类：`supported_suffixes`（返回 `List[str]`）+ `ingest(file_path, max_chars_test, **kwargs) -> Optional[IngestionDocument]`；自带 `validate_file()` | PDFIngestor 直接继承，未修改基类 |
| `IngestionDocument` / `MediaAsset` | Pydantic 模型：`source_id / source_type / title / raw_text / media_assets / metadata` | PDF 结果可直接套用，`media_assets` 为空列表 |
| `IngestionPipeline` 插件机制 | 构造时注册内置插件，按后缀路由；双重门禁（全局白名单 + 插件就绪）；失败返回 `None` | 新增一行 `register_ingestor(PDFIngestor())` 即完成接入 |
| 上传白名单 | `.pdf` 早已在 `DOCUMENT_EXTENSIONS` 中，前端 `web_ui.py` 也按白名单动态生成上传类型 | 上传前后端无需改动 |
| 存储路径 | 全部由 `app/core/config.py` 统一管理（`DATA_BASE_DIR` / `SeaEcho-data/{input_raw,corpus/txt,corpus/md,records}`） | 未新增任何硬编码路径 |
| 任务与重复处理 | `TaskTracker` 以**文件名**为键记录状态到 `ingestion_record.json`；目录扫描跳过 `completed`，API 上传不查重、每次都重新入库（入库前先清理旧切片） | PDF 复用同一账本；重复上传幂等 |
| 元数据传递 | `HierarchicalDocSplitter` 按父/子块写入 `metadata`，`RAGPipeline` 原样写入 Qdrant payload；检索结果带完整 `metadata` | 只需让 PDF 切片带上页码字段即可传到答案来源 |
| 检索是否带页码 | 原有切片只有播客时间戳 / 书籍段落号，没有页码概念 | 需要新增页码传播（第七阶段） |
| 可直接复用的 EPUB 能力 | TXT/Markdown 双输出规范、`pdf_` 文件名前缀约定（`_detect_asset_type` 已识别）、递归字符切片器、父子块检索 | 全部复用 |

发现的两处现有机制问题（均已做最小修复，见第 2 节）：

1. **入库前按标题级联清理**：`RAGPipeline.index_documents` 入库前会删除同标题的所有旧切片。对“同一标题即同一本书”的 EPUB 是正确的幂等机制，但与本轮“同名不同内容 PDF 共存”冲突，会互相误删。
2. **`metadata.source` 的文本匹配从不命中**：现有集合没有为该字段建文本索引，`delete_by_source_files` 中按来源的 `MatchText` 条件实际不起作用，真正生效的是按标题删除。属于既有问题，本轮未改动该函数，只在修复问题 1 时提供了精确删除的新方法。

---

## 2. 代码变更清单

### 新增文件

| 文件 | 职责 |
|---|---|
| `app/ingestion/pdf/__init__.py` | 包标识 |
| `app/ingestion/pdf/ingestor.py` | `PDFIngestor`：实现 `BaseIngestor` 契约；编排“校验 → 解析 → 标准化 → 持久化 → 组装 IngestionDocument”；同名冲突保护；失败写回任务账本 |
| `app/ingestion/pdf/parsers/__init__.py` | 解析引擎适配器包 |
| `app/ingestion/pdf/parsers/pymupdf_parser.py` | 唯一与 PyMuPDF 交互的模块：文件预检（文件头/损坏/加密/页数）、逐页提取、页面状态（ok / blank / no_text / error）、空白归一化 |
| `app/ingestion/pdf/markers.py` | 页码标记格式契约 `<!-- page: N -->`，写入方（解析器）与读取方（切片器）共用 |
| `app/tests/conftest.py` | 测试基座：把数据目录重定向到一次性隔离目录、向量库指向测试专用集合，保证测试不碰真实数据 |
| `app/tests/pdf_test_fixtures.py` | 用 PyMuPDF 生成已知文本/页码的测试样本（多页、中文、空白页、扫描型、混合型、加密、损坏、伪 PDF） |
| `app/tests/test_pdf_parser.py` | 解析引擎单元测试（21 项） |
| `app/tests/test_pdf_ingestor.py` | 摄入器单元测试（25 项） |
| `app/tests/test_pdf_pipeline.py` | 流水线路由与入库清理单元测试（15 项） |
| `app/tests/test_pdf_page_metadata.py` | 页码元数据传递与 EPUB 切片回归单元测试（14 项） |
| `app/tests/test_pdf_integration.py` | 真实服务全链路集成测试（15 项 + 1 项可选真实文档） |

### 修改文件

| 文件 | 修改原因 |
|---|---|
| `app/ingestion/pipeline.py` | 注册 `PDFIngestor`；移除注释中的“未来扩展示例”（已成为现实） |
| `app/rag/data_loader.py` | 新增 PDF 页码溯源切分算法 `_split_pdf_document`：解析页码标记 → 建立“字符偏移 → 物理页码”映射 → 子块回推 `page_start/page_end`（支持跨页）；标记本身不进入任何块正文。子块附带 `page_count`、`parse_complete`。EPUB / 播客仍走原算法 |
| `app/rag/pipeline.py` | **最小修复**：同标题下存在另一份文档时，入库前只精确清理本文档切片，不再按标题级联误删；其余情况行为不变 |
| `app/rag/vector_store.py` | **新增**两个方法：`has_sibling_sources()`（判断同名文档是否共存）、`delete_by_source_ids()`（按来源精确删除）。原有方法未改动 |
| `app/rag/service.py` | PDF 切片的参考片段显示真实页码（如“📄 页码： 第 12-13 页 | 全文档共 320 页”）；提示词要求 PDF 引用只能使用参考片段给出的页码 |
| `app/api/v1/rag_endpoint.py` | 解析失败时从任务账本回查并返回具体原因（原来是笼统的“未能产出文档”）；解析不完整的文档在任务状态中显式提示失败页码。不含任何 PDF 专属分支，只读取通用元数据 |
| `app/tools/podcast_rag_tool.py` | 工具描述补充 PDF 页码检索能力，供 Agent 正确调用 |
| `app/graphs/agent_graph.py` | 语料清单中识别 `pdf_` 前缀，提示 Agent 该文档支持页码溯源 |
| `requirements.txt` / `setup_env.sh` | 纳入 `pymupdf>=1.24,<2`；安装脚本做导入检查 |
| `app/tests/test_pipeline.py` | 原测试假设输入池只有 EPUB；现在 PDF 也会被同一入口分发，断言限定到 EPUB 文档 |

未改动：`app/ingestion/base.py`、EPUB 模块全部文件、`app/core/config.py`、`app/main.py`、`web_ui.py`。

---

## 3. PDF 解析流程（实际调用链）

```
POST /api/v1/rag/upload  (web_ui 或 curl，EPUB/PDF 共用)
  └─ 白名单校验 → 落盘 SeaEcho-data/input_raw/<文件名> → 生成 task_id → 后台任务
_background_ingest_worker
  └─ IngestionPipeline.ingest_file()
       ├─ 白名单 + 插件就绪门禁 → 按 .pdf 路由到 PDFIngestor
       └─ PDFIngestor.ingest()
            ├─ validate_file (存在 / 非空 / 后缀)
            ├─ parsers.pymupdf_parser.extract_pages()
            │    ├─ inspect_pdf: 文件头 → 可打开 → 未加密 → 页数 > 0
            │    └─ 逐页 get_text("blocks") → 清理空白 → 页面状态 + 字符数
            ├─ 无有效文本 → 记录失败原因，返回 None（不落盘）
            ├─ _render: Markdown (页码标记) + TXT (页边界)
            ├─ _resolve_output_base → 原子写入 corpus/txt、corpus/md (UTF-8)
            └─ 返回 IngestionDocument(source_id="pdf_<名称>", metadata={page_count, failed_pages, parse_complete, ...})
  └─ RAGPipeline.index_documents([doc])
       ├─ 清理历史切片 (同名文档共存时精确清理，否则沿用标题级联)
       ├─ HierarchicalDocSplitter._split_pdf_document
       │    ├─ 父块: 文档开篇 1500 字 + page_start/page_end
       │    └─ 子块: 递归切片 500 字 / 重叠 50 + 各自 page_start/page_end
       └─ VectorStoreManager.add_documents_in_batches → Qdrant (metadata 随 payload 写入)
  └─ TASK_STATUS: success / failed (+ parse_complete、failed_pages)

检索问答
  PodcastRAGService / search_podcast_knowledge_base
  └─ 向量检索 → 命中切片的 metadata.page_start/page_end → 参考片段头部“📄 页码: 第 N-M 页” → LLM 按此标注引用
```

页码来源：全部来自解析阶段写入的真实物理页码，模型只被允许引用参考片段中出现的页码。

---

## 4. 数据输出示例

以下均为集成测试在真实服务上产生的实际输出（测试样本为自动生成的 4 页中文 PDF《中国建筑史》）。

### 4.1 TXT（`corpus/txt/pdf_中国建筑史.txt`）

```
中国建筑史

===== 第 1 页 =====

中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。

中国传统建筑的院落布局讲究中轴对称，前朝后寝，左祖右社。……

===== 第 2 页 =====

梁思成先生在山西五台山发现了建于唐代的佛光寺大殿，打破了日本学界的断言。
……
```

### 4.2 Markdown（`corpus/md/pdf_中国建筑史.md`）

```markdown
# 中国建筑史

<!-- page: 1 -->

中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。

中国传统建筑的院落布局讲究中轴对称，前朝后寝，左祖右社。……

<!-- page: 2 -->

梁思成先生在山西五台山发现了建于唐代的佛光寺大殿，打破了日本学界的断言。
```

### 4.3 IngestionDocument

```json
{
  "source_id": "pdf_中国建筑史",
  "source_type": "pdf",
  "title": "中国建筑史",
  "media_assets": [],
  "metadata": {
    "format": "pdf",
    "parser": "pymupdf",
    "parser_version": "1.28.2",
    "origin_file": "…/SeaEcho-data/input_raw/中国建筑史.pdf",
    "txt_path": "…/SeaEcho-data/corpus/txt/pdf_中国建筑史.txt",
    "md_path": "…/SeaEcho-data/corpus/md/pdf_中国建筑史.md",
    "page_count": 4,
    "parsed_page_count": 4,
    "blank_pages": [],
    "failed_pages": [],
    "failed_page_details": [],
    "parse_complete": true,
    "truncated": false,
    "ocr_used": false,
    "total_chars": 1458,
    "content_hash": "73818245…f7f61ca6",
    "parse_elapsed_ms": 3
  }
}
```

### 4.4 父子块元数据

父块（1 个）：

```json
{"doc_id": "b7756b39-…", "parent_id": "root", "asset_title": "中国建筑史", "asset_type": "pdf",
 "source": "pdf_中国建筑史", "layer": "parent_guide", "is_parent": true,
 "page_start": 1, "page_end": 4, "page_count": 4}
```

子块（4 个）示例——注意这是一个**跨页**子块：

```json
{"chunk_id": "b7756b39-…_chunk_1", "parent_id": "b7756b39-…", "asset_title": "中国建筑史",
 "asset_type": "pdf", "source": "pdf_中国建筑史", "layer": "child_detail",
 "page_start": 2, "page_end": 3, "page_count": 4, "parse_complete": true, "is_parent": false}
```

全部子块页码范围：`[1-2] [2-3] [3-4] [3-3]`。

### 4.5 向量数据库记录（Qdrant payload）

```json
{
  "page_content": "中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。\n\n中国传统建筑的院落布局……",
  "metadata": {"chunk_id": "b7756b39-…_chunk_0", "parent_id": "b7756b39-…",
               "asset_title": "中国建筑史", "asset_type": "pdf", "source": "pdf_中国建筑史",
               "layer": "child_detail", "page_start": 1, "page_end": 2, "page_count": 4, "parse_complete": true}
}
```

### 4.6 检索问答与来源页码

检索：“梁思成在哪里发现了佛光寺大殿？” → 命中切片 `page_start=1, page_end=2`（相似度 0.481），答案文本位于第 2 页。

Agent 检索工具输出：

```
【参考片段 1 | 来源: 《中国建筑史》 (pdf) | 📄 页码: 第 1-2 页 | 全文档共 4 页】
中国古代建筑以木构架为主要承重结构，斗拱是其中最关键的力学构件。……
```

问答（DeepSeek，流式）：

> 根据《中国建筑史》的记载，梁思成先生是在**山西五台山**发现了建于唐代的佛光寺大殿 [第1-2页]。……它与书中提到的另一座木构杰作——辽代应县木塔 [第3-4页]——共同构成了中国木结构建筑史上的两座高峰。

上传接口任务状态：

```json
{"task_id": "task_bba0d8a4f4", "filename": "中国建筑史.pdf", "status": "success",
 "message": "《中国建筑史.pdf》已成功持久化 5 个切片至向量库！", "inserted_chunks": 5}
```

解析不完整（图文混合、第 2 页为纯图片）：

```json
{"status": "success", "inserted_chunks": 2, "parse_complete": false, "failed_pages": [2],
 "message": "《图文混排.pdf》已成功持久化 2 个切片至向量库！ 注意：该文档解析不完整，第 2 页未能提取文本，其内容未进入知识库。"}
```

扫描型 PDF 失败：

```json
{"status": "failed", "message": "解析失败: 未检测到可提取文本（疑似扫描型或纯图片型 PDF）；当前版本不支持 OCR，无法解析"}
```

---

## 5. 测试报告

### 5.1 测试环境（请注意与你的本机不同）

| 项 | 实际测试环境 |
|---|---|
| 运行位置 | 隔离的 Linux aarch64 沙箱（**不是**你的 macOS 本机） |
| Python | 3.11.18 |
| PyMuPDF | 1.28.2（`requirements.txt` 约束 `>=1.24,<2` 的解析结果） |
| Qdrant | 1.15.4（临时启动，客户端 1.15.1），测试专用集合 `seaecho_pdf_integration_test`，测试后删除 |
| Embedding / LLM | 项目 `.env` 配置的真实智谱 `embedding-3` 与 DeepSeek 接口 |
| 数据目录 | 隔离的临时目录，未读写真实 `SeaEcho-data` |

### 5.2 执行命令

```bash
# 单元测试（不需要任何外部服务）
python -m pytest app/tests/test_pdf_parser.py app/tests/test_pdf_ingestor.py \
                 app/tests/test_pdf_pipeline.py app/tests/test_pdf_page_metadata.py -v

# 全链路集成测试（需要 Qdrant + 智谱 + DeepSeek 可用；不可用时自动跳过而非误报通过）
python -m pytest app/tests/test_pdf_integration.py -v

# 追加真实业务 PDF 用例
SEA_ECHO_TEST_PDF=/path/to/真实文档.pdf python -m pytest app/tests/test_pdf_integration.py -v

# 全部
python -m pytest app/tests -v
```

### 5.3 结果汇总

| 测试文件 | 通过 | 失败 | 跳过 | 说明 |
|---|---:|---:|---:|---|
| `test_pdf_parser.py` | 21 | 0 | 0 | 预检、逐页提取、空白/扫描页区分、截断、资源释放 |
| `test_pdf_ingestor.py` | 25 | 0 | 0 | 契约、持久化、元数据、失败场景、同名冲突 |
| `test_pdf_pipeline.py` | 15 | 0 | 0 | 插件注册与路由、目录扫描、重复/重试、入库清理 |
| `test_pdf_page_metadata.py` | 14 | 0 | 0 | 页码传递、跨页范围、离线路径一致性、EPUB 切片回归 |
| `test_pdf_integration.py` | 15 | 0 | 1 | 真实服务全链路 + EPUB 真实摄入回归；跳过项为真实业务 PDF（已在 macOS 本机补跑通过，见 5.5） |
| `test_pipeline.py`（原有） | 1 | 0 | 0 | 已修正断言范围后通过 |
| `test_real_data_loader.py`（原有） | 0 | 1 | 0 | **原有失效测试，与本轮无关**（见下） |
| **合计** | **91** | **1** | **1** | |

唯一失败项：`test_real_data_loader.py::test_real_corpus` 调用 `process_corpus_directory(doc_type="book")`，而该函数在仓库当前版本（及本轮修改前）就没有 `doc_type` 参数，抛出 `TypeError`。这是仓库中早已存在的失效测试，本轮未改动它。

另外，对页码回推算法做了一次压力验证（未纳入测试文件）：34 页、含 4 页空白、5.3 万字符的长文档 → 143 个子块，页码未知 0 个，页码范围错误 0 个，其中 19 个跨页块，无页码标记进入正文。

### 5.4 任务书 9.1 场景对照

| 场景 | 结果 | 所在用例 |
|---|---|---|
| 正常单页 PDF | 通过 | `test_single_page_pdf` |
| 正常多页 PDF | 通过 | `test_multi_page_order_and_page_numbers` |
| 中文 PDF | 通过 | `test_chinese_text_extracted_correctly` |
| 包含空白页的 PDF | 通过 | `test_blank_page_is_distinct_from_failed_page` |
| 纯扫描型 PDF | 通过（明确提示不支持 OCR） | `test_scanned_pdf_has_no_text` / 集成 `test_10` |
| 图文混合且存在不可解析页 | 通过（标记解析不完整） | `test_mixed_pdf_marks_unparseable_page` / 集成 `test_11` |
| 损坏 PDF | 通过 | `test_corrupted_pdf_rejected` / 集成 `test_12` |
| 加密 PDF | 通过（识别并拒绝无密码解析） | `test_encrypted_pdf_rejected_without_password` |
| 同名不同内容 PDF | 通过（不覆盖、向量库共存互不误删） | `TestNameConflicts` / 集成 `test_13` |
| PDF 解析器注册 | 通过 | `TestRegistration` / `TestRouting` |
| EPUB 回归 | 通过 | `TestEpubRegression` / 集成 `test_14`（真实 LLM 排版 + 入库 + 检索） |
| 页码元数据传递 | 通过（含跨页范围） | `TestPageMetadata` |

### 5.5 在 macOS 本机的复测结果

用户随后在 macOS（Apple Silicon，Python 3.11.6，PyMuPDF 1.28.2，本机 Qdrant 1.18.2，客户端 1.20.0）的项目虚拟环境中执行：

```bash
SEA_ECHO_TEST_EVIDENCE_DIR=./docs/test_evidence \
SEA_ECHO_TEST_PDF="/Users/gaokai/Downloads/《我心归处是敦煌：樊锦诗自述》.pdf" \
python -m pytest app/tests/test_pdf_integration.py -v
```

结果：**16 项全部通过，0 失败，0 跳过**（耗时 69 秒），其中包括真实业务 PDF 用例。

### 5.6 真实业务 PDF 测试结果

样本：《我心归处是敦煌：樊锦诗自述》（真实业务文档，非自动生成）。

| 指标 | 数值 |
|---|---|
| 物理总页数 | 386 |
| 成功解析页数 | 385 |
| 未能提取文本的页 | 第 1 页（封面，无文字层） |
| 有效字符数 | 284,945 |
| 任务状态 | `success`，同时标记 `parse_complete: false`、`failed_pages: [1]` |
| 入库切片数 | 749（1 个父块 + 748 个子块） |

该用例验证的是真实文档的上传、解析、持久化与向量入库，以及“不完整解析被如实标记”的行为；**没有**对这本书做检索问答和页码核对，页码溯源的验证仍来自自动生成样本（第 4.6 节）。

### 5.7 仍未完成的测试

- 对真实业务 PDF 的检索问答与页码核对（见 5.6 的说明）。
- `test_real_data_loader.py` 是仓库原有的失效测试，本轮未修复。

---

## 6. 遗留问题

### 当前 PDF 解析能力的边界

- 仅支持带有效文字层的原生文本型 PDF；无 OCR、无版面分析。
- 不处理双栏阅读顺序、标题层级、表格结构；图片与图注不提取（`media_assets` 为空）。
- 只含图片或矢量图形、没有文字的页面会被记为“无法解析页”，整份文档标记为解析不完整（例如纯插图页）。这是有意为之的保守选择，宁可标记不完整也不静默丢页。
- 加密 PDF 一律拒绝，包括仅设置了“所有者密码”但实际可读的 PDF。这比任务书要求的更严格，后续可按需放宽。

### 尚未解决的问题

1. **本机依赖尚未安装**：你项目里的 `.venv` 目前没有安装 `pymupdf`（也没有 `pytest`）。由于 `app/ingestion/pipeline.py` 在导入时就会加载 PDF 解析器，**在安装依赖之前，整个服务（包括原有的 EPUB 功能）都会在启动时报导入错误**。请先执行第 7 节的安装命令。（2026-12-21 更新：用户已在本机虚拟环境完成安装，此项已解决，保留说明供其他环境部署时参考。）
2. **离线同步路径的级联清理**：`POST /rag/sync` 走的离线扫描路径仍沿用按标题级联清理。若两份同名文档共存，且其中一份的 Markdown 文件内容发生变化后被重新同步，另一份的切片会被清理，需要再同步一次才能恢复。在线上传路径已修复此问题；离线路径因改动面更大，本轮未动。
3. **`delete_by_source_files` 的文本匹配条件无效**（既有问题）：因集合未建文本索引，该函数里按来源的 `MatchText` 条件不会命中。现有流程靠标题条件工作，不影响当前功能，但若将来依赖它做精确清理需先建索引。
4. **`test_real_data_loader.py` 原有失效测试**未修复。
5. 失败原因日志中会包含文件路径（不含文档正文、API Key 等敏感信息）。
6. 页码为 PDF **物理页码**（从 1 开始），与书籍印刷页码可能不一致。

### 后续接入 MinerU 所需的扩展点

- 新建 `app/ingestion/pdf/parsers/minerU_parser.py`，实现与 `pymupdf_parser.py` 相同的 `extract_pages(file_path, max_chars) -> PDFParseResult` 返回契约，`PDFIngestor` 的编排、标准化、持久化、页码标记逻辑可以原样复用。
- 解析引擎名称已写入 `metadata.parser`，`PDFPage.status` 可扩展 `ocr_ok` 等状态。
- `LOCAL_PDF_IMAGES` 目录已在配置中预留，用于后续图片资产提取。
- 本轮**没有**创建任何 MinerU / OCR / VLM / 智能路由的空模块。

### 公共接口变更

| 接口 | 是否变更 | 说明 |
|---|---|---|
| `BaseIngestor` / `IngestionDocument` / `MediaAsset` | 否 | 未修改 |
| `IngestionPipeline` | 否 | 仅新增一个插件注册 |
| `VectorStoreManager` | 新增方法 | `has_sibling_sources()`、`delete_by_source_ids()`，原有方法不变 |
| `RAGPipeline.index_documents` | 行为微调 | 仅在“同标题下存在另一份文档”时改为精确清理，其余情况不变 |
| PDF 切片 `metadata` | 新增字段 | `page_start`、`page_end`、`page_count`、`parse_complete` |
| 上传任务状态响应 | 新增字段 | 解析不完整时附带 `parse_complete`、`failed_pages`；失败时 `message` 包含具体原因 |
| PDF 语料 `source_id` | 新增约定 | 默认 `pdf_<文件名>`；同名不同内容时为 `pdf_<文件名>_<内容哈希前8位>` |
| Markdown 语料格式 | 新增约定 | 页码标记 `<!-- page: N -->`（定义在 `markers.py`） |

---

## 7. 使用说明

### 首次使用：安装依赖（必须）

```bash
cd SeaEcho-Agent
source .venv/bin/activate
pip install -r requirements.txt        # 会安装 pymupdf
pip install pytest                     # 测试依赖，未列入 requirements.txt
```

或直接运行项目自带的 `bash setup_env.sh`。

### 启动服务

```bash
python start_all.py            # 同时启动后端 API (8000) 与 Web 前端 (8501)
```

### 上传 PDF

- Web：打开前端页面，在知识库上传组件中选择 `.pdf` 文件（与 EPUB 同一入口）。
- 接口：

```bash
curl -F "files=@中国建筑史.pdf" http://localhost:8000/api/v1/rag/upload
# 返回 details.tasks[0].task_id
curl http://localhost:8000/api/v1/rag/task/<task_id>
```

任务状态：`pending` → `processing` → `success` / `failed`。若文档含无法解析的页面，`success` 状态会同时带有 `parse_complete: false` 与 `failed_pages`。

### 提问

在 Web 对话框直接提问，例如“梁思成在哪里发现了佛光寺大殿？”；回答中的 `[第N页]` / `[第N-M页]` 来自检索到的切片元数据。

### 运行测试

见 5.2 节。测试默认使用隔离的临时数据目录与测试专用向量集合，不会写入真实的 `SeaEcho-data` 或生产集合。如需针对真实数据目录做人工验收，设置 `SEA_ECHO_TEST_USE_REAL_DATA=1`（此时会使用 `.env` 中的生产集合，请谨慎）。
