# 實驗產物資料介面契約（Output Data Contract）

> **Schema Version**: `1.0`  
> **Producer（產出端）**: [`mech-interp-manifold`](https://github.com/JunliXiao/mech-interp-manifold)（`src/pipeline.py`）  
> **Consumer（消費端）**: [`llm-geo-iso`](https://github.com/JunliXiao/llm-geo-iso)（`tools/slice-and-scan/IndexViewArtifacts.java`、`IndexSteeringStats.java`）  
> **Source of Truth**: 本文件與 `docs/` 下其餘公開研究文件以 `llm-geo-iso/docs/` 為唯一編輯來源，透過 `llm-geo-iso/tools/SyncSharedAssets.java` 單向同步至 `mech-interp-manifold/docs/`。

---

## 1. 契約目的與版本規則

本契約定義兩個獨立 Repository 之間透過 `run_*` 實驗批次目錄交接的**顯性資料介面**，取代過去依賴檔名正規表達式的隱性耦合。

### 版本號規範（`schema_version`）

采用 `MAJOR.MINOR` 語意版本（目前為 `"1.0"`）：

| 版本狀態 | 定義 | Consumer 處理方式 |
| :--- | :--- | :--- |
| 欄位缺失（`legacy`） | 契約導入前的歷史批次（無 `schema_version` 與 `manifest.json`） | 向下相容：退回目錄掃描 + 檔名解析模式 |
| `1.0` | 本契約定義之標準格式，含 `run_config.json` 版本號與 `manifest.json` | 優先讀取 `manifest.json`，不再以檔名反推欄位 |
| `1.x`（`x > 0`） | 向後相容的欄位擴充（僅新增可選欄位，不改既有欄位型別與語意） | 正常解析並輸出版本提示 |
| `2.0+` | 破壞性變更（目錄結構、必填欄位或 JSON 結構改變） | **立即報錯並略過該批次**，禁止靜默漏抓 |

---

## 2. 批次目錄結構（`run_YYYYMMDD_HHMMSS[_<tag>]/`）

```text
run_YYYYMMDD_HHMMSS[_<tag>]/
├── run_config.json                 # 批次配置與執行狀態快照（含 schema_version 與 provenance）
├── manifest.json                   # 產物清單（schema_version >= 1.0 必備）
├── cross_model_summary.csv         # 跨模型彙整表（CSV）
├── cross_model_summary.md          # 跨模型彙整報告（Markdown）
├── correctness_summary.csv / .json # 單元測試正確率彙整（執行 eval_steering_correctness.py 後產生）
└── <model_name>/
    ├── alignment_anchors.json
    ├── alignment_layerwise.csv / .json
    ├── alignment_topic_hits.csv
    ├── alignment_report.md
    ├── alignment_curves.png / .html
    ├── alignment_heatmap.png / .html
    ├── manifold_pairs.csv / .json
    ├── manifold_umap3d_L<layer>.png / .html
    ├── manifold_pca3d_L<layer>.png / .html
    ├── manifold_umap3d_debiased_L<layer>.png / .html
    ├── manifold_pca3d_debiased_L<layer>.png / .html
    ├── steering_<axis_name>.csv / .json / .md
    └── error.log                   # 僅單模型失敗時產生
```

---

## 3. `run_config.json` 必填欄位

| 欄位 | 型別 | 說明 |
| :--- | :--- | :--- |
| `schema_version` | `string` | 契約版本，目前為 `"1.0"`（歷史批次可省略，視為 `legacy`） |
| `run_id` | `string` | 批次識別碼，格式 `run_YYYYMMDD_HHMMSS[_<tag>]` |
| `started_at` | `string` | ISO-8601 本地時間（`YYYY-MM-DDTHH:MM:SS`） |
| `finished_at` | `string \| null` | 批次結束時間；執行中為 `null` |
| `git_commit` | `string \| null` | 執行當下 `mech-interp-manifold` 的 Git commit 短碼（可選，供跨機器追溯） |
| `git_dirty` | `boolean \| null` | 執行當下實驗程式 Repo 是否有未提交變更（可選） |
| `corpus_sha256` | `string \| null` | `corpus/{parallel,debiased,steering}` 內 `.py`/`.java` 語料內容 SHA-256 指紋（可選） |
| `target_models` | `string[]` | 本批次目標模型目錄名稱清單 |
| `steering_axis` | `string` | Steering 軸向名稱（如 `"imperative_vs_functional"`） |
| `alphas` | `number[]` | Steering 掃描係數列表 |
| `status_by_model` | `object` | `{ "<model_name>": "pending" \| "success" \| "failed" }` |

---

## 4. `manifest.json` 規格

由 `mech-interp-manifold/src/pipeline.py` 於批次結束時自動生成，明確宣告每個產物的語意中繼資料。

### 頂層欄位

| 欄位 | 型別 | 說明 |
| :--- | :--- | :--- |
| `schema_version` | `string` | 契約版本，目前為 `"1.0"` |
| `run_id` | `string` | 對應 `run_config.json` 之 `run_id` |
| `generated_at` | `string` | ISO-8601 生成時間 |
| `producer` | `string` | 固定為 `"mech-interp-manifold/src/pipeline.py"` |
| `steering_axis` | `string` | 本批次 Steering 軸向名稱 |
| `artifacts` | `ArtifactEntry[]` | 批次內所有產物檔案清單（依 `rel_path` 排序） |

### `ArtifactEntry` 欄位

| 欄位 | 型別 | 說明 |
| :--- | :--- | :--- |
| `model` | `string` | 模型名稱；批次根目錄產物固定為 `"_batch_root"` |
| `category` | `string` | 產物分類：`"visual"` / `"steering"` / `"data"` / `"report"` / `"log"` |
| `experiment_item` | `string` | 去除尾端 `_L<N>` 後的項目名稱（如 `manifold_pca3d_debiased`） |
| `experiment_base` | `string` | 去除 `_debiased` 後的基礎項目名稱（如 `manifold_pca3d`） |
| `experiment_group` | `string` | 所屬實驗群組（如 `alignment`、`manifold`、`steering`、`summary`） |
| `layer` | `string` | 層號標記（如 `"L39"`）；無層號者為 `""` |
| `layer_num` | `string` | 純數字層號（如 `"39"`）；無層號者為 `""` |
| `is_debiased` | `boolean` | 是否為去識別化語料產物 |
| `axis_name` | `string` | 僅 `category == "steering"` 填入（如 `"imperative_vs_functional"`）；其餘為 `""` |
| `file_type` | `string` | 小寫副檔名（`png`、`html`、`json`、`csv`、`md`、`log`） |
| `rel_path` | `string` | 相對於批次根目錄之 POSIX 路徑（使用 `/` 分隔） |

---

## 5. `steering_<axis_name>.json` 記錄規格

檔案根節點為 JSON Array，每筆元素對應單一 `(target_layer_role, prompt_id, alpha)` 測試結果，主要欄位如下：

- **識別與定位**：`run_id` (`string`)、`model` (`string`)、`num_layers` (`int`)、`d_model` (`int`)、`axis_name` (`string`)、`target_layer_role` (`string`)、`steer_layer` (`int`)、`rel_depth` (`number`)、`prompt_id` (`string`)、`alpha` (`number`)
- **量化指標**：`functional_score_raw` (`int`)、`functional_score_code_only` (`int`)、`unique_functional_apis` (`int`)、`imperative_loop_count` (`int`)、`compilable` (`boolean`)、`has_class_artifact` (`boolean`)、`generated_tokens` (`int`)、`is_truncated` (`boolean`)、`kw:<keyword>` (`int`)
- **單元測試驗證（可選，執行 `eval_steering_correctness.py` 後回寫）**：`tests_passed` (`boolean`)、`test_msg` (`string`)
- **生成內容**：`compile_message` (`string`)、`generated_text` (`string`)、`raw_generated_text` (`string`)

