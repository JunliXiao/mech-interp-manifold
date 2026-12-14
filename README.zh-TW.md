[English](README.md) | [繁體中文](README.zh-TW.md)

# Mech-Interp Manifold: Cross-Lingual Geometric Isomorphism Lab

本專案為 **Mechanistic Interpretability（機制可解釋性）假說驗證實驗**，探討大型語言模型（LLM）內部是否對「語意等價但語法相異的程式語言（Python 3.13 vs. Java 8）」建構出跨語言同構（Isomorphic）的高維幾何流形，並驗證是否能透過非侵入式 Activation Steering 進行跨語言風格遷移。

- **研究短文（Project Page）**：*即將推出*（規劃為單頁圖文短文，作為主要對外研究敘事入口）
- **線上互動簡報（GitHub Pages）**：[https://junlixiao.github.io/llm-geo-iso/presentation/index.html?lang=zh-TW](https://junlixiao.github.io/llm-geo-iso/presentation/index.html?lang=zh-TW)
- **實驗資料、分析與簡報庫**：[JunliXiao/llm-geo-iso](https://github.com/JunliXiao/llm-geo-iso)
- **概念反思與文獻定位**：[JunliXiao/exploitable-isomorphism](https://github.com/JunliXiao/exploitable-isomorphism)

核心實驗包含三個模組（理論假說與實驗規格見 [docs/MANIFOLD_EXPERIMENT_SPEC.md](docs/MANIFOLD_EXPERIMENT_SPEC.md)；方法論與幾何直覺白話指南見 [docs/METHODOLOGY_GUIDE.md](docs/METHODOLOGY_GUIDE.md)；跨模型實證發現與機制案例分析見 [docs/EMPIRICAL_FINDINGS.md](docs/EMPIRICAL_FINDINGS.md)）：
1. **中心化檢索與幾何對齊（Cell 2）**：對原始命名（`parallel`）與 AST 去識別化（`debiased`）語料執行逐層 Mean-Centering，計算雙向 Top-1 / Top-3 檢索、Q1–Q4 四象限餘弦相似度、子集誤差帶、逐題命中熱力圖與 Thin-QR Procrustes / CKA，並自動輸出下游三錨點層。
2. **同層低維流形視覺化（Cell 3）**：統一鎖定 `peak_alignment_layer`，以中心化高維向量計算成對距離與同層 PCA 3D / UMAP 3D 投影圖。
3. **三層雙向 Activation Steering（Cell 4）**：由 Python 正負風格樣本提取方向向量，於中性 Java 開放式方法前綴上對三層靶點（`crossover` / `peak_alignment` / `late_control`）進行雙向 $\alpha \in [-0.4, +0.4]$ 掃描，同步量化去註解函數式分數、命令式迴圈數與可編譯性（`.class` 產物驗證）。

---

## 實驗環境與依賴

- **硬體環境**：NVIDIA DGX Spark（GB10 GPU / CUDA Unified Memory，`linux-arm64`），推論預設採用 `bfloat16` 與 `sdpa`。
- **Python 環境（`llm-tools` Conda 環境）**：
  - Python 3.12、`torch`、`transformers`
  - 數值與降維：`numpy`、`scipy`、`scikit-learn`、`umap-learn`、`pandas`
  - 視覺化：`plotly`、`matplotlib`（在無頭 ARM64 環境下自動作為靜態 `.png` 匯出後備）
- **Java 編譯器**：JDK（`javac`）；`parallel` / `debiased` 語料庫嚴格以 `-source 8 -target 8` 驗證，Cell 4 Steering 生成碼則放寬為 Java 8 以上皆可編譯並確認實際產出 `.class`。
- **本地模型**：從本地目錄載入預先下載好的模型（例如 `/data/llm-models/hf/` 下的 `Qwen3-1.7B`、`Mistral-Small-24B-Instruct-2501` 等；CLI 與 Notebook 各自獨立設定路徑）。

---

## 兩種實驗執行方式

> 目前實驗流程與參數仍在持續調整中，以下兩種入口共用 [`src/pipeline.py`](src/pipeline.py) 核心管線：

### 1. 互動式單模型實驗（Notebook）
適合反覆調整單一實驗步驟（例如切換 `STEER_LAYER`、微調 `ALPHAS`、檢視互動式 3D 流形圖），模型在 Cell 1 只會載入一次：
- 開啟並執行 [`notebooks/manifold_isomorphism_lab.ipynb`](notebooks/manifold_isomorphism_lab.ipynb)

### 2. 自動化多模型批次實驗（CLI）
適合固定流程的跨模型比較與參數掃描。`--models`（或 `--model`）為**必填參數**（無預設模型清單），模型根目錄可透過 `--hf-root` 或環境變數 `HF_LOCAL_ROOT` 獨立指定：

```bash
conda run -n llm-tools python scripts/run_batch_experiments.py \
    --models Qwen3-1.7B Qwen3-4B Qwen3-4B-Instruct-2507 \
    --hf-root /data/llm-models/hf \
    --tag baseline
```

執行結果會以批次與模型雙層隔離寫入 `outputs/run_YYYYMMDD_HHMMSS[_<tag>]/`，包含各模型的 `.csv` / `.json` / `.md` / `.png` / `.html`、批次配置快照 `run_config.json`（含 `schema_version`）、產物清單 `manifest.json`，以及跨模型總表 `cross_model_summary.{csv,md}`。

---

## 與分析／簡報 Repo（`llm-geo-iso`）的介面契約與資產歸屬

本專案作為實驗產出端（Producer），與下游分析與簡報庫 [`JunliXiao/llm-geo-iso`](https://github.com/JunliXiao/llm-geo-iso)（Consumer）以 [`docs/OUTPUT_CONTRACT.md`](docs/OUTPUT_CONTRACT.md) 作為顯性資料介面契約（目前 `schema_version: "1.0"`）：

- **`corpus/`（Single Source of Truth）**：由本專案維護，`llm-geo-iso/corpus/` 由下游執行 `java tools/SyncSharedAssets.java` 單向同步取得。
- **`docs/`（唯讀副本）**：研究規格、方法論、實證發現與契約文件以 `llm-geo-iso/docs/` 為唯一編輯來源，請勿於本專案直接手改，改由 `llm-geo-iso/tools/SyncSharedAssets.java` 單向同步更新。

---

## 目錄結構

```text
├── README.md                          # Project overview & usage (English)
├── README.zh-TW.md                    # 專案總覽與使用說明（繁體中文）
├── docs/
│   ├── MANIFOLD_EXPERIMENT_SPEC.md    # 機制同構性理論與實驗規格書（單向同步自 llm-geo-iso）
│   ├── METHODOLOGY_GUIDE.md           # 實驗方法論與高維幾何直覺白話指南（單向同步自 llm-geo-iso）
│   ├── EMPIRICAL_FINDINGS.md          # 跨模型實證發現與機制案例分析報告（單向同步自 llm-geo-iso）
│   └── OUTPUT_CONTRACT.md             # 雙 Repo 實驗產物資料介面契約（schema_version 1.0）
├── corpus/                            # parallel / debiased / steering 測試語料（Source of Truth）
├── src/                               # hooks, geometry_metrics, pipeline 核心模組
├── scripts/                           # build_debiased_corpus, verify_corpus, audit_corpus_leakage, run_batch_experiments, eval_steering_correctness
├── notebooks/                         # manifold_isomorphism_lab.ipynb 互動實驗室
└── outputs/                           # 依 run_id / model_name 隔離的實驗輸出
```

## Credits

銳力科技股份有限公司
