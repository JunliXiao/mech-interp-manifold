# Mech-Interp Manifold: Cross-Lingual Geometric Isomorphism Lab

本專案為 **Mechanistic Interpretability（機制可解釋性）假說驗證實驗**，探討大型語言模型（LLM）內部是否對「語意等價但語法相異的程式語言（Python 3.13 vs. Java 8）」建構出跨語言同構（Isomorphic）的高維幾何流形，並驗證是否能透過非侵入式 Activation Steering 進行跨語言風格遷移。

核心實驗包含三個模組（詳細理論與規格參見 [docs/MANIFOLD_EXPERIMENT_SPEC.md](docs/MANIFOLD_EXPERIMENT_SPEC.md)）：
1. **幾何對齊（Cell 2）**：計算原始命名（`parallel`）與 AST 去識別化（`debiased`）語料的逐層 Linear CKA 與 Orthogonal Procrustes Disparity。
2. **流形同構與檢索（Cell 3）**：計算高維成對餘弦相似度、歐氏距離、跨語言 Top-1 最近鄰命中率，並輸出 PCA 3D 與 UMAP 3D 投影圖。
3. **跨語言 Activation Steering（Cell 4）**：由 Python 正負風格樣本提取方向向量，於 Java 8 開放式方法前綴生成時進行多 $\alpha$ 掃描，並以去註解關鍵字計分與 `javac -source 8 -target 8`（含 `.class` 產物確認）驗證可編譯性。

---

## 實驗環境與依賴

- **硬體環境**：NVIDIA DGX Spark（GB10 GPU / CUDA Unified Memory，`linux-arm64`），推論預設採用 `bfloat16` 與 `sdpa`。
- **Python 環境（`llm-tools` Conda 環境）**：
  - Python 3.12、`torch`、`transformers`
  - 數值與降維：`numpy`、`scipy`、`scikit-learn`、`umap-learn`、`pandas`
  - 視覺化：`plotly`、`matplotlib`（在無頭 ARM64 環境下自動作為靜態 `.png` 匯出後備）
- **Java 編譯器**：JDK（`javac`，以 `-source 8 -target 8` 驗證生成程式碼是否可實際編譯產出 `.class`）。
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

執行結果會以批次與模型雙層隔離寫入 `outputs/run_YYYYMMDD_HHMMSS[_<tag>]/`，包含各模型的 `.csv` / `.json` / `.md` / `.png` / `.html`、批次配置快照 `run_config.json`，以及跨模型總表 `cross_model_summary.{csv,md}`。

---

## 目錄結構

```text
├── README.md                          # 專案總覽與使用說明
├── docs/
│   └── MANIFOLD_EXPERIMENT_SPEC.md    # 實驗設計與規格文件
├── corpus/                            # parallel / debiased / steering 測試語料
├── src/                               # hooks, geometry_metrics, pipeline 核心模組
├── scripts/                           # build_debiased_corpus, verify_corpus, run_batch_experiments
├── notebooks/                         # manifold_isomorphism_lab.ipynb 互動實驗室
└── outputs/                           # 依 run_id / model_name 隔離的實驗輸出
```
