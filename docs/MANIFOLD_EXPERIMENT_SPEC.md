# 實驗設計規格書：跨程式語言隱空間之幾何流形同構性驗證
**Experiment Specification: Geometric Manifold Isomorphism Across Programming Languages in LLMs**

- **目標執行環境**：NVIDIA DGX Spark (Unified Memory Architecture, `bfloat16` 推論環境)
- **開發與協作工具**：Antigravity CLI + Jupyter Notebook
- **核心驗證假說**：幾何流形假說（Geometric Manifold Hypothesis）與結構同構性（Structural Isomorphism）

---

## 1. 研究背景與核心假說

### 1.1 理論動機
線性表徵假說（Linear Representation Hypothesis, LRH）主張原子概念在語言模型的殘差流（Residual Stream）中表現為一維線性方向；進階的**幾何流形假說**進一步認為，具備連續狀態轉移、層級結構或演算法拓撲的概念，在經過 MLP 層非線性變換並投影回殘差流（Latent Space）後，會組織成具備特定幾何形狀與拓撲結構的低維流形（Manifold）。

### 1.2 待驗證猜想
儘管 **Python 3.13** 與 **Java 8** 在表面語法（Syntax）、型別系統宣告與關鍵字上存在顯著差異，但 LLM 之所以能展現極強的跨語言類比與程式碼生成能力，是因為模型在中後層隱空間中剝離了表面語法雜訊，將**計算邏輯等價、資料結構同構的程式映射到了幾何形狀高度一致（甚至重疊）的流形子空間**上。

---

## 2. 模型配置與多架構相容規範（Model Configuration）

### 2.1 本地 Hugging Face 模型路徑佔位符
所有程式碼與 Notebook 必須從統一配置區塊讀取本地模型路徑，嚴禁硬編碼單一模型名稱：

```python
from pathlib import Path

# [USER CONFIG] 請填入 DGX Spark 本地存放 Hugging Face 模型的根目錄與目標模型資料夾名稱
HF_LOCAL_ROOT = Path("/path/to/your/local/hf_models")  # <-- Placeholder: 修改為實際掛載路徑
TARGET_MODEL_NAME = "Qwen3.5-4B"                       # <-- Placeholder: 切換目標模型資料夾

# 適用之本地 Causal LM 候選清單（排除 embed / reranker 模型）：
# - 快速迭代與 Base vs. Instruct 對照: "Qwen3-1.7B", "Qwen3-4B", "Qwen3-4B-Instruct-2507", "Qwen3.5-4B"
# - 中大型主力架構對照: "Gemma-3-TAIDE-12b-Chat-2602", "Mistral-Small-24B-Instruct-2501"
# - 大規模量化對照 (僅建議用於只讀觀測): "Qwen2.5-72B-Instruct-AWQ"
MODEL_PATH = HF_LOCAL_ROOT / TARGET_MODEL_NAME
```

### 2.2 跨架構 Transformer 層級自動解析器
由於本地候選模型涵蓋 Qwen3 / Qwen3.5、Mistral 與 Gemma-3（`Gemma3ForConditionalGeneration`），`src/hooks.py` 必須實作動態層級解析函式 `resolve_transformer_layers(model)`，依序探測以下屬性路徑並回傳 `nn.ModuleList`：
1. `model.model.layers`（適用於標準 Qwen2.5 / Qwen3 / Qwen3.5 / Mistral 架構）
2. `model.language_model.model.layers` 或 `model.language_model.layers`（適用於 Gemma-3 多模態包裝架構）
3. 若皆不符合則拋出明確 `AttributeError` 並印出模型頂層模組結構以利除錯。

---

## 3. 平行語料庫設計與動態擴充規範（Corpus Engineering Spec）

本專案採用 **Convention over Configuration（慣例優於配置）** 的目錄結構。所有實驗腳本必須透過動態掃描資料夾取得樣本配對，確保未來新增題目或遷移軸向時，無需修改主程式即可自動納入實驗。

### 3.1 嚴格語言版本限制（Language Version Guardrails）
語料生成時必須嚴格鎖定目標語言版本特性，**嚴禁混用跨版本語法**：

| 維度 | Python 3.13 規範 | Java 8 (JDK 1.8) 規範 |
| :--- | :--- | :--- |
| **型別標註** | 必須使用現代內建泛型（如 `list[int]`, `dict[str, float]`, `X \| None`），禁止舊版 `typing.List` / `Optional`。 | 必須顯式宣告完整型別，**嚴禁使用 `var`**（Java 10+ 特性）。 |
| **集合初始化** | 標準字面量 `[1, 2, 3]`、`{"a": 1}` 或推導式。 | 使用 `Arrays.asList(...)` 或傳統 `new ArrayList<>()`，**嚴禁使用 `List.of()` / `Map.of()`**（Java 9+ 特性）。 |
| **資料結構定義** | 可使用 `@dataclass(frozen=True)` 或標準 `class`。 | 使用標準 POJO（`private final` 欄位 + 建構子 + Getter），**嚴禁使用 `record`**（Java 14+ 特性）。 |
| **控制流與非同步** | 可使用 `match / case`、`async / await`（`asyncio`）。 | 使用傳統 `switch` 語句（無箭頭表達式）、`CompletableFuture` 與 Java 8 `Stream` API / Lambda。 |

### 3.2 規模、正確性與實務忠實度
1. **程式碼規模**：每個獨立演算法或設計模式的實作長度控制在 **100 至 200 行之間，絕對上限不超過 300 行**（含必要註解與資料結構定義）。
2. **實務忠實度**：拒絕過於簡化的玩具片段。必須包含完整的邊界條件檢查、異常處理（或錯誤狀態回傳）與清晰的模組劃分。
3. **執行正確性**：所有程式碼在送入 LLM 抽取激活值前，必須通過 `scripts/verify_corpus.py` 的靜態檢查（行數、禁用語法掃描）與真實執行器驗證（`python3.13` 執行與 `javac -source 8 -target 8` 編譯測試）。

### 3.3 資料規格一致性、無副作用與冪等性（Idempotency）
1. **統一資料契約（Unified Data Schema）**：同一題目（相同檔名主幹 `<topic_id>`）的 Python 3.13 與 Java 8 實作，其輸入資料結構、內部狀態轉移邏輯、邊界行為與最終輸出格式必須完全等價。
2. **零副作用（Zero Side Effects）**：嚴禁檔案讀寫（File I/O）、網路請求、標準輸出列印（除非作為純字串回傳）、系統時鐘依賴（`time.now()`）或未指定種子的隨機數（Unseeded Random）。
3. **嚴格冪等性（Strict Idempotency）**：所有函式與類別方法必須是確定性的（Deterministic），在相同輸入狀態下反覆執行 $N$ 次，皆產生完全相同的輸出結果且不污染外部狀態。

### 3.4 初始語料題庫規劃（支援動態擴充）
- **目錄 A：基礎平行集（`corpus/parallel/python_313/<topic>.py` 與 `corpus/parallel/java_8/<topic>.java`）**
  初始建立以下 12 組平行樣本，腳本自動依 `<topic>` 檔名取交集配對：
  1. `dijkstra_shortest_path`（帶優先佇列的最短路徑演算法）
  2. `lru_cache`（雙向鏈結串列 + 雜湊表實作之 $O(1)$ 快取淘汰）
  3. `topological_sort_kahn`（有向無環圖拓撲排序與環檢測）
  4. `token_bucket_rate_limiter`（基於時間戳記參數傳入的純函數式令牌桶限流器）
  5. `trie_prefix_tree`（字典樹插入、精確查詢與前綴匹配）
  6. `consistent_hashing_ring`（一致性雜湊環與虛擬節點映射）
  7. `state_machine_order_workflow`（電商訂單有限狀態機與合法轉移校驗）
  8. `strategy_discount_engine`（策略模式實現多層級折扣計算引擎）
  9. `observer_event_bus`（記憶體內同步事件匯流排與訂閱分發）
  10. `merkle_tree_verifier`（雜湊樹建構與數據完整性證明驗證）
  11. `interval_merger`（重疊區間合併與排程衝突檢測）
  12. `json_ast_tokenizer`（簡易遞迴下降詞法與語法分析器）
- **目錄 B：去識別化對照組（`corpus/debiased/`）**
  透過 AST 轉換腳本（Python 內建 `ast` 模組 + Java 詞法替換器），自動讀取 `corpus/parallel/` 並將所有變數名、函式名、類別名替換為無語意代號（如 `fn_01`, `var_a`, `StructX`），排除模型僅依賴「相同英文單字表面匹配」造成的偽高相似度。
- **目錄 C：可擴充對比特徵集（`corpus/steering/<axis_name>/`）**
  採用插件式目錄結構，每個遷移軸向（`<axis_name>`）包含三個子目錄：
  - `source_neg_py313/`（基準風格樣本，例如命令式 `for` 迴圈）
  - `source_pos_py313/`（目標風格樣本，例如宣告式 `map/filter/reduce` 管線）
  - `target_prompts_java8/`（待誘導轉換的 Java 8 基準程式碼片段）
  初始建立 **`imperative_vs_functional`** 軸向（8 對 Python 3.13 對比樣本 + 4 個 Java 8 測試 Prompt），未來新增軸向（如 `sync_vs_async`）只需建立新資料夾，Notebook 會自動列出所有可用軸向供選擇或批次執行。

---

## 4. 單一 Jupyter Notebook 系統架構藍圖

所有實驗整合於單一 Notebook（`notebooks/manifold_isomorphism_lab.ipynb`）中，利用 DGX Spark 的統一記憶體架構，**模型僅載入一次**，各 Cell 共享記憶體中的殘差流張量。

### Cell 1：配置中心、模型載入與非侵入式 Hook 引擎
- 讀取 `MODEL_PATH` 並以 `torch.bfloat16` 載入模型與 Tokenizer（自動適配 Qwen / Mistral / Gemma-3 層級結構）。
- **Token 對齊策略（Anchor Alignment）**：
  - 在每段程式碼末尾附加統一的結構化收斂標記（例如 `\n// [END_LOGIC_BLOCK]`），精準抽取該 Anchor Token 在每一層 Transformer Block 輸出後（Post-MLP Residual Stream）的隱藏向量 $h_l \in \mathbb{R}^{d_{model}}$。
- **記憶體衛生（Memory Hygiene）**：所有抽取皆包覆於 `with torch.no_grad():`，Hook 內部立即執行 `.detach().cpu()`，回傳 shape 為 `[num_samples, num_layers, d_model]` 的張量。

### Cell 2：實驗一 — 跨語言表徵幾何對齊（Linear CKA & Orthogonal Procrustes）
- 動態掃描 `corpus/parallel/` 與 `corpus/debiased/` 中所有成對題目。
- 針對每一層 $l \in [0, L-1]$：
  1. 計算 $X_{\text{Py}}^{(l)}$ 與 $X_{\text{Java}}^{(l)}$ 的 **Linear CKA** 相似度。
  2. 對兩組點雲進行中心化與 Frobenius 範數歸一化後，透過 SVD 求解最佳正交旋轉矩陣 $R^* = \arg\min_{R^T R = I} \Vert{} X_{\text{Py}}^{(l)} R - X_{\text{Java}}^{(l)} \Vert{}_F$，計算 **Procrustes Disparity（普氏幾何偏差度）**。
- **高維 Orthogonal Procrustes 計算優化（Thin-QR 共同子空間等價投影）**：
  - **效能瓶頸**：在 LLM 表徵分析中，隱藏維度遠大於樣本數（$d \gg N$，例如 12B 模型 $d = 3840$、24B 模型 $d = 5120$，而樣本數 $N = 12$）。若直接對 $[N, d]$ 矩陣呼叫 `scipy.linalg.orthogonal_procrustes(X_n, Y_n)`，其內部會對 $d \times d$ 矩陣執行完整 CPU SVD，單層複雜度高達 $O(d^3)$（12B 模型 48 層 × 2 組語料共 96 次 SVD 需耗時約 9 分鐘）。
  - **等價降維推導**：在 `src/geometry_metrics.py` 的 `procrustes_disparity()` 中，當 $d > 2N$ 時，先將歸一化後的點雲轉置水平拼接為 $W = [X_n^\top, Y_n^\top] \in \mathbb{R}^{d \times 2N}$，並執行 Thin-QR 分解 $W = Q U$ 取得 $2N$ 維共同正交基底 $Q \in \mathbb{R}^{d \times 2N}$（滿足 $Q^\top Q = I_{2N}$），再投影為低維座標 $\tilde{X} = X_n Q \in \mathbb{R}^{N \times 2N}$ 與 $\tilde{Y} = Y_n Q \in \mathbb{R}^{N \times 2N}$。
  - **數學等價性**：由於 $X_n$ 與 $Y_n$ 的所有列向量皆完全落於 $\text{col}(Q)$ 內，有 $X_n = \tilde{X} Q^\top$ 與 $Y_n = \tilde{Y} Q^\top$；正交基底轉換保持 Frobenius 範數及互協方差矩陣 $Y_n^\top X_n = Q(\tilde{Y}^\top \tilde{X})Q^\top$ 的全部非零奇異值完全不變，因此：
    $$\min_{R \in O(d)} \Vert X_n R - Y_n \Vert_F = \min_{\tilde{R} \in O(2N)} \Vert \tilde{X}\tilde{R} - \tilde{Y} \Vert_F$$
  - **效益與精度**：每層複雜度由 $O(d^3)$ 降至 $O(dN^2 + N^3)$（12B 模型 Cell 2 由 ~9 分鐘縮短至 <1 秒），且透過殘差範數 $\Vert \tilde{X}\tilde{R}^* - \tilde{Y} \Vert_F$ 直接求值可避免數值相消，與全維度 SVD 誤差小於 $10^{-12}$（當 $d \le 2N$ 時則自動退回直接計算）。
- 繪製 `Layer 0 -> Layer L` 的雙指標演化曲線（並排比較「原始命名組」與「去識別化命名組」）。

### Cell 3：實驗三 — 低維流形視覺化與特徵軌道追蹤（PCA / UMAP 3D）
- 自動選取 Cell 2 中 CKA 相似度最高的關鍵中間層（或允許手動指定層數）。
- 針對跨語言平行樣本與多步驟演算法狀態切片，執行 `PCA(n_components=3)` 與 `UMAP(n_components=3, metric='cosine')`。
- 使用 `plotly.express.scatter_3d` 繪製可互動旋轉的 3D 流形圖：以**顏色區分演算法題目／執行狀態**，以**形狀區分程式語言（圓點=Python 3.13，菱形=Java 8）**，並為成對樣本繪製虛線連接線以直觀呈現高維空間中的幾何距離。

### Cell 4：實驗二 — 語法－語意解耦之跨語言向量算術（Cross-Lingual Activation Steering）
- 動態掃描 `corpus/steering/<axis_name>/`（預設執行 `imperative_vs_functional`）。
- **提取 Steering Vector**：僅使用 Python 3.13 的正負風格樣本對，在目標中間層計算歸一化平均差值向量 $\Delta v = \text{normalize}(\mu_{\text{pos}} - \mu_{\text{neg}})$。
- **跨語言因果注入（Causal Injection）**：輸入 `target_prompts_java8/` 中的 Java 8 命令式程式碼，在推論生成階段於指定層掛載 Hook：`h_l' = h_l + alpha * delta_v`（掃描係數 $\alpha \in [0.0, 0.5, 1.0, 1.5, 2.0]$）。
- **自動化評估**：統計生成結果中目標特徵關鍵字（如 `.stream()`, `.filter()`, `.map()`, `.collect()`）的出現頻率變化，計算相對於基準輸出的 **KL 散度（KL Divergence）**，並將生成的 Java 8 片段送入 `javac` 驗證語法可編譯性。

---

## 5. 建議專案目錄結構與 Antigravity CLI 執行步驟

```text
mech-interp-manifold/
├── MANIFOLD_EXPERIMENT_SPEC.md       # 本實驗設計規格書
├── corpus/
│   ├── parallel/
│   │   ├── python_313/               # 動態掃描之 Python 3.13 平行實作 (<topic>.py)
│   │   └── java_8/                   # 動態掃描之 Java 8 平行實作 (<topic>.java)
│   ├── debiased/                     # 由腳本自動生成之去識別化命名版本
│   └── steering/
│       └── imperative_vs_functional/ # 可擴充之跨語言遷移軸向目錄
│           ├── source_neg_py313/
│           ├── source_pos_py313/
│           └── target_prompts_java8/
├── scripts/
│   ├── build_debiased_corpus.py      # AST 自動化去識別化命名腳本
│   └── verify_corpus.py              # 驗證行數(100-300行)、禁用語法、Py3.13 執行與 javac 8 編譯
├── src/
│   ├── hooks.py                      # 多架構層級解析、Forward Hook 與 Anchor Token 抽取模組
│   └── geometry_metrics.py           # Linear CKA、Orthogonal Procrustes 與 Steering 評估函式
└── notebooks/
    └── manifold_isomorphism_lab.ipynb # 整合實驗一、二、三之主實驗 Notebook
```

scripts/build_debiased_corpus.py 需同時支援 CLI 執行與模組匯入（提供冪等函式 sync_debiased_corpus()，依檔案 Hash 或 mtime 僅針對新增／異動檔案執行增量 AST 轉換），並於 manifold_isomorphism_lab.ipynb 的 Cell 2 開頭自動呼叫該函式以確保語料庫即時同步。

### 建議交給 Antigravity CLI (`Flash 3.8 - High`) 的分階段指令順序
1. **Phase 1（基礎設施與驗證器）**：請 CLI 依據本規格書建立目錄結構，並先實作 `scripts/verify_corpus.py` 與 `scripts/build_debiased_corpus.py`。
2. **Phase 2（語料生成與自檢閉環）**：分批生成 `corpus/parallel/`（12 組）與 `corpus/steering/imperative_vs_functional/`（8 對 + 4 測試題），每次生成後立刻執行 `python3.13 scripts/verify_corpus.py`，確保全部通過行數限制、Java 8 編譯與冪等性測試後，再執行 `build_debiased_corpus.py`。
3. **Phase 3（核心引擎與 Notebook）**：實作 `src/hooks.py`、`src/geometry_metrics.py` 與 `notebooks/manifold_isomorphism_lab.ipynb`，並使用本地 `Qwen3-1.7B` 跑通完整 Notebook 的冒煙測試（Smoke Test）。