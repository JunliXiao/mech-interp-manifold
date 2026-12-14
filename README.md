[English](README.md) | [繁體中文](README.zh-TW.md)

# Mech-Interp Manifold: Cross-Lingual Geometric Isomorphism Lab

A **Mechanistic Interpretability** experiment suite investigating whether Large Language Models (LLMs) construct cross-lingually isomorphic high-dimensional manifolds for semantically equivalent code across distinct programming languages (**Python 3.13 vs. Java 8**), and whether non-invasive **Activation Steering** can transfer coding style causally across languages.

- **Project Page**: *Coming Soon* (a concise illustrated write-up serving as the primary research narrative)
- **Live Interactive Presentation (GitHub Pages)**: [https://junlixiao.github.io/llm-geo-iso/presentation/index.html?lang=en](https://junlixiao.github.io/llm-geo-iso/presentation/index.html?lang=en)
- **Analysis, Archive & Presentation Repo**: [JunliXiao/llm-geo-iso](https://github.com/JunliXiao/llm-geo-iso)
- **Conceptual Groundwork & Related Work**: [JunliXiao/exploitable-isomorphism](https://github.com/JunliXiao/exploitable-isomorphism)

> **Documentation Language Note**: Detailed lab notes and the data contract under `docs/` are maintained in **Traditional Chinese** only (`MANIFOLD_EXPERIMENT_SPEC.md`, `METHODOLOGY_GUIDE.md`, `EMPIRICAL_FINDINGS.md`, `OUTPUT_CONTRACT.md`) to avoid bilingual doc drift.

The core pipeline comprises three modules:
1. **Mean-Centered Retrieval & Geometric Alignment (Cell 2)**: Applies layer-wise mean-centering to both raw (`parallel`) and AST-debiased (`debiased`) corpora, computing bidirectional Top-1 / Top-3 retrieval, Q1–Q4 quadrant cosine similarities, subset error bands, per-problem hit heatmaps, and Thin-QR Procrustes / CKA, while automatically selecting three downstream anchor layers.
2. **Same-Layer Low-Dimensional Manifold Visualization (Cell 3)**: Locks to `peak_alignment_layer` to compute pairwise distances on mean-centered high-dimensional representations and render same-layer 3D PCA / UMAP projections.
3. **Three-Layer Bidirectional Activation Steering (Cell 4)**: Extracts a steering vector from Python loop vs. functional contrast pairs and injects it into neutral Java open-ended method prefixes across three target layers (`crossover` / `peak_alignment` / `late_control`) over $\alpha \in [-0.4, +0.4]$, quantifying comment-stripped functional scores, imperative loop counts, and `javac` compilability (verifying `.class` emission).

---

## Environment & Dependencies

- **Hardware**: NVIDIA DGX Spark (GB10 GPU / CUDA Unified Memory, `linux-arm64`), defaulting to `bfloat16` and `sdpa` inference.
- **Python (`llm-tools` Conda environment)**:
  - Python 3.12, `torch`, `transformers`
  - Numerics & dimensionality reduction: `numpy`, `scipy`, `scikit-learn`, `umap-learn`, `pandas`
  - Visualization: `plotly`, `matplotlib` (automatic static `.png` fallback on headless ARM64)
- **Java Compiler**: JDK (`javac`); `parallel` / `debiased` corpora are strictly verified with `-source 8 -target 8`, while Cell 4 steering outputs allow Java 8+ compilation with verified `.class` output.
- **Local Models**: Loaded from a local Hugging Face directory (e.g., `/data/llm-models/hf/` containing `Qwen3-1.7B`, `Mistral-Small-24B-Instruct-2501`, etc.; CLI and Notebook configure paths independently).

---

## Running Experiments

> Both entry points share the same core pipeline in [`src/pipeline.py`](src/pipeline.py):

### 1. Interactive Single-Model Lab (Notebook)
Best for iterating on individual steps (adjusting `STEER_LAYER`, tuning `ALPHAS`, inspecting interactive 3D manifolds) while loading model weights only once in Cell 1:
- Open and run [`notebooks/manifold_isomorphism_lab.ipynb`](notebooks/manifold_isomorphism_lab.ipynb)

### 2. Automated Multi-Model Batch Runner (CLI)
Best for reproducible cross-model comparisons and parameter sweeps. `--models` (or `--model`) is **required** (no default model list); specify the model root via `--hf-root` or `HF_LOCAL_ROOT`:

```bash
conda run -n llm-tools python scripts/run_batch_experiments.py \
    --models Qwen3-1.7B Qwen3-4B Qwen3-4B-Instruct-2507 \
    --hf-root /data/llm-models/hf \
    --tag baseline
```

Outputs are isolated by batch and model under `outputs/run_YYYYMMDD_HHMMSS[_<tag>]/`, containing per-model `.csv` / `.json` / `.md` / `.png` / `.html` artifacts, a batch config snapshot `run_config.json` (with `schema_version` and provenance), an artifact index `manifest.json`, and `cross_model_summary.{csv,md}`.

---

## Cross-Repo Data Contract & Asset Ownership (`llm-geo-iso`)

This repository acts as the experiment **Producer**, paired with [`JunliXiao/llm-geo-iso`](https://github.com/JunliXiao/llm-geo-iso) (**Consumer**) via an explicit data contract in [`docs/OUTPUT_CONTRACT.md`](docs/OUTPUT_CONTRACT.md) *(in Traditional Chinese; currently `schema_version: "1.0"`)*:

- **`corpus/` (Single Source of Truth)**: Maintained in this repository; `llm-geo-iso/corpus/` is synced one-way by running `java tools/SyncSharedAssets.java` downstream.
- **`docs/` (Read-Only Mirror)**: Detailed lab notes and the data contract are edited exclusively in `llm-geo-iso/docs/`; do not edit them directly here—sync updates one-way via `llm-geo-iso/tools/SyncSharedAssets.java`.

---

## Directory Structure

```text
├── README.md                          # Project overview & usage (English)
├── README.zh-TW.md                    # 專案總覽與使用說明（繁體中文）
├── docs/                              # Detailed lab notes & data contract (in Traditional Chinese; one-way synced from llm-geo-iso)
│   ├── MANIFOLD_EXPERIMENT_SPEC.md    # Theoretical hypotheses & experiment specification
│   ├── METHODOLOGY_GUIDE.md           # Methodology & high-dimensional geometry intuition guide
│   ├── EMPIRICAL_FINDINGS.md          # Cross-model empirical findings & mechanistic case studies
│   └── OUTPUT_CONTRACT.md             # Cross-repo output data contract (schema_version 1.0)
├── corpus/                            # parallel / debiased / steering corpora (Source of Truth)
├── src/                               # hooks, geometry_metrics, pipeline core modules
├── scripts/                           # build_debiased_corpus, verify_corpus, audit_corpus_leakage, run_batch_experiments, eval_steering_correctness
├── notebooks/                         # manifold_isomorphism_lab.ipynb interactive lab
└── outputs/                           # Experiment outputs isolated by run_id / model_name
```

## Credits

Regulus Technologies
