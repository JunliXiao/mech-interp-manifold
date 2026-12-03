"""
src/pipeline.py — 多模型批次執行與結構化實驗輸出引擎

將原本分散於 Notebook Cell 1~4 的核心流程封裝為可重用的模組化管線，
供 CLI 批次腳本（scripts/run_batch_experiments.py）與互動式 Notebook 共用。

輸出目錄結構：
    outputs/
    └── run_YYYYMMDD_HHMMSS[_<tag>]/
        ├── run_config.json
        ├── cross_model_summary.csv
        ├── cross_model_summary.md
        └── <model_name>/
            ├── alignment_layerwise.csv / .json
            ├── alignment_report.md
            ├── alignment_curves.png / .html
            ├── manifold_pairs.csv / .json
            ├── manifold_umap3d_L<layer>.png / .html
            ├── manifold_pca3d_L<layer>.png / .html
            ├── manifold_umap3d_debiased_L<layer>.png / .html
            ├── manifold_pca3d_debiased_L<layer>.png / .html
            ├── steering_<axis_name>.csv / .json / .md
            └── error.log  (僅失敗時產生)
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from src.geometry_metrics import (
        AlignmentResult,
        FUNCTIONAL_JAVA_KEYWORDS,
        compute_alignment,
        compute_paired_highd_metrics,
        compute_steering_vector,
        evaluate_steering_sweep,
        pca_3d,
        select_key_layer,
        umap_3d,
    )
    from src.hooks import (
        ANCHOR_JAVA,
        ANCHOR_PYTHON,
        extract_residual_stream,
        resolve_transformer_layers,
    )
except ImportError:
    from geometry_metrics import (
        AlignmentResult,
        FUNCTIONAL_JAVA_KEYWORDS,
        compute_alignment,
        compute_paired_highd_metrics,
        compute_steering_vector,
        evaluate_steering_sweep,
        pca_3d,
        select_key_layer,
        umap_3d,
    )
    from hooks import (
        ANCHOR_JAVA,
        ANCHOR_PYTHON,
        extract_residual_stream,
        resolve_transformer_layers,
    )

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ===========================================================================
# 1. 配置與語料封裝
# ===========================================================================

@dataclass
class ExperimentConfig:
    """多模型批次實驗之統一配置。"""
    hf_local_root: Path = Path("/data/llm-models/hf")
    corpus_root: Path = field(default_factory=lambda: PROJECT_ROOT / "corpus")
    outputs_root: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    steering_axis: str = "imperative_vs_functional"
    alphas: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)
    max_new_tokens: int = 160
    batch_size: int = 8
    dtype_name: str = "bfloat16"
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    run_tag: str = ""
    umap_random_state: int = 42

    @property
    def torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping.get(self.dtype_name, torch.bfloat16)


@dataclass
class CorpusBundle:
    """跨所有模型共用的文字語料包（批次開始前僅同步與讀取一次）。"""
    topics_raw: list[str]
    py_raw: list[str]
    java_raw: list[str]
    topics_deb: list[str]
    py_deb: list[str]
    java_deb: list[str]
    steering_axis: str
    steering_neg_texts: list[str]
    steering_pos_texts: list[str]
    steering_target_prompts: list[tuple[str, str]]  # (prompt_id, prompt_text)


def load_paired_corpus(root: Path) -> tuple[list[str], list[str], list[str]]:
    """掃描 root/python_313/*.py 與 root/java_8/*.java，以 stem 取交集回傳。"""
    py_dir = root / "python_313"
    java_dir = root / "java_8"
    py_stems = {f.stem: f for f in py_dir.glob("*.py")}
    java_stems = {f.stem: f for f in java_dir.glob("*.java")}
    topics = sorted(set(py_stems) & set(java_stems))

    py_codes = [py_stems[t].read_text(encoding="utf-8") for t in topics]
    java_codes = [java_stems[t].read_text(encoding="utf-8") for t in topics]
    return topics, py_codes, java_codes


def load_corpus_bundle(
    corpus_root: Path,
    steering_axis: str = "imperative_vs_functional",
    sync_debiased: bool = True,
) -> CorpusBundle:
    """
    載入並（可選）同步去識別化語料，供整個批次的所有模型共用。
    """
    corpus_root = Path(corpus_root)
    if sync_debiased:
        scripts_dir = str(PROJECT_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        try:
            from build_debiased_corpus import sync_debiased_corpus
            sync_debiased_corpus(corpus_root=corpus_root)
        except Exception as exc:
            logger.warning("sync_debiased_corpus 失敗（將沿用現有 debiased 檔案）：%s", exc)

    topics_raw, py_raw, java_raw = load_paired_corpus(corpus_root / "parallel")
    topics_deb, py_deb, java_deb = load_paired_corpus(corpus_root / "debiased")

    axis_dir = corpus_root / "steering" / steering_axis
    neg_files = sorted((axis_dir / "source_neg_py313").glob("*.py"))
    pos_files = sorted((axis_dir / "source_pos_py313").glob("*.py"))
    tgt_files = sorted((axis_dir / "target_prompts_java8").glob("*.java"))

    if not neg_files or not pos_files or not tgt_files:
        raise FileNotFoundError(
            f"Steering 語料不完整（{axis_dir}）："
            f"source_neg_py313={len(neg_files)}, "
            f"source_pos_py313={len(pos_files)}, "
            f"target_prompts_java8={len(tgt_files)}"
        )

    neg_texts = [f.read_text(encoding="utf-8") for f in neg_files]
    pos_texts = [f.read_text(encoding="utf-8") for f in pos_files]
    target_prompts = [(f.stem, f.read_text(encoding="utf-8")) for f in tgt_files]

    logger.info(
        "語料載入完成：parallel=%d, debiased=%d, steering(%s): neg=%d, pos=%d, targets=%d",
        len(topics_raw), len(topics_deb), steering_axis,
        len(neg_texts), len(pos_texts), len(target_prompts),
    )

    return CorpusBundle(
        topics_raw=topics_raw,
        py_raw=py_raw,
        java_raw=java_raw,
        topics_deb=topics_deb,
        py_deb=py_deb,
        java_deb=java_deb,
        steering_axis=steering_axis,
        steering_neg_texts=neg_texts,
        steering_pos_texts=pos_texts,
        steering_target_prompts=target_prompts,
    )


# ===========================================================================
# 2. 共用工具：模型載入、維度偵測、圖表匯出、顯存監控
# ===========================================================================

def generate_run_id(run_tag: str = "") -> str:
    """產生唯一的實驗批次識別碼：run_YYYYMMDD_HHMMSS[_<tag>]。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean_tag = run_tag.strip().replace(" ", "_")
    return f"run_{ts}_{clean_tag}" if clean_tag else f"run_{ts}"


def resolve_d_model(model: torch.nn.Module, fallback_dim: int | None = None) -> int:
    """跨架構取得模型殘差流隱藏維度（相容 Qwen / Mistral / Gemma-3 text_config）。"""
    cfg = getattr(model, "config", None)
    candidates = []
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None:
            candidates.extend([
                getattr(text_cfg, "hidden_size", None),
                getattr(text_cfg, "d_model", None),
            ])
        candidates.extend([
            getattr(cfg, "hidden_size", None),
            getattr(cfg, "d_model", None),
        ])
    for val in candidates:
        if isinstance(val, int) and val > 0:
            return val
    if fallback_dim is not None:
        return int(fallback_dim)
    return 0


def load_model_and_tokenizer(
    model_path: Path,
    model_name: str,
    config: ExperimentConfig,
) -> tuple[Any, torch.nn.Module]:
    """
    載入 Tokenizer 與 Model（沿用第一階段優化策略：bfloat16 + SDPA；
    30B 以下直接 .to(device)，大型/量化模型使用 device_map='auto'）。
    """
    if not model_path.exists():
        raise FileNotFoundError(f"模型路徑不存在：{model_path}")

    logger.info("[%s] 載入 Tokenizer：%s", model_name, model_path)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

    load_kwargs: dict[str, Any] = dict(
        dtype=config.torch_dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    use_device_map = any(k in model_name.upper() for k in ("72B", "AWQ", "GPTQ"))
    if use_device_map:
        logger.info("[%s] 載入大型/量化模型（device_map='auto', SDPA）...", model_name)
        load_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs).eval()
    else:
        logger.info("[%s] 載入模型（%s, SDPA, device=%s）...", model_name, config.dtype_name, config.device)
        model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs).to(config.device).eval()

    return tokenizer, model


def log_gpu_memory(stage: str) -> dict[str, float]:
    """記錄目前 CUDA 記憶體使用量（MB），供批次防 OOM 監控。"""
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0}
    alloc = torch.cuda.memory_allocated() / (1024 ** 2)
    resv = torch.cuda.memory_reserved() / (1024 ** 2)
    logger.info("[GPU Memory | %s] allocated=%.1f MB | reserved=%.1f MB", stage, alloc, resv)
    return {"allocated_mb": round(alloc, 1), "reserved_mb": round(resv, 1)}


def _save_plotly_figure(
    fig: go.Figure,
    base_path: Path,
    *,
    scale: int = 2,
    width: int | None = None,
    height: int | None = None,
    fallback_png_fn: Any = None,
) -> tuple[Path, Path | None]:
    """
    同時輸出互動式 .html 與靜態 .png（scale=2）。
    若 kaleido / headless Chromium 在無頭或 ARM64 環境失敗，
    優先退回 fallback_png_fn（matplotlib Agg 高解析度匯出），若仍失敗則僅保留 .html，絕不中斷實驗。
    """
    html_path = base_path.with_suffix(".html")
    png_path = base_path.with_suffix(".png")

    fig.write_html(str(html_path), include_plotlyjs="cdn")

    try:
        write_kwargs: dict[str, Any] = {"scale": scale}
        if width is not None:
            write_kwargs["width"] = width
        if height is not None:
            write_kwargs["height"] = height
        fig.write_image(str(png_path), **write_kwargs)
        return html_path, png_path
    except Exception as exc:
        logger.warning("Plotly/Kaleido 靜態圖匯出失敗（%s），嘗試使用 matplotlib 後備繪圖：%s", png_path.name, exc)
        if fallback_png_fn is not None:
            try:
                fallback_png_fn(png_path)
                logger.info("已透過 matplotlib 產生靜態圖：%s", png_path.name)
                return html_path, png_path
            except Exception as fb_exc:
                logger.warning("matplotlib 後備匯出亦失敗（已保留 %s）：%s", html_path.name, fb_exc)
        return html_path, None


def _render_alignment_png_matplotlib(
    png_path: Path,
    align_raw: AlignmentResult,
    align_deb: AlignmentResult,
    model_name: str,
) -> None:
    """matplotlib Agg 後備繪製 Cell 2 雙指標逐層對齊圖。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = list(range(align_raw.num_layers))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    ax1.plot(layers, align_raw.cka_scores, "-o", color="#1f77b4", markersize=3.5, label="CKA — parallel")
    ax1.plot(layers, align_deb.cka_scores, "--o", color="#1f77b4", markersize=3.5, alpha=0.8, label="CKA — debiased")
    ax1.axvline(align_raw.best_cka_layer, color="orange", linestyle=":", linewidth=1.5,
                label=f"raw best @ L{align_raw.best_cka_layer}")
    ax1.set_title("Linear CKA (Higher = More Aligned)")
    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel("Linear CKA")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(layers, align_raw.disparities, "-o", color="#d62728", markersize=3.5, label="Disp — parallel")
    ax2.plot(layers, align_deb.disparities, "--o", color="#d62728", markersize=3.5, alpha=0.8, label="Disp — debiased")
    ax2.set_title("Procrustes Disparity (Lower = More Aligned)")
    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel("Procrustes Disparity")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(f"Cross-Lingual Geometric Alignment — {model_name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render_manifold_3d_png_matplotlib(
    png_path: Path,
    topics: Sequence[str],
    coords_py: np.ndarray,
    coords_java: np.ndarray,
    *,
    method_label: str,
    corpus_variant: str,
    layer_idx: int,
    model_name: str,
) -> None:
    """matplotlib Agg 後備繪製 Cell 3 3D 流形散點與跨語言配對連線圖。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(9.5, 6.5), dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    for i in range(len(topics)):
        ax.plot(
            [coords_py[i, 0], coords_java[i, 0]],
            [coords_py[i, 1], coords_java[i, 1]],
            [coords_py[i, 2], coords_java[i, 2]],
            color="gray", linestyle="--", linewidth=0.9, alpha=0.5,
        )

    ax.scatter(
        coords_py[:, 0], coords_py[:, 1], coords_py[:, 2],
        c="#1f77b4", marker="o", s=45, label="Python 3.13", depthshade=False,
    )
    ax.scatter(
        coords_java[:, 0], coords_java[:, 1], coords_java[:, 2],
        c="#d62728", marker="D", s=45, label="Java 8", depthshade=False,
    )

    for i, topic in enumerate(topics):
        ax.text(coords_py[i, 0], coords_py[i, 1], coords_py[i, 2], f" {topic}", fontsize=6.5, alpha=0.85)

    ax.set_xlabel(f"{method_label}-1")
    ax.set_ylabel(f"{method_label}-2")
    ax.set_zlabel(f"{method_label}-3")
    ax.set_title(f"3D Manifold ({method_label}) — {model_name} | {corpus_variant} | L{layer_idx}", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# 3. Cell 2：跨語言表徵幾何對齊（計算 + 繪圖 + 結構化匯出）
# ===========================================================================

def build_alignment_figure(
    align_raw: AlignmentResult,
    align_deb: AlignmentResult,
    model_name: str,
) -> go.Figure:
    """建立 Cell 2 雙指標逐層對齊圖（Linear CKA & Procrustes Disparity）。"""
    layers = list(range(align_raw.num_layers))
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Linear CKA（越高越對齊）",
            "Procrustes Disparity（越低越對齊）",
        ),
    )

    # 原始命名（實線）
    fig.add_trace(
        go.Scatter(
            x=layers, y=align_raw.cka_scores.tolist(),
            mode="lines+markers", name="CKA — parallel",
            line=dict(color="#1f77b4", width=2, dash="solid"),
            marker=dict(size=5),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=layers, y=align_raw.disparities.tolist(),
            mode="lines+markers", name="Disp — parallel",
            line=dict(color="#d62728", width=2, dash="solid"),
            marker=dict(size=5),
        ),
        row=1, col=2,
    )

    # 去識別化（虛線）
    fig.add_trace(
        go.Scatter(
            x=layers, y=align_deb.cka_scores.tolist(),
            mode="lines+markers", name="CKA — debiased",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            marker=dict(size=5),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=layers, y=align_deb.disparities.tolist(),
            mode="lines+markers", name="Disp — debiased",
            line=dict(color="#d62728", width=2, dash="dash"),
            marker=dict(size=5),
        ),
        row=1, col=2,
    )

    # 標記 parallel best CKA 層
    fig.add_vline(
        x=align_raw.best_cka_layer,
        line_dash="dot", line_color="orange",
        annotation_text=f"raw best @ L{align_raw.best_cka_layer}",
        annotation_position="top left",
        row=1, col=1,
    )

    fig.update_xaxes(title_text="Layer Index", row=1, col=1)
    fig.update_xaxes(title_text="Layer Index", row=1, col=2)
    fig.update_yaxes(title_text="Linear CKA", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Procrustes Disparity", row=1, col=2)
    fig.update_layout(
        title=f"跨語言表徵幾何對齊演化曲線 — {model_name}",
        height=480,
        width=1100,
        legend=dict(orientation="h", y=-0.22, yanchor="bottom"),
    )
    return fig


def run_cell2_alignment(
    X_raw_py: torch.Tensor,
    X_raw_java: torch.Tensor,
    X_deb_py: torch.Tensor,
    X_deb_java: torch.Tensor,
    *,
    run_id: str,
    model_name: str,
    num_layers: int,
    d_model: int,
    model_out_dir: Path,
) -> dict[str, Any]:
    """
    執行 Cell 2：計算 parallel & debiased 逐層對齊指標，輸出 CSV / JSON / MD / PNG / HTML。
    """
    align_raw = compute_alignment(X_raw_py, X_raw_java)
    align_deb = compute_alignment(X_deb_py, X_deb_java)

    denom = max(num_layers - 1, 1)
    records: list[dict[str, Any]] = []

    for l_idx in range(num_layers):
        rel_depth = float(l_idx / denom)
        records.append({
            "run_id": run_id,
            "model": model_name,
            "num_layers": int(num_layers),
            "d_model": int(d_model),
            "corpus_variant": "parallel",
            "layer_idx": int(l_idx),
            "rel_depth": round(rel_depth, 6),
            "linear_cka": float(align_raw.cka_scores[l_idx]),
            "procrustes_disparity": float(align_raw.disparities[l_idx]),
            "is_best_cka_layer": bool(l_idx == align_raw.best_cka_layer),
            "cka_drop_vs_parallel": 0.0,
        })

    for l_idx in range(num_layers):
        rel_depth = float(l_idx / denom)
        drop = float(align_raw.cka_scores[l_idx] - align_deb.cka_scores[l_idx])
        records.append({
            "run_id": run_id,
            "model": model_name,
            "num_layers": int(num_layers),
            "d_model": int(d_model),
            "corpus_variant": "debiased",
            "layer_idx": int(l_idx),
            "rel_depth": round(rel_depth, 6),
            "linear_cka": float(align_deb.cka_scores[l_idx]),
            "procrustes_disparity": float(align_deb.disparities[l_idx]),
            "is_best_cka_layer": bool(l_idx == align_deb.best_cka_layer),
            "cka_drop_vs_parallel": drop,
        })

    df_align = pd.DataFrame(records)
    csv_path = model_out_dir / "alignment_layerwise.csv"
    json_path = model_out_dir / "alignment_layerwise.json"
    md_path = model_out_dir / "alignment_report.md"

    df_align.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    mean_drop = float(np.mean(align_raw.cka_scores - align_deb.cka_scores))
    raw_best_rel = align_raw.best_cka_layer / denom
    deb_best_rel = align_deb.best_cka_layer / denom

    md_lines = [
        f"# 跨語言表徵幾何對齊報告 — `{model_name}`",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **模型架構**: `num_layers={num_layers}`, `d_model={d_model}`",
        f"- **語料題目數**: `parallel={align_raw.num_samples}`, `debiased={align_deb.num_samples}`",
        "",
        "## 核心摘要指標",
        "",
        "| 語料變體 | Best CKA Layer | Relative Depth | Max Linear CKA | Min Procrustes Disparity |",
        "| :--- | :---: | :---: | :---: | :---: |",
        (
            f"| `parallel` | L{align_raw.best_cka_layer} | {raw_best_rel:.3f} | "
            f"{align_raw.cka_scores.max():.4f} | {align_raw.disparities.min():.4f} |"
        ),
        (
            f"| `debiased` | L{align_deb.best_cka_layer} | {deb_best_rel:.3f} | "
            f"{align_deb.cka_scores.max():.4f} | {align_deb.disparities.min():.4f} |"
        ),
        "",
        f"- **平均命名依賴度 (`mean(raw_cka - deb_cka)`)**: `{mean_drop:+.4f}`",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    fig = build_alignment_figure(align_raw, align_deb, model_name)
    html_path, png_path = _save_plotly_figure(
        fig,
        model_out_dir / "alignment_curves",
        scale=2,
        width=1100,
        height=480,
        fallback_png_fn=lambda p: _render_alignment_png_matplotlib(p, align_raw, align_deb, model_name),
    )

    return {
        "align_raw": align_raw,
        "align_deb": align_deb,
        "df": df_align,
        "fig": fig,
        "files": {
            "csv": csv_path,
            "json": json_path,
            "md": md_path,
            "html": html_path,
            "png": png_path,
        },
    }


# ===========================================================================
# 4. Cell 3：低維流形（PCA 3D & UMAP 3D）與高維成對幾何
# ===========================================================================

def build_manifold_3d_figure(
    topics: Sequence[str],
    coords_py: np.ndarray,
    coords_java: np.ndarray,
    *,
    method_label: str,
    corpus_variant: str,
    layer_idx: int,
    model_name: str,
) -> go.Figure:
    """建立單一 3D 流形散點與跨語言配對連線圖（支援 PCA 或 UMAP）。"""
    fig = go.Figure()

    # 成對連線（灰色虛線）
    line_x: list[float | None] = []
    line_y: list[float | None] = []
    line_z: list[float | None] = []
    for i in range(len(topics)):
        line_x.extend([float(coords_py[i, 0]), float(coords_java[i, 0]), None])
        line_y.extend([float(coords_py[i, 1]), float(coords_java[i, 1]), None])
        line_z.extend([float(coords_py[i, 2]), float(coords_java[i, 2]), None])

    fig.add_trace(
        go.Scatter3d(
            x=line_x, y=line_y, z=line_z,
            mode="lines",
            name="Cross-lingual Pair",
            line=dict(color="rgba(120, 120, 120, 0.45)", width=2, dash="dash"),
            hoverinfo="none",
        )
    )

    # Python 點雲
    fig.add_trace(
        go.Scatter3d(
            x=coords_py[:, 0].tolist(),
            y=coords_py[:, 1].tolist(),
            z=coords_py[:, 2].tolist(),
            mode="markers+text",
            name="Python 3.13",
            text=list(topics),
            textposition="top center",
            textfont=dict(size=9),
            marker=dict(size=6, color="#1f77b4", symbol="circle", opacity=0.9),
            hovertemplate="<b>%{text}</b><br>Lang: Python<br>(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
        )
    )

    # Java 點雲
    fig.add_trace(
        go.Scatter3d(
            x=coords_java[:, 0].tolist(),
            y=coords_java[:, 1].tolist(),
            z=coords_java[:, 2].tolist(),
            mode="markers",
            name="Java 8",
            text=list(topics),
            marker=dict(size=6, color="#d62728", symbol="diamond", opacity=0.9),
            hovertemplate="<b>%{text}</b><br>Lang: Java<br>(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
        )
    )

    fig.update_layout(
        title=(
            f"3D 流形投影（{method_label}）— {model_name} | "
            f"{corpus_variant} | Layer {layer_idx}"
        ),
        scene=dict(
            xaxis_title=f"{method_label}-1",
            yaxis_title=f"{method_label}-2",
            zaxis_title=f"{method_label}-3",
        ),
        height=620,
        width=960,
        legend=dict(orientation="h", y=-0.08, yanchor="bottom"),
    )
    return fig


def run_cell3_manifold(
    X_raw_py: torch.Tensor,
    X_raw_java: torch.Tensor,
    topics_raw: Sequence[str],
    align_raw: AlignmentResult,
    X_deb_py: torch.Tensor,
    X_deb_java: torch.Tensor,
    topics_deb: Sequence[str],
    align_deb: AlignmentResult,
    *,
    run_id: str,
    model_name: str,
    num_layers: int,
    d_model: int,
    model_out_dir: Path,
    umap_random_state: int = 42,
) -> dict[str, Any]:
    """
    執行 Cell 3：
      1. 計算 parallel 與 debiased 在 best_cka 與 mid 層的高維成對幾何指標 + PCA 3D + UMAP 3D 座標，
         輸出 manifold_pairs.csv / .json。
      2. 輸出 parallel 與 debiased 兩個語料在各自 best_cka 層的 UMAP 3D 與 PCA 3D 圖表（.png + .html）。
    """
    denom = max(num_layers - 1, 1)
    records: list[dict[str, Any]] = []
    figures: dict[str, go.Figure] = {}
    saved_files: dict[str, Path | None] = {}

    variants = [
        ("parallel", X_raw_py, X_raw_java, list(topics_raw), align_raw),
        ("debiased", X_deb_py, X_deb_java, list(topics_deb), align_deb),
    ]

    for variant_name, X_py, X_java, topics, align in variants:
        n_topics = len(topics)
        layer_specs = [
            ("best_cka", select_key_layer(align, "best_cka")),
            ("mid", select_key_layer(align, "mid")),
        ]

        for layer_role, layer_idx in layer_specs:
            rel_depth = float(layer_idx / denom)
            py_l = X_py[:, layer_idx, :].detach().cpu().numpy()
            ja_l = X_java[:, layer_idx, :].detach().cpu().numpy()

            # 高維成對幾何指標
            hd = compute_paired_highd_metrics(py_l, ja_l)

            # 聯合降維（Python + Java 共同投影到同一 3D 座標系）
            joint = np.vstack([py_l, ja_l])
            pca_joint = pca_3d(joint)
            pca_py, pca_ja = pca_joint[:n_topics], pca_joint[n_topics:]

            n_neighbors = min(8, max(2, joint.shape[0] - 2))
            umap_joint = umap_3d(
                joint,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric="cosine",
                random_state=umap_random_state,
            )
            umap_py, umap_ja = umap_joint[:n_topics], umap_joint[n_topics:]

            for idx, topic_id in enumerate(topics):
                records.append({
                    "run_id": run_id,
                    "model": model_name,
                    "num_layers": int(num_layers),
                    "d_model": int(d_model),
                    "corpus_variant": variant_name,
                    "layer_idx": int(layer_idx),
                    "layer_role": layer_role,
                    "rel_depth": round(rel_depth, 6),
                    "topic_id": topic_id,
                    "highd_cosine_sim": float(hd.cosine_sims[idx]),
                    "highd_euclidean_dist": float(hd.euclidean_dists[idx]),
                    "is_top1_cross_lingual_nn": bool(hd.is_top1_nn[idx]),
                    "umap_py_x": float(umap_py[idx, 0]),
                    "umap_py_y": float(umap_py[idx, 1]),
                    "umap_py_z": float(umap_py[idx, 2]),
                    "umap_java_x": float(umap_ja[idx, 0]),
                    "umap_java_y": float(umap_ja[idx, 1]),
                    "umap_java_z": float(umap_ja[idx, 2]),
                    "pca_py_x": float(pca_py[idx, 0]),
                    "pca_py_y": float(pca_py[idx, 1]),
                    "pca_py_z": float(pca_py[idx, 2]),
                    "pca_java_x": float(pca_ja[idx, 0]),
                    "pca_java_y": float(pca_ja[idx, 1]),
                    "pca_java_z": float(pca_ja[idx, 2]),
                })

            # 為 parallel 與 debiased 的 best_cka 層皆輸出 PCA 3D 與 UMAP 3D 圖表
            if layer_role == "best_cka":
                suffix = "" if variant_name == "parallel" else "_debiased"

                fig_umap = build_manifold_3d_figure(
                    topics, umap_py, umap_ja,
                    method_label="UMAP",
                    corpus_variant=variant_name,
                    layer_idx=layer_idx,
                    model_name=model_name,
                )
                umap_key = f"umap_{variant_name}"
                figures[umap_key] = fig_umap
                u_html, u_png = _save_plotly_figure(
                    fig_umap,
                    model_out_dir / f"manifold_umap3d{suffix}_L{layer_idx}",
                    scale=2, width=960, height=620,
                    fallback_png_fn=lambda p, t=topics, py=umap_py, ja=umap_ja, v=variant_name, l=layer_idx: (
                        _render_manifold_3d_png_matplotlib(
                            p, t, py, ja,
                            method_label="UMAP", corpus_variant=v, layer_idx=l, model_name=model_name,
                        )
                    ),
                )
                saved_files[f"{umap_key}_html"] = u_html
                saved_files[f"{umap_key}_png"] = u_png

                fig_pca = build_manifold_3d_figure(
                    topics, pca_py, pca_ja,
                    method_label="PCA",
                    corpus_variant=variant_name,
                    layer_idx=layer_idx,
                    model_name=model_name,
                )
                pca_key = f"pca_{variant_name}"
                figures[pca_key] = fig_pca
                p_html, p_png = _save_plotly_figure(
                    fig_pca,
                    model_out_dir / f"manifold_pca3d{suffix}_L{layer_idx}",
                    scale=2, width=960, height=620,
                    fallback_png_fn=lambda p, t=topics, py=pca_py, ja=pca_ja, v=variant_name, l=layer_idx: (
                        _render_manifold_3d_png_matplotlib(
                            p, t, py, ja,
                            method_label="PCA", corpus_variant=v, layer_idx=l, model_name=model_name,
                        )
                    ),
                )
                saved_files[f"{pca_key}_html"] = p_html
                saved_files[f"{pca_key}_png"] = p_png

    df_manifold = pd.DataFrame(records)
    csv_path = model_out_dir / "manifold_pairs.csv"
    json_path = model_out_dir / "manifold_pairs.json"
    df_manifold.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    saved_files["csv"] = csv_path
    saved_files["json"] = json_path

    return {
        "df": df_manifold,
        "figures": figures,
        "files": saved_files,
    }


# ===========================================================================
# 5. Cell 4：跨語言 Activation Steering 掃描（計算 + 結構化匯出 + 報表）
# ===========================================================================

def run_cell4_steering(
    model: torch.nn.Module,
    tokenizer: Any,
    corpus: CorpusBundle,
    *,
    steer_layer: int,
    run_id: str,
    model_name: str,
    num_layers: int,
    d_model: int,
    config: ExperimentConfig,
    model_out_dir: Path,
) -> dict[str, Any]:
    """
    執行 Cell 4：提取 Steering Vector 並對所有目標 Java Prompt 進行 Batch alpha 掃描，
    輸出 steering_<axis>.csv（不含程式碼換行文字）、.json（完整含生成文字）、.md（人工檢視報告）。
    """
    logger.info("[%s] Cell 4：抽取 Steering 正負樣本殘差流 (batch_size=%d)...", model_name, config.batch_size)
    X_neg = extract_residual_stream(
        model, tokenizer, corpus.steering_neg_texts,
        ANCHOR_PYTHON, device=config.device, batch_size=config.batch_size,
    )
    X_pos = extract_residual_stream(
        model, tokenizer, corpus.steering_pos_texts,
        ANCHOR_PYTHON, device=config.device, batch_size=config.batch_size,
    )
    delta_v = compute_steering_vector(X_pos, X_neg, layer=steer_layer)
    rel_depth = float(steer_layer / max(num_layers - 1, 1))

    full_records: list[dict[str, Any]] = []
    csv_records: list[dict[str, Any]] = []

    for prompt_id, prompt_text in corpus.steering_target_prompts:
        logger.info("[%s] Steering 掃描 prompt=%s (layer=%d)", model_name, prompt_id, steer_layer)
        sweep = evaluate_steering_sweep(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_text,
            delta_v=delta_v,
            layer_idx=steer_layer,
            alphas=config.alphas,
            max_new_tokens=config.max_new_tokens,
            device=config.device,
            keywords=FUNCTIONAL_JAVA_KEYWORDS,
        )

        for r in sweep:
            base_row: dict[str, Any] = {
                "run_id": run_id,
                "model": model_name,
                "num_layers": int(num_layers),
                "d_model": int(d_model),
                "axis_name": corpus.steering_axis,
                "steer_layer": int(steer_layer),
                "rel_depth": round(rel_depth, 6),
                "prompt_id": prompt_id,
                "alpha": float(r.alpha),
                "functional_score_raw": int(r.functional_score_raw),
                "functional_score_code_only": int(r.functional_score_code_only),
                "unique_functional_apis": int(r.unique_functional_apis),
                "compilable": bool(r.compilable),
                "has_class_artifact": bool(r.has_class_artifact),
                "generated_tokens": int(r.generated_tokens),
                "is_truncated": bool(r.is_truncated),
                **{f"kw:{k}": int(v) for k, v in r.functional_counts.items()},
            }
            csv_records.append(base_row)
            full_records.append({
                **base_row,
                "compile_message": r.compile_message,
                "generated_text": r.generated_text,
            })

    # 清理 Steering 暫存張量
    del X_neg, X_pos, delta_v

    axis_name = corpus.steering_axis
    csv_path = model_out_dir / f"steering_{axis_name}.csv"
    json_path = model_out_dir / f"steering_{axis_name}.json"
    md_path = model_out_dir / f"steering_{axis_name}.md"

    df_csv = pd.DataFrame(csv_records)
    df_csv.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(
        json.dumps(full_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 撰寫人工檢視 Markdown 報告
    md_lines = [
        "# Cross-Lingual Activation Steering 評估報告",
        "",
        f"- **Run ID**: `{run_id}`",
        f"- **目標模型**: `{model_name}` (`num_layers={num_layers}`, `d_model={d_model}`)",
        f"- **Steering 軸向**: `{axis_name}`",
        f"- **注入層級**: `Layer {steer_layer}` (`rel_depth={rel_depth:.3f}`)",
        f"- **掃描係數**: `{list(config.alphas)}`",
        f"- **MAX_NEW_TOKENS**: `{config.max_new_tokens}`",
        "",
        "---",
        "",
    ]

    for prompt_id, _ in corpus.steering_target_prompts:
        md_lines.append(f"## Prompt: `{prompt_id}`\n")
        p_rows = [row for row in full_records if row["prompt_id"] == prompt_id]
        for row in p_rows:
            comp_str = "✅ 通過" if row["compilable"] else "❌ 失敗"
            trunc_str = "⚠️ 截斷" if row["is_truncated"] else "正常結束"
            md_lines.append(
                f"### $\\alpha = {row['alpha']}$ "
                f"(純程式分數: {row['functional_score_code_only']} | "
                f"原始分數: {row['functional_score_raw']} | "
                f"不重複 API: {row['unique_functional_apis']} | "
                f"javac: {comp_str} | tokens: {row['generated_tokens']} / {trunc_str})\n"
            )
            if not row["compilable"] and row["compile_message"]:
                md_lines.append(f"**編譯訊息:**\n```text\n{row['compile_message']}\n```\n")
            md_lines.append(f"**生成程式碼:**\n```java\n{row['generated_text']}\n```\n")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "df": df_csv,
        "full_records": full_records,
        "files": {
            "csv": csv_path,
            "json": json_path,
            "md": md_path,
        },
    }


# ===========================================================================
# 6. 單模型完整管線（Cell 1 -> Cell 2 -> Cell 3 -> Cell 4 + 強制釋放顯存）
# ===========================================================================

def run_single_model_pipeline(
    model_name: str,
    run_dir: Path,
    config: ExperimentConfig,
    corpus: CorpusBundle,
    *,
    run_id: str | None = None,
    return_figures: bool = False,
) -> dict[str, Any]:
    """
    針對單一模型依序執行 Cell 1~4 並將完整結果寫入 `run_dir/<model_name>/`。
    無論成功或失敗，皆於 finally 區塊強制解除張量與模型參照並釋放 CUDA 快取。
    """
    resolved_run_id = run_id or run_dir.name
    model_out_dir = run_dir / model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(config.hf_local_root) / model_name

    model = None
    tokenizer = None
    X_raw_py = None
    X_raw_java = None
    X_deb_py = None
    X_deb_java = None

    log_gpu_memory(f"{model_name} before_load")
    try:
        tokenizer, model = load_model_and_tokenizer(model_path, model_name, config)
        layers = resolve_transformer_layers(model)
        num_layers = len(layers)

        # Cell 1：殘差流抽取
        logger.info("[%s] Cell 1：抽取 parallel 殘差流 (batch_size=%d)...", model_name, config.batch_size)
        X_raw_py = extract_residual_stream(
            model, tokenizer, corpus.py_raw, ANCHOR_PYTHON,
            device=config.device, batch_size=config.batch_size,
        )
        X_raw_java = extract_residual_stream(
            model, tokenizer, corpus.java_raw, ANCHOR_JAVA,
            device=config.device, batch_size=config.batch_size,
        )

        logger.info("[%s] Cell 1：抽取 debiased 殘差流 (batch_size=%d)...", model_name, config.batch_size)
        X_deb_py = extract_residual_stream(
            model, tokenizer, corpus.py_deb, ANCHOR_PYTHON,
            device=config.device, batch_size=config.batch_size,
        )
        X_deb_java = extract_residual_stream(
            model, tokenizer, corpus.java_deb, ANCHOR_JAVA,
            device=config.device, batch_size=config.batch_size,
        )

        d_model = resolve_d_model(model, fallback_dim=int(X_raw_py.shape[-1]))
        logger.info("[%s] 模型維度：num_layers=%d, d_model=%d", model_name, num_layers, d_model)
        log_gpu_memory(f"{model_name} after_cell1")

        # Cell 2：跨語言幾何對齊
        logger.info("[%s] Cell 2：計算 Linear CKA & Procrustes Disparity...", model_name)
        cell2 = run_cell2_alignment(
            X_raw_py, X_raw_java, X_deb_py, X_deb_java,
            run_id=resolved_run_id,
            model_name=model_name,
            num_layers=num_layers,
            d_model=d_model,
            model_out_dir=model_out_dir,
        )

        # Cell 3：低維流形（PCA + UMAP）與高維成對幾何
        logger.info("[%s] Cell 3：計算高維成對指標與 PCA/UMAP 3D 流形...", model_name)
        cell3 = run_cell3_manifold(
            X_raw_py, X_raw_java, corpus.topics_raw, cell2["align_raw"],
            X_deb_py, X_deb_java, corpus.topics_deb, cell2["align_deb"],
            run_id=resolved_run_id,
            model_name=model_name,
            num_layers=num_layers,
            d_model=d_model,
            model_out_dir=model_out_dir,
            umap_random_state=config.umap_random_state,
        )

        # Cell 4：Activation Steering 掃描
        steer_layer = cell2["align_raw"].best_cka_layer
        logger.info("[%s] Cell 4：執行 Activation Steering 掃描 (layer=%d)...", model_name, steer_layer)
        cell4 = run_cell4_steering(
            model, tokenizer, corpus,
            steer_layer=steer_layer,
            run_id=resolved_run_id,
            model_name=model_name,
            num_layers=num_layers,
            d_model=d_model,
            config=config,
            model_out_dir=model_out_dir,
        )
        log_gpu_memory(f"{model_name} after_cell4")

        result_payload: dict[str, Any] = {
            "status": "success",
            "model": model_name,
            "num_layers": num_layers,
            "d_model": d_model,
            "model_out_dir": model_out_dir,
            "cell2_df": cell2["df"],
            "cell3_df": cell3["df"],
            "cell4_df": cell4["df"],
        }
        if return_figures:
            result_payload["cell2_fig"] = cell2["fig"]
            result_payload["cell3_figures"] = cell3["figures"]
        return result_payload

    finally:
        # 關鍵防 OOM 步驟：解除參照並強制清空 CUDA 快取
        del model, tokenizer
        del X_raw_py, X_raw_java, X_deb_py, X_deb_java
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_gpu_memory(f"{model_name} after_cleanup")


# ===========================================================================
# 7. 批次級跨模型總表自動彙整（aggregate_run_summary）
# ===========================================================================

def aggregate_run_summary(run_dir: Path) -> pd.DataFrame:
    """
    掃描 run_dir 下所有成功模型的 Cell 2 / Cell 3 / Cell 4 CSV 檔案，
    自動彙整並輸出 cross_model_summary.csv 與 cross_model_summary.md。
    """
    run_dir = Path(run_dir)
    config_path = run_dir / "run_config.json"

    steering_axis = "imperative_vs_functional"
    candidate_models: list[str] = []
    if config_path.exists():
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
        steering_axis = cfg_data.get("steering_axis", steering_axis)
        status_map = cfg_data.get("status_by_model", {})
        for m in cfg_data.get("target_models", []):
            if status_map.get(m, "success") == "success":
                candidate_models.append(m)
    else:
        candidate_models = sorted(p.name for p in run_dir.iterdir() if p.is_dir())

    summary_rows: list[dict[str, Any]] = []

    for model_name in candidate_models:
        mdir = run_dir / model_name
        align_csv = mdir / "alignment_layerwise.csv"
        manifold_csv = mdir / "manifold_pairs.csv"
        steer_csv = mdir / f"steering_{steering_axis}.csv"

        if not (align_csv.exists() and manifold_csv.exists() and steer_csv.exists()):
            logger.warning("略過模型 %s：缺少必要的 CSV 輸出檔案。", model_name)
            continue

        df_a = pd.read_csv(align_csv)
        df_m = pd.read_csv(manifold_csv)
        df_s = pd.read_csv(steer_csv)

        run_id = str(df_a["run_id"].iloc[0])
        num_layers = int(df_a["num_layers"].iloc[0])
        d_model = int(df_a["d_model"].iloc[0])

        # --- 實驗一：幾何對齊峰值 ---
        a_raw = df_a[df_a["corpus_variant"] == "parallel"]
        a_deb = df_a[df_a["corpus_variant"] == "debiased"]

        raw_best_row = a_raw.loc[a_raw["linear_cka"].idxmax()]
        deb_best_row = a_deb.loc[a_deb["linear_cka"].idxmax()]
        mean_cka_drop = float(a_deb["cka_drop_vs_parallel"].mean())

        # --- 實驗三：高維流形同構檢索（取 best_cka 層） ---
        m_raw = df_m[(df_m["corpus_variant"] == "parallel") & (df_m["layer_role"] == "best_cka")]
        m_deb = df_m[(df_m["corpus_variant"] == "debiased") & (df_m["layer_role"] == "best_cka")]

        raw_top1_acc = float(m_raw["is_top1_cross_lingual_nn"].mean())
        deb_top1_acc = float(m_deb["is_top1_cross_lingual_nn"].mean())
        raw_mean_cos = float(m_raw["highd_cosine_sim"].mean())
        deb_mean_cos = float(m_deb["highd_cosine_sim"].mean())

        # --- 實驗二：跨語言 Steering 成效與穩定性 ---
        baseline_df = df_s[df_s["alpha"] == 0.0]
        baseline_score_mean = (
            float(baseline_df["functional_score_code_only"].mean())
            if len(baseline_df) > 0
            else float(df_s["functional_score_code_only"].mean())
        )

        # 在 compilable == True 條件下，尋找平均 functional_score_code_only 最高的 alpha
        comp_df = df_s[df_s["compilable"] == True]  # noqa: E712
        if len(comp_df) > 0:
            per_alpha_comp_score = comp_df.groupby("alpha")["functional_score_code_only"].mean()
            best_alpha = float(per_alpha_comp_score.idxmax())
            best_alpha_all = df_s[df_s["alpha"] == best_alpha]
            best_score_mean = float(per_alpha_comp_score.loc[best_alpha])
            best_compile_rate = float(best_alpha_all["compilable"].mean())
        else:
            best_alpha = 0.0
            best_score_mean = 0.0
            best_compile_rate = 0.0

        overall_trunc_rate = float(df_s["is_truncated"].mean())

        summary_rows.append({
            "run_id": run_id,
            "model": model_name,
            "num_layers": num_layers,
            "d_model": d_model,
            "raw_best_cka_layer": int(raw_best_row["layer_idx"]),
            "raw_best_cka_rel_depth": round(float(raw_best_row["rel_depth"]), 4),
            "raw_max_cka": round(float(raw_best_row["linear_cka"]), 4),
            "raw_min_disparity": round(float(a_raw["procrustes_disparity"].min()), 4),
            "deb_best_cka_layer": int(deb_best_row["layer_idx"]),
            "deb_best_cka_rel_depth": round(float(deb_best_row["rel_depth"]), 4),
            "deb_max_cka": round(float(deb_best_row["linear_cka"]), 4),
            "deb_min_disparity": round(float(a_deb["procrustes_disparity"].min()), 4),
            "mean_cka_drop_debiased": round(mean_cka_drop, 4),
            "raw_top1_nn_accuracy": round(raw_top1_acc, 4),
            "deb_top1_nn_accuracy": round(deb_top1_acc, 4),
            "raw_mean_highd_cosine_sim": round(raw_mean_cos, 4),
            "deb_mean_highd_cosine_sim": round(deb_mean_cos, 4),
            "baseline_func_score_mean": round(baseline_score_mean, 4),
            "best_steered_alpha": best_alpha,
            "best_steered_func_score_mean": round(best_score_mean, 4),
            "best_steered_compile_rate": round(best_compile_rate, 4),
            "overall_truncation_rate": round(overall_trunc_rate, 4),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = run_dir / "cross_model_summary.csv"
    summary_md = run_dir / "cross_model_summary.md"

    df_summary.to_csv(summary_csv, index=False, encoding="utf-8")

    # 撰寫 Markdown 總覽表
    md_lines = [
        f"# 跨模型批次實驗總覽報告 (`{run_dir.name}`)",
        "",
        f"- **成功彙整模型數**: `{len(summary_rows)}`",
        f"- **Steering 軸向**: `{steering_axis}`",
        "",
    ]
    if len(df_summary) > 0:
        cols = list(df_summary.columns)
        md_lines.append("| " + " | ".join(cols) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, row in df_summary.iterrows():
            vals = [str(row[c]) for c in cols]
            md_lines.append("| " + " | ".join(vals) + " |")
    else:
        md_lines.append("> ⚠️ 本批次無成功完成的模型紀錄。")
    md_lines.append("")

    summary_md.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("跨模型總表已產出：%s 與 %s", summary_csv, summary_md)
    return df_summary


# ===========================================================================
# 8. 多模型批次遍歷主控函式（run_batch_experiments）
# ===========================================================================

def run_batch_experiments(
    target_models: Sequence[str],
    config: ExperimentConfig | None = None,
    *,
    run_id: str | None = None,
) -> tuple[Path, pd.DataFrame]:
    """
    多模型批次執行入口：
      1. 建立 outputs/<run_id>/ 並同步載入一次共用語料
      2. 逐一執行模型（含錯誤隔離與 error.log 記錄、finally 釋放顯存）
      3. 寫入完整 run_config.json
      4. 自動彙整 cross_model_summary.csv / .md
    """
    cfg = config or ExperimentConfig()
    resolved_run_id = run_id or generate_run_id(cfg.run_tag)
    run_dir = Path(cfg.outputs_root) / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now().isoformat(timespec="seconds")
    corpus = load_corpus_bundle(
        cfg.corpus_root,
        steering_axis=cfg.steering_axis,
        sync_debiased=True,
    )

    status_by_model: dict[str, str] = {m: "pending" for m in target_models}

    def _write_run_config(finished_at: str | None = None) -> None:
        snapshot = {
            "run_id": resolved_run_id,
            "started_at": started_at,
            "finished_at": finished_at,
            "hf_local_root": str(cfg.hf_local_root),
            "target_models": list(target_models),
            "parallel_topics_count": len(corpus.topics_raw),
            "debiased_topics_count": len(corpus.topics_deb),
            "steering_axis": cfg.steering_axis,
            "alphas": list(cfg.alphas),
            "max_new_tokens": cfg.max_new_tokens,
            "batch_size": cfg.batch_size,
            "dtype": cfg.dtype_name,
            "status_by_model": status_by_model,
        }
        (run_dir / "run_config.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    _write_run_config(finished_at=None)
    print(f"🚀 開始批次實驗 [{resolved_run_id}] | 共 {len(target_models)} 個模型：{list(target_models)}", flush=True)

    for idx, model_name in enumerate(target_models, start=1):
        t0 = datetime.now()
        print(f"\n[{idx}/{len(target_models)}] ▶ 開始執行模型：{model_name}", flush=True)
        logger.info("=" * 72)
        logger.info("批次進度 [%d/%d]：開始執行模型 %s", idx, len(target_models), model_name)
        logger.info("=" * 72)
        try:
            run_single_model_pipeline(
                model_name=model_name,
                run_dir=run_dir,
                config=cfg,
                corpus=corpus,
                run_id=resolved_run_id,
                return_figures=False,
            )
            status_by_model[model_name] = "success"
            elapsed = (datetime.now() - t0).total_seconds()
            print(f"[{idx}/{len(target_models)}] ✅ 完成：{model_name}（耗時 {elapsed:.1f}s）", flush=True)
            logger.info("✅ 模型 %s 執行完成。", model_name)
        except Exception as exc:
            status_by_model[model_name] = "failed"
            err_dir = run_dir / model_name
            err_dir.mkdir(parents=True, exist_ok=True)
            tb_text = traceback.format_exc()
            (err_dir / "error.log").write_text(tb_text, encoding="utf-8")
            elapsed = (datetime.now() - t0).total_seconds()
            print(f"[{idx}/{len(target_models)}] ❌ 失敗：{model_name}（耗時 {elapsed:.1f}s，詳見 error.log）：{exc}", flush=True)
            logger.error("❌ 模型 %s 執行失敗（已寫入 error.log，繼續下一個模型）：%s", model_name, exc)
        finally:
            # 離開 run_single_model_pipeline 與 traceback 後再次徹底清空顯存快取
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log_gpu_memory(f"{model_name} post_batch_cleanup")
            _write_run_config(finished_at=None)

    finished_at = datetime.now().isoformat(timespec="seconds")
    _write_run_config(finished_at=finished_at)

    df_summary = aggregate_run_summary(run_dir)
    logger.info("🎉 批次實驗結束：%s | 狀態：%s", run_dir, status_by_model)
    return run_dir, df_summary
