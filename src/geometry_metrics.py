"""
src/geometry_metrics.py — 跨語言隱空間幾何度量引擎

涵蓋三大功能模組：
  A. 表徵相似度度量    — Linear CKA、Orthogonal Procrustes Disparity
  B. 低維流形投影      — PCA(3D)、UMAP(3D)
  C. Activation Steering — Steering Vector 提取、因果注入、KL 散度評估
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import orthogonal_procrustes

logger = logging.getLogger(__name__)


# ===========================================================================
# A. 表徵相似度度量（Representation Similarity Metrics）
# ===========================================================================

# ---------------------------------------------------------------------------
# A-1. Linear CKA（Centered Kernel Alignment）
# ---------------------------------------------------------------------------

def _center_gram(K: np.ndarray) -> np.ndarray:
    """
    計算 centered Gram matrix：H @ K @ H
    其中 H = I - (1/n)11^T 為中心化矩陣。
    """
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    計算兩組表徵矩陣的 Linear CKA 相似度。

    Parameters
    ----------
    X : shape [N, d1]  — 第一組表徵（例如 Python 樣本在某層的隱藏向量）
    Y : shape [N, d2]  — 第二組表徵（例如 Java 樣本在某層的隱藏向量）
        N 必須相同（成對樣本數）

    Returns
    -------
    float ∈ [0, 1]  — CKA 相似度（越接近 1 表示幾何結構越一致）

    Notes
    -----
    Linear CKA = HSIC(X, Y) / sqrt(HSIC(X, X) * HSIC(Y, Y))
    HSIC(X, Y) = (1/(n-1)^2) * ||centered_gram(XX^T)||_F * ... 
    等價的 Gram-free 形式（數值更穩定）：
        HSIC(X, Y) = ||centered(X^T Y)||_F^2 ... 實際使用 Gram 矩陣形式以保持通用性。
    """
    X = np.array(X, dtype=np.float64)
    Y = np.array(Y, dtype=np.float64)
    assert X.shape[0] == Y.shape[0], (
        f"X 與 Y 的樣本數不一致：{X.shape[0]} vs {Y.shape[0]}"
    )

    # 計算 Gram 矩陣
    K_X = X @ X.T  # [N, N]
    K_Y = Y @ Y.T  # [N, N]

    # 中心化
    K_Xc = _center_gram(K_X)
    K_Yc = _center_gram(K_Y)

    # HSIC（以 Frobenius 內積計算）
    hsic_xy = np.sum(K_Xc * K_Yc)         # <K_Xc, K_Yc>_F
    hsic_xx = np.sum(K_Xc * K_Xc)         # ||K_Xc||_F^2
    hsic_yy = np.sum(K_Yc * K_Yc)         # ||K_Yc||_F^2

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-12:
        logger.warning("linear_cka: 分母接近零（表徵可能退化），回傳 0.0。")
        return 0.0

    return float(hsic_xy / denom)


def linear_cka_layerwise(
    X_all: torch.Tensor,
    Y_all: torch.Tensor,
) -> np.ndarray:
    """
    逐層計算 Linear CKA，適用於 extract_residual_stream 的輸出格式。

    Parameters
    ----------
    X_all : shape [N, L, d_model]  — 語言 A（Python）的殘差流張量
    Y_all : shape [N, L, d_model]  — 語言 B（Java）的殘差流張量

    Returns
    -------
    np.ndarray of shape [L]  — 每層的 CKA 值
    """
    N, L, D = X_all.shape
    assert Y_all.shape == (N, L, D), (
        f"X_all 與 Y_all 的 shape 不一致：{X_all.shape} vs {Y_all.shape}"
    )
    X_np = X_all.numpy()  # [N, L, D]
    Y_np = Y_all.numpy()

    cka_scores = np.zeros(L, dtype=np.float64)
    for layer in range(L):
        cka_scores[layer] = linear_cka(X_np[:, layer, :], Y_np[:, layer, :])
    return cka_scores


# ---------------------------------------------------------------------------
# A-2. Orthogonal Procrustes Disparity（普氏幾何偏差度）
# ---------------------------------------------------------------------------

def procrustes_disparity(X: np.ndarray, Y: np.ndarray) -> float:
    """
    以 Orthogonal Procrustes 分析計算兩組點雲的幾何偏差度。

    流程：
      1. 中心化（減去各自均值）
      2. Frobenius 範數歸一化
      3. （高維等價加速）當 d > 2N 時，對 [X_n^T, Y_n^T] 執行 Thin-QR 分解取得
         2N 維共同正交基底 Q，將 X_n, Y_n 投影至低維子空間（[N, 2N]），
         避開 O(d^3) 的全維度 d×d CPU SVD，數學結果與原空間完全等價。
      4. SVD 求最佳正交旋轉矩陣 R* 並計算 Disparity = ||X_sub @ R* - Y_sub||_F

    Parameters
    ----------
    X : shape [N, d]  — 點雲 A（Python）
    Y : shape [N, d]  — 點雲 B（Java），N 與 d 必須相同

    Returns
    -------
    float ≥ 0  — Procrustes Disparity（越小表示幾何形狀越吻合）
    """
    X = np.array(X, dtype=np.float64)
    Y = np.array(Y, dtype=np.float64)
    assert X.shape == Y.shape, (
        f"X 與 Y 的 shape 不一致：{X.shape} vs {Y.shape}"
    )

    # 步驟 1：中心化
    X_c = X - X.mean(axis=0, keepdims=True)
    Y_c = Y - Y.mean(axis=0, keepdims=True)

    # 步驟 2：Frobenius 範數歸一化
    norm_X = np.linalg.norm(X_c, "fro")
    norm_Y = np.linalg.norm(Y_c, "fro")
    if norm_X < 1e-12 or norm_Y < 1e-12:
        logger.warning("procrustes_disparity: 點雲範數接近零，回傳 0.0。")
        return 0.0

    X_n = X_c / norm_X
    Y_n = Y_c / norm_Y

    # 步驟 3：高維度（d > 2N）時以 Thin-QR 投影至共同 2N 維正交子空間（數學完全等價）
    n_samples, dim = X_n.shape
    if dim > 2 * n_samples:
        Q, _ = np.linalg.qr(np.hstack([X_n.T, Y_n.T]), mode="reduced")  # [d, 2N]
        X_sub = X_n @ Q  # [N, 2N]
        Y_sub = Y_n @ Q  # [N, 2N]
    else:
        X_sub, Y_sub = X_n, Y_n

    # 步驟 4：於降維後之等價子空間做 SVD 求最佳正交旋轉並計算殘差（Disparity）
    R, _ = orthogonal_procrustes(X_sub, Y_sub)  # scipy：min ||X_sub R - Y_sub||_F
    disparity = float(np.linalg.norm(X_sub @ R - Y_sub, "fro"))
    return disparity


def procrustes_disparity_layerwise(
    X_all: torch.Tensor,
    Y_all: torch.Tensor,
) -> np.ndarray:
    """
    逐層計算 Procrustes Disparity，格式同 linear_cka_layerwise。

    Returns
    -------
    np.ndarray of shape [L]  — 每層的 Disparity 值
    """
    N, L, D = X_all.shape
    assert Y_all.shape == (N, L, D)
    X_np = X_all.numpy()
    Y_np = Y_all.numpy()

    disparities = np.zeros(L, dtype=np.float64)
    for layer in range(L):
        disparities[layer] = procrustes_disparity(X_np[:, layer, :], Y_np[:, layer, :])
    return disparities


# ---------------------------------------------------------------------------
# A-3. 整合計算：一次呼叫同時取得雙指標逐層曲線
# ---------------------------------------------------------------------------

@dataclass
class AlignmentResult:
    """
    儲存雙指標逐層計算結果，供 Notebook Cell 2 使用。

    Attributes
    ----------
    cka_scores      : shape [L]，每層 Linear CKA（越大越好）
    disparities     : shape [L]，每層 Procrustes Disparity（越小越好）
    num_layers      : 總層數 L
    num_samples     : 樣本數 N
    best_cka_layer  : CKA 最高的層（索引）
    """
    cka_scores:     np.ndarray
    disparities:    np.ndarray
    num_layers:     int
    num_samples:    int
    best_cka_layer: int = field(init=False)

    def __post_init__(self):
        self.best_cka_layer = int(np.argmax(self.cka_scores))

    def summary(self) -> str:
        return (
            f"AlignmentResult(N={self.num_samples}, L={self.num_layers})\n"
            f"  CKA   — min={self.cka_scores.min():.4f}, "
            f"max={self.cka_scores.max():.4f} @ layer {self.best_cka_layer}\n"
            f"  Disp  — min={self.disparities.min():.4f}, "
            f"max={self.disparities.max():.4f}"
        )


def compute_alignment(
    X_all: torch.Tensor,
    Y_all: torch.Tensor,
) -> AlignmentResult:
    """
    一次呼叫同時計算所有層的 Linear CKA 與 Procrustes Disparity。

    Parameters
    ----------
    X_all : [N, L, d_model]  — Python 殘差流張量
    Y_all : [N, L, d_model]  — Java 殘差流張量

    Returns
    -------
    AlignmentResult
    """
    cka = linear_cka_layerwise(X_all, Y_all)
    disp = procrustes_disparity_layerwise(X_all, Y_all)
    N, L, _ = X_all.shape
    return AlignmentResult(cka_scores=cka, disparities=disp, num_layers=L, num_samples=N)


# ===========================================================================
# B. 低維流形投影（Dimensionality Reduction for Manifold Visualization）
# ===========================================================================

def pca_3d(
    X: np.ndarray | torch.Tensor,
    *,
    standardize: bool = False,
    random_state: int = 42,
) -> np.ndarray:
    """
    PCA 降至 3 維。

    Parameters
    ----------
    X            : shape [N, d]  — 高維表徵矩陣
    standardize  : 是否先對每個維度做標準化（預設 False，CKA / Procrustes 後通常不需要）
    random_state : 隨機種子，確保高維度（randomized SVD）時結果完全可重現

    Returns
    -------
    np.ndarray of shape [N, 3]
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X_np = X.numpy() if isinstance(X, torch.Tensor) else np.array(X, dtype=np.float64)

    if standardize:
        X_np = StandardScaler().fit_transform(X_np)

    pca = PCA(n_components=min(3, X_np.shape[1]), random_state=random_state)
    result = pca.fit_transform(X_np)
    logger.debug(
        "pca_3d: 解釋變異比例 = %s (累積 %.2f%%)",
        [f"{v:.3f}" for v in pca.explained_variance_ratio_],
        pca.explained_variance_ratio_.sum() * 100,
    )
    return result.astype(np.float64)


def umap_3d(
    X: np.ndarray | torch.Tensor,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    random_state: int = 42,
) -> np.ndarray:
    """
    UMAP 降至 3 維。

    Parameters
    ----------
    X            : shape [N, d]  — 高維表徵矩陣
    n_neighbors  : UMAP 鄰居數（越大保留全域結構越好）
    min_dist     : 嵌入空間中最小距離（越小叢聚越緊）
    metric       : 距離度量，預設 "cosine"（與 LLM 表徵向量方向性相符）
    random_state : 隨機種子，確保可重現性

    Returns
    -------
    np.ndarray of shape [N, 3]

    Notes
    -----
    需要 ``umap-learn`` 套件。若未安裝，安裝指令：
        pip install umap-learn
    """
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError(
            "umap_3d 需要 'umap-learn' 套件，請執行：pip install umap-learn"
        ) from exc

    X_np = X.numpy() if isinstance(X, torch.Tensor) else np.array(X, dtype=np.float64)

    reducer = UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    result = reducer.fit_transform(X_np)
    return result.astype(np.float64)


def select_key_layer(alignment: AlignmentResult, strategy: str = "best_cka") -> int:
    """
    從 AlignmentResult 中選取「關鍵中間層」供流形視覺化使用。

    Parameters
    ----------
    alignment : compute_alignment() 的回傳值
    strategy  :
        "best_cka"   — CKA 最高的層（預設）
        "mid"        — 層數正中間（適合探索性使用）
        "best_disp"  — Procrustes Disparity 最低的層

    Returns
    -------
    int  — 選取的層索引
    """
    if strategy == "best_cka":
        return int(np.argmax(alignment.cka_scores))
    elif strategy == "best_disp":
        return int(np.argmin(alignment.disparities))
    elif strategy == "mid":
        return alignment.num_layers // 2
    else:
        raise ValueError(f"未知的 strategy：'{strategy}'，可選 'best_cka' / 'best_disp' / 'mid'。")


def mean_center_and_normalize_pair(
    X_py: np.ndarray | torch.Tensor,
    X_java: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """
    對同層的 Python 與 Java 向量（各 [N, d]）執行逐層 Mean-Centering 與 L2 正規化：
      1. 合併 H = [X_py; X_java] ∈ R^{2N × d}
      2. 扣除共同平均向量 μ = mean(H, axis=0)（消除 Anchor Token 造成的各向異性偏置）
      3. 逐列執行 L2 正規化

    Returns
    -------
    (py_unit, java_unit) : 各為 shape [N, d] 之 float64 單位向量矩陣
    """
    py_np = X_py.detach().cpu().numpy() if isinstance(X_py, torch.Tensor) else np.asarray(X_py)
    ja_np = X_java.detach().cpu().numpy() if isinstance(X_java, torch.Tensor) else np.asarray(X_java)
    py_np = py_np.astype(np.float64, copy=False)
    ja_np = ja_np.astype(np.float64, copy=False)
    assert py_np.shape == ja_np.shape, (
        f"X_py 與 X_java shape 不一致：{py_np.shape} vs {ja_np.shape}"
    )

    n = py_np.shape[0]
    joint = np.vstack([py_np, ja_np])
    centered = joint - joint.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-12)
    return unit[:n], unit[n:]


def _bidirectional_topk_hits(sim_matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    從 N×N 跨語言相似度矩陣計算 Py→Java 與 Java→Py 各自的 Top-k 命中布林陣列。
    """
    n = sim_matrix.shape[0]
    k_eff = min(k, n)
    arange = np.arange(n)

    # Py -> Java (row-wise)
    row_top = np.argsort(-sim_matrix, axis=1)[:, :k_eff]
    p2j_hits = (row_top == arange[:, None]).any(axis=1)

    # Java -> Py (col-wise)
    col_top = np.argsort(-sim_matrix, axis=0)[:k_eff, :]
    j2p_hits = (col_top == arange[None, :]).any(axis=0)

    return p2j_hits.astype(bool), j2p_hits.astype(bool)


@dataclass
class CenteredRetrievalResult:
    """
    單一語料變體（parallel 或 debiased）之逐層中心化檢索與 Q2–Q4 幾何分析結果。
    """
    top1_acc:                   np.ndarray  # [L] 雙向平均 Top-1 準確率
    top3_acc:                   np.ndarray  # [L] 雙向平均 Top-3 準確率
    top1_sub8_mean:             np.ndarray  # [L] 8/12 子集抽樣 Top-1 均值
    top1_sub8_std:              np.ndarray  # [L] 8/12 子集抽樣 Top-1 標準差
    q2_cross_lang_same_logic:   np.ndarray  # [L] Q2：跨語言、同邏輯（對角線平均）
    q3_same_lang_diff_logic:    np.ndarray  # [L] Q3：同語言、不同邏輯（非對角線平均）
    q4_cross_lang_diff_logic:   np.ndarray  # [L] Q4：跨語言、不同邏輯（非對角線平均）
    delta_struct:               np.ndarray  # [L] Q2 - Q3 結構優勢差
    topic_top1_hits_p2j:        np.ndarray  # [N, L] bool，Py→Java 逐題 Top-1 命中矩陣
    topic_top1_hits_j2p:        np.ndarray  # [N, L] bool，Java→Py 逐題 Top-1 命中矩陣
    num_layers:                 int
    num_samples:                int


def compute_centered_retrieval_layerwise(
    X_py_all: torch.Tensor | np.ndarray,
    X_java_all: torch.Tensor | np.ndarray,
    *,
    subset_size: int = 8,
    n_subsamples: int = 30,
    seed: int = 42,
) -> CenteredRetrievalResult:
    """
    逐層執行 Mean-Centering 後，計算跨語言雙向 Top-1/Top-3 檢索準確率、
    Q2–Q4 象限平均餘弦相似度、Δ_struct = Q2 - Q3、子集抽樣誤差帶與逐題命中矩陣。
    """
    py_np = X_py_all.detach().cpu().numpy() if isinstance(X_py_all, torch.Tensor) else np.asarray(X_py_all)
    ja_np = X_java_all.detach().cpu().numpy() if isinstance(X_java_all, torch.Tensor) else np.asarray(X_java_all)
    assert py_np.shape == ja_np.shape and py_np.ndim == 3, (
        f"預期 [N, L, d] 張量，實際：{py_np.shape} vs {ja_np.shape}"
    )
    N, L, _ = py_np.shape
    off_mask = ~np.eye(N, dtype=bool)
    sub_k = min(subset_size, N)

    # 預先固定 30 組無放回子集索引（每層共用同組抽樣索引以降低層間雜訊）
    rng = np.random.default_rng(seed)
    subsets = [rng.choice(N, size=sub_k, replace=False) for _ in range(n_subsamples)]

    top1_acc = np.zeros(L, dtype=np.float64)
    top3_acc = np.zeros(L, dtype=np.float64)
    top1_sub8_mean = np.zeros(L, dtype=np.float64)
    top1_sub8_std = np.zeros(L, dtype=np.float64)
    q2 = np.zeros(L, dtype=np.float64)
    q3 = np.zeros(L, dtype=np.float64)
    q4 = np.zeros(L, dtype=np.float64)
    hits_p2j = np.zeros((N, L), dtype=bool)
    hits_j2p = np.zeros((N, L), dtype=bool)

    for l_idx in range(L):
        py_hat, ja_hat = mean_center_and_normalize_pair(py_np[:, l_idx, :], ja_np[:, l_idx, :])
        sim_cross = py_hat @ ja_hat.T  # [N, N]
        sim_py = py_hat @ py_hat.T     # [N, N]
        sim_ja = ja_hat @ ja_hat.T     # [N, N]

        p2j_1, j2p_1 = _bidirectional_topk_hits(sim_cross, k=1)
        p2j_3, j2p_3 = _bidirectional_topk_hits(sim_cross, k=3)
        hits_p2j[:, l_idx] = p2j_1
        hits_j2p[:, l_idx] = j2p_1

        top1_acc[l_idx] = 0.5 * (float(p2j_1.mean()) + float(j2p_1.mean()))
        top3_acc[l_idx] = 0.5 * (float(p2j_3.mean()) + float(j2p_3.mean()))

        q2[l_idx] = float(np.diag(sim_cross).mean())
        if N > 1:
            q3[l_idx] = 0.5 * (float(sim_py[off_mask].mean()) + float(sim_ja[off_mask].mean()))
            q4[l_idx] = float(sim_cross[off_mask].mean())
        else:
            q3[l_idx] = 0.0
            q4[l_idx] = 0.0

        # 子集抽樣穩定度（於 8×8 子矩陣內計算雙向 Top-1）
        sub_scores = np.empty(n_subsamples, dtype=np.float64)
        for s_i, idx_sub in enumerate(subsets):
            sub_sim = sim_cross[np.ix_(idx_sub, idx_sub)]
            sp1, sj1 = _bidirectional_topk_hits(sub_sim, k=1)
            sub_scores[s_i] = 0.5 * (float(sp1.mean()) + float(sj1.mean()))
        top1_sub8_mean[l_idx] = float(sub_scores.mean())
        top1_sub8_std[l_idx] = float(sub_scores.std(ddof=0))

    return CenteredRetrievalResult(
        top1_acc=top1_acc,
        top3_acc=top3_acc,
        top1_sub8_mean=top1_sub8_mean,
        top1_sub8_std=top1_sub8_std,
        q2_cross_lang_same_logic=q2,
        q3_same_lang_diff_logic=q3,
        q4_cross_lang_diff_logic=q4,
        delta_struct=q2 - q3,
        topic_top1_hits_p2j=hits_p2j,
        topic_top1_hits_j2p=hits_j2p,
        num_layers=L,
        num_samples=N,
    )


def compute_q1_same_lang_same_logic_layerwise(
    X_raw_py_all: torch.Tensor | np.ndarray,
    X_deb_py_all: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """
    計算 Q1（同語言、同邏輯 — 天花板線）：
    逐層將同語言 Python 的 parallel 與 debiased 共 2N 個向量於合併空間中心化並 L2 正規化，
    取同題對角線餘弦相似度平均，回傳 shape [L]。
    """
    raw_np = X_raw_py_all.detach().cpu().numpy() if isinstance(X_raw_py_all, torch.Tensor) else np.asarray(X_raw_py_all)
    deb_np = X_deb_py_all.detach().cpu().numpy() if isinstance(X_deb_py_all, torch.Tensor) else np.asarray(X_deb_py_all)
    assert raw_np.shape == deb_np.shape and raw_np.ndim == 3
    _, L, _ = raw_np.shape
    q1 = np.zeros(L, dtype=np.float64)
    for l_idx in range(L):
        raw_hat, deb_hat = mean_center_and_normalize_pair(raw_np[:, l_idx, :], deb_np[:, l_idx, :])
        q1[l_idx] = float(np.sum(raw_hat * deb_hat, axis=1).mean())
    return q1


@dataclass
class AlignmentAnchors:
    """
    Cell 2 輸出給下游（Cell 3 & Cell 4）的三個關鍵錨點層。
    """
    crossover_layer:          int
    crossover_rel_depth:      float
    has_crossover:            bool
    peak_alignment_layer:     int
    peak_alignment_rel_depth: float
    late_control_layer:       int
    late_control_rel_depth:   float


def select_alignment_anchors(
    deb_retrieval: CenteredRetrievalResult,
    num_layers: int,
) -> AlignmentAnchors:
    """
    依修訂規格從 debiased 組檢索結果判定三個關鍵錨點層：
      1. crossover_layer：最早滿足 delta_struct(l) > 0 且連續至少 2 層成立之層數；
         若無則 has_crossover=False，退回 rel_depth ∈ [0.25, 0.80] 內 delta_struct 最大層。
      2. peak_alignment_layer：debiased 組 top1_acc 最高層（同分優先 delta_struct 較大，再同分取較深層）。
      3. late_control_layer：固定 int(num_layers * 0.90)（上界 num_layers - 1）。
    """
    L = num_layers
    denom = max(L - 1, 1)
    delta = deb_retrieval.delta_struct
    top1 = deb_retrieval.top1_acc

    # 1. crossover_layer（連續 >= 2 層 delta_struct > 0）
    has_crossover = False
    crossover_layer = -1
    for l_idx in range(L - 1):
        if delta[l_idx] > 0.0 and delta[l_idx + 1] > 0.0:
            has_crossover = True
            crossover_layer = l_idx
            break

    if not has_crossover:
        mid_candidates = [
            l_idx for l_idx in range(L)
            if 0.25 <= (l_idx / denom) <= 0.80
        ]
        if not mid_candidates:
            mid_candidates = list(range(L))
        crossover_layer = max(mid_candidates, key=lambda l_idx: (float(delta[l_idx]), l_idx))

    # 2. peak_alignment_layer（top1 最高 → delta_struct 較大 → 較深層）
    peak_alignment_layer = max(
        range(L),
        key=lambda l_idx: (round(float(top1[l_idx]), 12), float(delta[l_idx]), l_idx),
    )

    # 3. late_control_layer
    late_control_layer = min(L - 1, max(0, int(L * 0.90)))

    return AlignmentAnchors(
        crossover_layer=int(crossover_layer),
        crossover_rel_depth=round(float(crossover_layer / denom), 6),
        has_crossover=bool(has_crossover),
        peak_alignment_layer=int(peak_alignment_layer),
        peak_alignment_rel_depth=round(float(peak_alignment_layer / denom), 6),
        late_control_layer=int(late_control_layer),
        late_control_rel_depth=round(float(late_control_layer / denom), 6),
    )


@dataclass
class PairedHighDMetrics:
    """
    成對跨語言高維幾何指標（供 Cell 3 manifold_pairs 輸出與跨模型彙整使用）。

    Attributes
    ----------
    cosine_sims     : shape [N]，同題目 Python 與 Java 高維向量的餘弦相似度
    euclidean_dists : shape [N]，同題目 L2 正規化後高維向量的歐氏距離
    is_top1_nn      : shape [N] (bool)，在所有 Java 樣本中，與該 Python 樣本餘弦相似度最高者是否為同一題目
    """
    cosine_sims:     np.ndarray
    euclidean_dists: np.ndarray
    is_top1_nn:      np.ndarray


def compute_paired_highd_metrics(
    X_py: np.ndarray | torch.Tensor,
    X_java: np.ndarray | torch.Tensor,
    *,
    mean_center: bool = False,
) -> PairedHighDMetrics:
    """
    計算指定層中，成對 Python 與 Java 高維表徵的幾何同構指標：
      - highd_cosine_sim
      - highd_euclidean_dist（L2 正規化後）
      - is_top1_cross_lingual_nn（Top-1 跨語言最近鄰檢索命中）

    Parameters
    ----------
    X_py        : shape [N, d] — Python 樣本高維表徵
    X_java      : shape [N, d] — Java 樣本高維表徵（與 X_py 題目順序對齊）
    mean_center : 是否先對 [X_py; X_java] 執行逐層 Mean-Centering 再正規化（Cell 3 預設開啟）
    """
    if mean_center:
        py_unit, ja_unit = mean_center_and_normalize_pair(X_py, X_java)
    else:
        py_np = X_py.detach().cpu().numpy() if isinstance(X_py, torch.Tensor) else np.asarray(X_py)
        ja_np = X_java.detach().cpu().numpy() if isinstance(X_java, torch.Tensor) else np.asarray(X_java)
        py_np = py_np.astype(np.float64, copy=False)
        ja_np = ja_np.astype(np.float64, copy=False)
        assert py_np.shape == ja_np.shape, (
            f"X_py 與 X_java shape 不一致：{py_np.shape} vs {ja_np.shape}"
        )
        py_norms = np.linalg.norm(py_np, axis=1, keepdims=True)
        ja_norms = np.linalg.norm(ja_np, axis=1, keepdims=True)
        py_unit = py_np / np.maximum(py_norms, 1e-12)
        ja_unit = ja_np / np.maximum(ja_norms, 1e-12)

    # N x N 跨語言餘弦相似度矩陣
    sim_matrix = py_unit @ ja_unit.T
    cosine_sims = np.diag(sim_matrix).astype(np.float64)
    euclidean_dists = np.linalg.norm(py_unit - ja_unit, axis=1).astype(np.float64)

    nn_indices = np.argmax(sim_matrix, axis=1)
    is_top1_nn = (nn_indices == np.arange(py_unit.shape[0])).astype(bool)

    return PairedHighDMetrics(
        cosine_sims=cosine_sims,
        euclidean_dists=euclidean_dists,
        is_top1_nn=is_top1_nn,
    )


# ===========================================================================
# C. Activation Steering（跨語言因果注入與評估）
# ===========================================================================

# ---------------------------------------------------------------------------
# C-1. Steering Vector 提取
# ---------------------------------------------------------------------------

def compute_steering_vector(
    pos_activations: torch.Tensor,
    neg_activations: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """
    計算歸一化 Steering Vector：
        Δv = normalize(μ_pos - μ_neg)

    Parameters
    ----------
    pos_activations : shape [N_pos, L, d_model]  — 正樣本（函數式風格）的殘差流張量
    neg_activations : shape [N_neg, L, d_model]  — 負樣本（命令式風格）的殘差流張量
    layer           : 目標層索引（通常取 best_cka_layer）

    Returns
    -------
    torch.Tensor of shape [d_model]  — 單位化方向向量（float32）
    """
    # 取指定層的平均向量
    mu_pos = pos_activations[:, layer, :].mean(dim=0)  # [d_model]
    mu_neg = neg_activations[:, layer, :].mean(dim=0)  # [d_model]

    delta = mu_pos - mu_neg                             # [d_model]
    norm = delta.norm()
    if norm < 1e-8:
        logger.warning("compute_steering_vector: Δv 範數接近零，可能正負樣本過於相似。")
        return delta

    return delta / norm


# ---------------------------------------------------------------------------
# C-2. Activation Steering Hook（推論時因果注入）
# ---------------------------------------------------------------------------

class SteeringHook:
    """
    在推論生成時於指定層注入 Steering Vector（支援單一 float 或 Batch Tensor 廣播）：
        base_norm = h_l.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True)  # [B, 1, 1]
        h_l' = h_l + (alpha * base_norm) * delta_v

    用法（與 HookManager 搭配）：
        steering = SteeringHook(delta_v, alpha=torch.tensor([0.0, 0.15]), layer_idx=14)
        with steering.attach(model):
            outputs = model.generate(..., do_sample=False)
    """

    def __init__(
        self,
        delta_v: torch.Tensor,
        alpha: float | torch.Tensor | Sequence[float],
        layer_idx: int,
        model: nn.Module | None = None,
    ):
        """
        Parameters
        ----------
        delta_v   : shape [d_model]，由 compute_steering_vector 取得
        alpha     : 相對注入係數，支援單一 float 或 shape [B] 的 1D Tensor / Sequence
        layer_idx : 要注入的 Transformer Block 層索引
        model     : 可選；若傳入則建構時立即驗證 layer_idx 範圍
        """
        self.delta_v = delta_v.float()   # 確保 float32 以利加法廣播
        if isinstance(alpha, torch.Tensor):
            self.alpha: float | torch.Tensor = alpha.detach().float().view(-1)
        elif isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = float(alpha)
        self.layer_idx = layer_idx
        self._handle: torch.utils.hooks.RemovableHook | None = None

        if model is not None:
            try:
                from src.hooks import resolve_transformer_layers
            except ImportError:
                from hooks import resolve_transformer_layers
            layers = resolve_transformer_layers(model)
            if not (0 <= layer_idx < len(layers)):
                raise IndexError(
                    f"layer_idx={layer_idx} 超出範圍 [0, {len(layers)-1}]。"
                )

    def _make_hook(self):
        """回傳閉包形式的 Forward Hook Callback（支援 [B, seq_len, d_model] 廣播）。"""
        delta_v = self.delta_v
        alpha   = self.alpha

        def _hook(module, input, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            # 將 delta_v 移至與 hidden 相同的裝置與 dtype
            dv = delta_v.to(device=hidden.device, dtype=hidden.dtype)

            # 針對 batch 內每條序列獨立計算平均 L2 範數 -> shape: [B, 1, 1]
            base_norm = hidden.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True)
            if isinstance(alpha, torch.Tensor):
                alpha_b = alpha.to(device=hidden.device, dtype=hidden.dtype).view(-1, 1, 1)
            else:
                alpha_b = alpha

            # 相對比例縮放注入：h_l' = h_l + (alpha_b * base_norm) * delta_v
            hidden_steered = hidden + (alpha_b * base_norm) * dv

            # 若 output 是 tuple，保留其餘元素（如 past_key_values）
            if isinstance(output, (tuple, list)):
                return (hidden_steered,) + output[1:]
            return hidden_steered

        return _hook

    def attach(self, model: nn.Module):
        """
        回傳 Context Manager，進入時掛載 Hook，離開時自動移除。

        用法：
            with steering.attach(model):
                outputs = model.generate(...)
        """
        return _SteeringContext(self, model)

    def remove(self):
        """手動移除 Hook（通常透過 Context Manager 自動呼叫）。"""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class _SteeringContext:
    """SteeringHook.attach() 回傳的 Context Manager 實作。"""

    def __init__(self, steering: "SteeringHook", model: nn.Module):
        self._steering = steering
        self._model    = model

    def __enter__(self) -> "SteeringHook":
        try:
            from src.hooks import resolve_transformer_layers
        except ImportError:
            from hooks import resolve_transformer_layers
        layers = resolve_transformer_layers(self._model)
        target_layer = layers[self._steering.layer_idx]
        self._steering._handle = target_layer.register_forward_hook(
            self._steering._make_hook()
        )
        alpha_repr = (
            self._steering.alpha.tolist()
            if isinstance(self._steering.alpha, torch.Tensor)
            else f"{self._steering.alpha:.2f}"
        )
        logger.debug(
            "SteeringHook 已掛載於第 %d 層，alpha=%s",
            self._steering.layer_idx, alpha_repr,
        )
        return self._steering

    def __exit__(self, *_) -> None:
        self._steering.remove()
        logger.debug("SteeringHook 已移除。")


# ---------------------------------------------------------------------------
# C-3. 關鍵字頻率統計
# ---------------------------------------------------------------------------

# Java 函數式風格關鍵字（.stream(), .filter(), .map(), .collect()）
FUNCTIONAL_JAVA_KEYWORDS: tuple[str, ...] = (
    ".stream()", ".filter(", ".map(", ".collect(",
    ".reduce(", ".flatMap(", ".forEach(",
    "Stream.of(", "Collectors.",
)


def strip_java_comments(code: str) -> str:
    """移除 Java 單行註解（//...）與多行註解（/*...*/），防止註解內容刷高關鍵字分數。"""
    no_block = re.sub(r"/\*[\s\S]*?\*/", "", code)
    return re.sub(r"//.*", "", no_block)


def count_functional_keywords(
    code: str,
    keywords: Sequence[str] = FUNCTIONAL_JAVA_KEYWORDS,
    *,
    strip_comments: bool = True,
) -> dict[str, int]:
    """
    統計 Java 函數式風格關鍵字的出現頻率。
    預設先剝除 Java 註解（strip_comments=True）以杜絕純註解假陽性；
    若需取得未去註解原始計分，可傳入 strip_comments=False。

    Returns
    -------
    dict[keyword → count]
    """
    target_code = strip_java_comments(code) if strip_comments else code
    return {kw: target_code.count(kw) for kw in keywords}


def total_functional_score(counts: dict[str, int]) -> int:
    """將 count_functional_keywords 的結果加總為單一整數分數。"""
    return sum(counts.values())


def count_imperative_loops(code: str) -> int:
    """
    剝除 Java 註解後，統計命令式迴圈關鍵字（for (...) / while (...)）出現次數，
    供負向 Steering (-α) 量化是否成功從函數式推回命令式風格。
    """
    clean_code = strip_java_comments(code)
    return len(re.findall(r"\b(?:for|while)\s*\(", clean_code))


# ---------------------------------------------------------------------------
# C-4. KL 散度評估（生成詞彙分布）
# ---------------------------------------------------------------------------

def kl_divergence_from_logits(
    baseline_logits: torch.Tensor,
    steered_logits:  torch.Tensor,
    temperature: float = 1.0,
) -> float:
    """
    計算 steered 分布相對於 baseline 分布的 KL 散度：
        KL(P_steered || P_baseline)

    Parameters
    ----------
    baseline_logits : shape [vocab_size]  — 基準推論的 next-token logits
    steered_logits  : shape [vocab_size]  — 注入後推論的 next-token logits
    temperature     : Softmax 溫度（預設 1.0）

    Returns
    -------
    float ≥ 0  — KL 散度（單位：nats）
    """
    import torch.nn.functional as F

    # Softmax 轉為機率分布
    P = F.softmax(steered_logits.float()  / temperature, dim=-1)
    Q = F.softmax(baseline_logits.float() / temperature, dim=-1)

    # KL(P || Q) = Σ P * log(P / Q)
    kl = (P * (P / (Q + 1e-12)).log()).sum()
    return float(kl.item())


def kl_divergence_from_texts(
    baseline_text: str,
    steered_text:  str,
    tokenizer,
    model: nn.Module,
    prompt: str,
    device: str = "cuda",
) -> float:
    """
    從兩段生成文字（對應 baseline 與 steered 輸出）估計 KL 散度。

    策略：對 prompt 重新 forward 一次，取 prompt 最後一個 token 的 next-token
    logits 作為「分布錨點」，計算 baseline vs steered 的分布差異。

    Parameters
    ----------
    baseline_text : 未注入時的生成文字（用於顯示，非計算主體）
    steered_text  : 注入後的生成文字（用於顯示，非計算主體）
    tokenizer     : HuggingFace Tokenizer
    model         : 已載入模型（需要 baseline 與 steered 兩次 forward）
    prompt        : 原始輸入 prompt（生成的起點）
    device        : 推論裝置

    Returns
    -------
    float  — KL 散度（nats），此簡化版本計算 prompt 末端 token 的 next-token logit 差異

    Notes
    -----
    完整的序列級 KL 需要對每個生成 token 計算並平均，此函式為輕量版本，
    適合在掃描 alpha 值時快速比較相對差異。
    """
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        baseline_out = model(**enc)
        baseline_logits = baseline_out.logits[0, -1, :]  # [vocab_size]

    # SteeringHook 必須在外部掛載後再呼叫此函式，
    # 或由呼叫方傳入兩份 logits。此版本回傳 baseline logits 供外部比對。
    return float("nan")  # Placeholder：實際 steered logits 由呼叫方傳入


# ---------------------------------------------------------------------------
# C-5. javac 可編譯性驗證
# ---------------------------------------------------------------------------

def truncate_at_class_close(full_code: str) -> str:
    """
    大括號深度追蹤器（Brace-matching truncator）：
    從 full_code 開頭追蹤 { 與 } 層級（略過字串字面量與註解內的大括號），
    當外層 class 的最後一個 } 閉合時立即截斷後方多餘文字。
    """
    depth = 0
    entered = False
    i = 0
    n = len(full_code)
    while i < n:
        ch = full_code[i]
        # 略過單行註解
        if ch == "/" and i + 1 < n and full_code[i + 1] == "/":
            nl = full_code.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # 略過多行註解
        if ch == "/" and i + 1 < n and full_code[i + 1] == "*":
            end = full_code.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        # 略過字串或字元字面量
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if full_code[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if full_code[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
            entered = True
        elif ch == "}":
            depth -= 1
            if entered and depth == 0:
                return full_code[: i + 1]
        i += 1
    return full_code


STANDARD_STEERING_JAVA_IMPORTS = (
    "import java.util.*;\n"
    "import java.util.stream.*;\n"
)


def wrap_java_with_standard_imports(java_code: str) -> str:
    """
    為 Steering 評測專用的中性 Java 程式碼於編譯前自動補上標準 import 區塊
    （java.util.* 與 java.util.stream.*），避免模型使用合法 Stream/Collectors
    卻因中性 Prompt 未宣告 import 而被誤判編譯失敗。
    """
    stripped = java_code.lstrip()
    if stripped.startswith("package "):
        first_nl = java_code.find("\n")
        if first_nl != -1:
            return java_code[: first_nl + 1] + STANDARD_STEERING_JAVA_IMPORTS + java_code[first_nl + 1 :]
    return STANDARD_STEERING_JAVA_IMPORTS + java_code


def _build_javac_cmd(javac_bin: str, files: Sequence[Path], source_version: str | None) -> list[str]:
    """組裝 javac 命令；source_version=None 時不鎖定 Java 版本（供 Steering 生成碼驗證）。"""
    cmd = [javac_bin]
    if source_version is not None:
        cmd.extend(["-source", source_version, "-target", source_version, "-Xlint:-options"])
    cmd.extend(str(f) for f in files)
    return cmd


def verify_java_compilable(
    java_code: str,
    source_version: str | None = None,
    *,
    inject_standard_imports: bool = False,
) -> tuple[bool, str]:
    """
    將 java_code 寫入臨時檔案並用 javac 驗證可編譯性。
    除檢查 returncode == 0 外，必須確認實際產生 .class 檔案，防止空檔案或純註解假陽性。

    Notes
    -----
    - parallel/debiased 語料庫由 scripts/verify_corpus.py 嚴格以 -source 8 -target 8 驗證。
    - Steering 生成程式碼預設 source_version=None（Java 8 以上皆可），並可開啟 inject_standard_imports。

    Returns
    -------
    (success: bool, message: str)
      success=True  表示編譯通過且產生 .class
      success=False 附帶 javac 錯誤輸出或缺失 .class 說明
    """
    javac_bin = _find_javac()
    code_to_compile = wrap_java_with_standard_imports(java_code) if inject_standard_imports else java_code

    with tempfile.TemporaryDirectory() as tmpdir:
        class_name = _extract_public_class_name(code_to_compile) or "SteeredOutput"
        java_file = Path(tmpdir) / f"{class_name}.java"
        java_file.write_text(code_to_compile, encoding="utf-8")

        try:
            result = subprocess.run(
                _build_javac_cmd(javac_bin, [java_file], source_version),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                class_files = list(Path(tmpdir).glob("*.class"))
                if len(class_files) > 0:
                    return True, "編譯成功"
                return False, "編譯失敗：javac 未產生任何 .class 檔案（可能為空檔案或純註解）"
            return False, result.stderr.strip()
        except FileNotFoundError:
            return False, f"找不到 javac：{javac_bin}"
        except subprocess.TimeoutExpired:
            return False, "javac 編譯逾時（>30s）"


def verify_java_batch_compilable(
    java_codes: Sequence[str],
    source_version: str | None = None,
    *,
    inject_standard_imports: bool = False,
) -> list[tuple[bool, str]]:
    """
    將同一 Prompt 的 K 份完整 Java 程式碼各自替換為獨立類別名（SteeredOut_0 ~ SteeredOut_{K-1}），
    於同一個 TemporaryDirectory 內僅啟動一次 javac 批次編譯。
    若整批編譯失敗，再退回逐檔 verify_java_compilable 以精確定位各 alpha 的錯誤訊息。
    """
    if not java_codes:
        return []

    javac_bin = _find_javac()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        java_files: list[Path] = []
        class_names: list[str] = []

        for idx, code in enumerate(java_codes):
            cname = f"SteeredOut_{idx}"
            class_names.append(cname)
            wrapped = wrap_java_with_standard_imports(code) if inject_standard_imports else code
            # 將第一個 class <name> 替換為獨立類別名，避免同目錄編譯衝突
            renamed = re.sub(
                r"\b((?:public\s+)?class\s+)\w+",
                rf"\g<1>{cname}",
                wrapped,
                count=1,
            )
            jfile = tmp_path / f"{cname}.java"
            jfile.write_text(renamed, encoding="utf-8")
            java_files.append(jfile)

        try:
            result = subprocess.run(
                _build_javac_cmd(javac_bin, java_files, source_version),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode == 0:
                outcomes: list[tuple[bool, str]] = []
                for cname in class_names:
                    if (tmp_path / f"{cname}.class").exists():
                        outcomes.append((True, "編譯成功"))
                    else:
                        outcomes.append((False, f"編譯失敗：未產生 {cname}.class"))
                return outcomes
        except FileNotFoundError:
            return [(False, f"找不到 javac：{javac_bin}")] * len(java_codes)
        except subprocess.TimeoutExpired:
            pass

    # 批次編譯失敗時退回逐檔驗證，精確取得每份程式碼的報錯訊息
    return [
        verify_java_compilable(
            code,
            source_version=source_version,
            inject_standard_imports=inject_standard_imports,
        )
        for code in java_codes
    ]


def _find_javac() -> str:
    """
    自動搜尋 javac 路徑，與 scripts/verify_corpus.py 相同的探測策略。
    優先找 mise shims，其次找常見安裝路徑。
    """
    import shutil

    # 1. PATH 中直接可找到
    javac = shutil.which("javac")
    if javac:
        return javac

    # 2. mise shims
    mise_shim = Path.home() / ".local" / "share" / "mise" / "shims" / "javac"
    if mise_shim.exists():
        return str(mise_shim)

    # 3. 常見 JDK 路徑
    for candidate in [
        "/usr/bin/javac",
        "/usr/local/bin/javac",
        "/opt/homebrew/bin/javac",
    ]:
        if Path(candidate).exists():
            return candidate

    return "javac"  # 交給 subprocess 拋出 FileNotFoundError


def _extract_public_class_name(java_code: str) -> str | None:
    """從 Java 程式碼中擷取 public class 名稱。"""
    import re
    m = re.search(r"\bpublic\s+class\s+(\w+)", java_code)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# C-6. 整合掃描：alpha sweep
# ---------------------------------------------------------------------------

@dataclass
class SteeringEvalResult:
    """
    單次 alpha 注入的評估結果。

    Attributes
    ----------
    alpha                      : 本次使用的注入係數
    generated_text             : 生成的 Java 程式碼字串（經外層 class 閉合截斷）
    functional_counts          : 去註解後各函數式關鍵字出現次數
    functional_score           : 去註解後函數式關鍵字總分（等同 functional_score_code_only，保留向下相容）
    compilable                 : javac 是否編譯成功且產出 .class
    compile_message            : 編譯結果訊息
    kl_divergence              : 相對於 baseline (alpha=0) 的 KL 散度（若已計算）
    functional_score_raw       : 未去註解原始計分
    functional_score_code_only : 剝除單行／多行註解後的純程式碼函數式總分（核心指標）
    unique_functional_apis     : 去註解後出現的不重複函數式 API 種類數
    has_class_artifact         : 是否實際生成 .class 檔案
    generated_tokens           : 實際生成的非 padding token 數量
    is_truncated               : 是否未遇 EOS 即撞到 max_new_tokens 上限
    """
    alpha:                      float
    generated_text:             str
    functional_counts:          dict[str, int]
    functional_score:           int
    compilable:                 bool
    compile_message:            str
    kl_divergence:              float = float("nan")
    functional_score_raw:       int = 0
    functional_score_code_only: int = 0
    unique_functional_apis:     int = 0
    has_class_artifact:         bool = False
    generated_tokens:           int = 0
    is_truncated:               bool = False
    imperative_loop_count:      int = 0
    raw_generated_text:         str = ""


def _measure_generated_tokens(
    gen_token_ids: Sequence[int],
    eos_token_ids: set[int],
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[int, bool]:
    """
    精確計算 batch 生成結果中單條序列的實際生成 token 數與是否觸發截斷。
    """
    hit_eos = False
    count = 0
    for tok in gen_token_ids:
        if tok in eos_token_ids:
            count += 1
            hit_eos = True
            break
        if pad_token_id is not None and tok == pad_token_id:
            break
        count += 1
    is_truncated = (not hit_eos) and (count >= max_new_tokens)
    return count, is_truncated


def evaluate_steering_sweep(
    model: nn.Module,
    tokenizer,
    prompt: str,
    delta_v: torch.Tensor,
    layer_idx: int,
    alphas: Sequence[float] = (-0.40, -0.20, 0.0, 0.20, 0.40),
    max_new_tokens: int = 160,
    device: str = "cuda",
    keywords: Sequence[str] = FUNCTIONAL_JAVA_KEYWORDS,
) -> list[SteeringEvalResult]:
    """
    對指定 prompt 以單次 Batch 推論掃描所有 alpha 值，並批次進行去註解計分與 javac 驗證。

    Parameters
    ----------
    model          : 已載入的 CausalLM 模型
    tokenizer      : 對應的 Tokenizer
    prompt         : Java 8 開放式方法前綴 Prompt（結尾停在 '{'）
    delta_v        : 歸一化 Steering Vector（shape [d_model]）
    layer_idx      : 注入的 Transformer 層索引
    alphas         : 掃描的注入係數列表
    max_new_tokens : 最多生成的 token 數（預設 160）
    device         : 推論裝置
    keywords       : 關鍵字清單，預設 FUNCTIONAL_JAVA_KEYWORDS

    Returns
    -------
    list[SteeringEvalResult]，依 alphas 順序排列
    """
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc["input_ids"]
    attention_mask = enc.get("attention_mask", None)

    K = len(alphas)
    if K == 0:
        return []

    pad_token_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )

    # 複製成 [K, seq_len] batch，單次呼叫 model.generate() 同時完成所有 alpha 推論
    batch_input_ids = input_ids.repeat(K, 1)
    batch_attention_mask = attention_mask.repeat(K, 1) if attention_mask is not None else None
    alpha_tensor = torch.tensor(alphas, dtype=torch.float32)

    logger.info("evaluate_steering_sweep: 單次 Batch 推論 K=%d, alphas=%s ...", K, list(alphas))
    steering = SteeringHook(delta_v=delta_v, alpha=alpha_tensor, layer_idx=layer_idx)
    with steering.attach(model), torch.no_grad():
        out_ids = model.generate(
            batch_input_ids,
            attention_mask=batch_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
        )

    prompt_len = input_ids.shape[1]
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple, set)):
        eos_ids = {int(x) for x in raw_eos if x is not None}
    elif raw_eos is not None:
        eos_ids = {int(raw_eos)}
    else:
        eos_ids = set()

    generated_texts: list[str] = []
    raw_generated_texts: list[str] = []
    full_codes: list[str] = []
    counts_list: list[dict[str, int]] = []
    scores_code_list: list[int] = []
    scores_raw_list: list[int] = []
    unique_apis_list: list[int] = []
    loop_counts_list: list[int] = []
    gen_tokens_list: list[int] = []
    truncated_list: list[bool] = []

    for i in range(K):
        gen_ids = out_ids[i, prompt_len:].tolist()
        gen_tok_count, is_trunc = _measure_generated_tokens(
            gen_ids,
            eos_token_ids=eos_ids,
            pad_token_id=pad_token_id,
            max_new_tokens=max_new_tokens,
        )
        raw_gen = tokenizer.decode(out_ids[i, prompt_len:], skip_special_tokens=True)
        # 拼接完整類別並於外層 class 閉合處截斷尾部多餘文字
        full_code = truncate_at_class_close(prompt + raw_gen)
        trimmed_gen = full_code[len(prompt):]

        counts_code = count_functional_keywords(trimmed_gen, keywords, strip_comments=True)
        score_code = total_functional_score(counts_code)
        counts_raw = count_functional_keywords(trimmed_gen, keywords, strip_comments=False)
        score_raw = total_functional_score(counts_raw)
        unique_apis = sum(1 for v in counts_code.values() if v > 0)
        loop_cnt = count_imperative_loops(trimmed_gen)

        generated_texts.append(trimmed_gen)
        raw_generated_texts.append(raw_gen)
        full_codes.append(full_code)
        counts_list.append(counts_code)
        scores_code_list.append(score_code)
        scores_raw_list.append(score_raw)
        unique_apis_list.append(unique_apis)
        loop_counts_list.append(loop_cnt)
        gen_tokens_list.append(gen_tok_count)
        truncated_list.append(is_trunc)

    # Steering 評測：自動補標準 java.util.* / java.util.stream.* 匯入，且不限制 Java 8 版本（Java 8+ 皆可）
    compile_outcomes = verify_java_batch_compilable(
        full_codes,
        source_version=None,
        inject_standard_imports=True,
    )

    results: list[SteeringEvalResult] = []
    for i, alpha in enumerate(alphas):
        compilable, compile_msg = compile_outcomes[i]
        results.append(SteeringEvalResult(
            alpha=float(alpha),
            generated_text=generated_texts[i],
            functional_counts=counts_list[i],
            functional_score=scores_code_list[i],
            compilable=compilable,
            compile_message=compile_msg,
            kl_divergence=float("nan"),
            functional_score_raw=scores_raw_list[i],
            functional_score_code_only=scores_code_list[i],
            unique_functional_apis=unique_apis_list[i],
            has_class_artifact=compilable,
            generated_tokens=gen_tokens_list[i],
            is_truncated=truncated_list[i],
            imperative_loop_count=loop_counts_list[i],
            raw_generated_text=raw_generated_texts[i],
        ))

    return results


# ===========================================================================
# Smoke Test（僅在直接執行時啟用）
# ===========================================================================

if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Test A：Linear CKA
    # ------------------------------------------------------------------
    print("=== Test A：Linear CKA ===")
    N, D = 12, 256
    X = rng.standard_normal((N, D))
    Y = X @ (np.eye(D) + 0.1 * rng.standard_normal((D, D)))  # 高度相關
    Z = rng.standard_normal((N, D))                            # 無關

    cka_xy = linear_cka(X, Y)
    cka_xz = linear_cka(X, Z)
    print(f"  CKA(X, Y≈X) = {cka_xy:.4f}  (期望接近 1)")
    print(f"  CKA(X, Z=rand) = {cka_xz:.4f}")
    # 注意：在小樣本（N=12）高維度（D=256）情況下，CKA 有已知的正偏差（Nguyen et al., 2021）。
    # 此處驗證 (1) 與自身完全相關 ≈ 1，(2) 高度相關的 Y 比完全隨機的 Z 分數更高。
    cka_self = linear_cka(X, X)
    print(f"  CKA(X, X)      = {cka_self:.4f}  (期望 = 1.0)")
    assert abs(cka_self - 1.0) < 1e-6, f"CKA(X, X) 應為 1.0，實際：{cka_self}"
    assert cka_xy > cka_xz, "CKA 大小關係不符預期：高度相關的 Y 應比隨機 Z 更高"

    # ------------------------------------------------------------------
    # Test B：Procrustes Disparity（含 Thin-QR 子空間等價性驗證）
    # ------------------------------------------------------------------
    print("\n=== Test B：Procrustes Disparity（含 Thin-QR 等價性）===")
    disp_xx = procrustes_disparity(X, X)
    disp_xy = procrustes_disparity(X, Y)
    disp_xz = procrustes_disparity(X, Z)
    print(f"  Disp(X, X)      = {disp_xx:.6f}  (期望接近 0)")
    print(f"  Disp(X, Y≈X)    = {disp_xy:.4f}")
    print(f"  Disp(X, Z=rand) = {disp_xz:.4f}  (期望較大)")
    assert disp_xx < 1e-6, f"自身 Disparity 應為 0，實際：{disp_xx}"

    # 與直接全維度 orthogonal_procrustes 數值比對（確保誤差 < 1e-12）
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Xn, Yn = Xc / np.linalg.norm(Xc, "fro"), Yc / np.linalg.norm(Yc, "fro")
    R_full, _ = orthogonal_procrustes(Xn, Yn)
    disp_xy_full = float(np.linalg.norm(Xn @ R_full - Yn, "fro"))
    diff = abs(disp_xy - disp_xy_full)
    print(f"  Thin-QR vs 全維度 SVD 誤差 = {diff:.2e}  (期望 < 1e-12)")
    assert diff < 1e-12, f"Thin-QR 與全維度 Procrustes 誤差過大：{diff}"

    # ------------------------------------------------------------------
    # Test C：逐層計算 + AlignmentResult
    # ------------------------------------------------------------------
    print("\n=== Test C：compute_alignment（逐層）===")
    L = 28
    X_all = torch.from_numpy(rng.standard_normal((N, L, D)).astype(np.float32))
    Y_all = X_all + 0.05 * torch.randn(N, L, D)  # 高度相似
    res = compute_alignment(X_all, Y_all)
    print(res.summary())
    assert res.num_layers == L
    assert res.num_samples == N
    assert 0 <= res.best_cka_layer < L

    # ------------------------------------------------------------------
    # Test D：PCA 3D
    # ------------------------------------------------------------------
    print("\n=== Test D：PCA 3D ===")
    proj = pca_3d(X_all[:, res.best_cka_layer, :].numpy())
    assert proj.shape == (N, 3), f"PCA 輸出 shape 不符：{proj.shape}"
    print(f"  PCA 輸出 shape = {proj.shape}  ✅")

    # ------------------------------------------------------------------
    # Test E：select_key_layer
    # ------------------------------------------------------------------
    print("\n=== Test E：select_key_layer ===")
    for s in ("best_cka", "best_disp", "mid"):
        idx = select_key_layer(res, strategy=s)
        assert 0 <= idx < L, f"策略 '{s}' 回傳層索引超出範圍：{idx}"
        print(f"  strategy='{s}' → layer {idx}  ✅")

    # ------------------------------------------------------------------
    # Test F：count_functional_keywords（含去註解防假陽性測試）
    # ------------------------------------------------------------------
    print("\n=== Test F：count_functional_keywords（含去註解）===")
    sample_java = """
    // list.stream().filter(x -> x > 0).map(x -> x * 2).collect(Collectors.toList());
    /* .stream().filter().map().collect() */
    list.stream().filter(x -> x > 0).map(x -> x * 2).collect(Collectors.toList());
    """
    counts = count_functional_keywords(sample_java)
    score  = total_functional_score(counts)
    print(f"  counts = {counts}")
    print(f"  total_score = {score}  (期望 = 5，註解內不應計分)")
    assert score == 5, f"去註解後關鍵字分數應為 5，實際：{score}"

    comment_only_java = "// .stream().filter().map().collect(Collectors.toList())\n/* .stream() */"
    assert total_functional_score(count_functional_keywords(comment_only_java)) == 0, "純註解應計 0 分"
    print("  去註解假陽性防護測試通過  ✅")

    # ------------------------------------------------------------------
    # Test G：truncate_at_class_close 與 verify_java_compilable(.class 檢查)
    # ------------------------------------------------------------------
    print("\n=== Test G：Brace-matching 截斷與 .class 產物檢查 ===")
    noisy_java = """class Demo {
    public static int f() {
        String s = "}";
        return 1;
    }
}
Here is an explanation outside the class: .stream().filter()
"""
    truncated = truncate_at_class_close(noisy_java)
    assert truncated.endswith("}"), f"應在外層 class 閉合處截斷：{truncated!r}"
    assert "explanation" not in truncated
    ok_real, msg_real = verify_java_compilable(truncated)
    assert ok_real, f"合法類別應編譯通過：{msg_real}"

    ok_empty, msg_empty = verify_java_compilable("// just a comment\n/* nothing */")
    assert not ok_empty, "純註解無 .class 產物應判定 compilable=False"
    print(f"  純註解攔截訊息：{msg_empty}  ✅")

    batch_res = verify_java_batch_compilable([truncated, "// empty comment"])
    assert batch_res[0][0] is True and batch_res[1][0] is False, f"批次編譯結果不符：{batch_res}"
    print("  批次編譯回退檢查通過  ✅")

    # ------------------------------------------------------------------
    # Test H：Batch SteeringHook 廣播測試
    # ------------------------------------------------------------------
    print("\n=== Test H：Batch SteeringHook 廣播 ===")
    class _DummyLayer(nn.Module):
        def forward(self, x):
            return (x, None)

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DummyLayer() for _ in range(2)])

    dummy_model = _DummyModel()
    dv = torch.ones(8)
    dv = dv / dv.norm()
    alphas_t = torch.tensor([0.0, 0.25], dtype=torch.float32)
    sh = SteeringHook(delta_v=dv, alpha=alphas_t, layer_idx=1, model=dummy_model)

    h_in = torch.stack([
        torch.full((4, 8), 2.0),
        torch.full((4, 8), 4.0),
    ], dim=0)  # [2, 4, 8]
    with sh.attach(dummy_model):
        h_out, _ = dummy_model.model.layers[1](h_in)

    bn = h_in.norm(dim=-1, keepdim=True).mean(dim=1, keepdim=True)  # [2, 1, 1]
    expected_out = h_in + (alphas_t.view(-1, 1, 1) * bn) * dv
    assert torch.allclose(h_out[0], h_in[0]), "alpha=0.0 應無任何干預"
    assert torch.allclose(h_out, expected_out), "Batch 廣播計算結果不符預期"
    print("  Batch SteeringHook 廣播測試通過  ✅")

    # ------------------------------------------------------------------
    # Test I：compute_paired_highd_metrics 與 _measure_generated_tokens
    # ------------------------------------------------------------------
    print("\n=== Test I：高維成對幾何指標與生成 Token 截斷偵測 ===")
    X_pair = rng.standard_normal((N, D))
    Y_pair = X_pair + 0.01 * rng.standard_normal((N, D))
    hd = compute_paired_highd_metrics(X_pair, Y_pair)
    assert hd.cosine_sims.shape == (N,)
    assert hd.euclidean_dists.shape == (N,)
    assert hd.is_top1_nn.shape == (N,)
    assert hd.is_top1_nn.all(), "高度相似成對樣本應 100% Top-1 NN 命中"
    assert (hd.cosine_sims > 0.99).all()
    assert (hd.euclidean_dists < 0.2).all()

    tok_c1, tr1 = _measure_generated_tokens([10, 11, 2, 0, 0], {2}, 0, max_new_tokens=5)
    assert tok_c1 == 3 and tr1 is False, f"遇 EOS 應非截斷：{(tok_c1, tr1)}"
    tok_c2, tr2 = _measure_generated_tokens([10, 11, 12, 13, 14], {2}, 0, max_new_tokens=5)
    assert tok_c2 == 5 and tr2 is True, f"撞上限未遇 EOS 應為截斷：{(tok_c2, tr2)}"
    print("  高維成對幾何與截斷偵測測試通過  ✅")

    # ------------------------------------------------------------------
    # Test J：逐層中心化檢索、Q1–Q4、三錨點判定、迴圈計數與 Java 8+ 包裝編譯
    # ------------------------------------------------------------------
    print("\n=== Test J：中心化檢索、三錨點判定與 Steering Java 8+ 編譯包裝 ===")
    # 構造帶強共通偏置（模擬 Anchor Anisotropy）的測試張量
    shared_bias = np.full((1, 1, 128), 50.0, dtype=np.float32)
    base_py = rng.standard_normal((12, 10, 128)).astype(np.float32)
    base_ja = np.copy(base_py)
    # 淺層 0~3 加高雜訊（使 Q2 < Q3），層 4~9 低雜訊（使 Q2 > Q3）
    for l_i in range(4):
        base_ja[:, l_i, :] = rng.standard_normal((12, 128)).astype(np.float32) + 2.0
    for l_i in range(4, 10):
        base_ja[:, l_i, :] = base_py[:, l_i, :] + 0.05 * rng.standard_normal((12, 128)).astype(np.float32)

    ret = compute_centered_retrieval_layerwise(base_py + shared_bias, base_ja + shared_bias, seed=42)
    assert ret.top1_acc.shape == (10,) and ret.topic_top1_hits_p2j.shape == (12, 10)
    assert ret.top1_acc[5] > 0.9, f"深層中心化 Top-1 應接近 1.0，實際：{ret.top1_acc[5]}"
    q1_arr = compute_q1_same_lang_same_logic_layerwise(base_py + shared_bias, base_py + shared_bias + 0.01)
    assert q1_arr.shape == (10,) and (q1_arr > 0.99).all()

    anc = select_alignment_anchors(ret, num_layers=10)
    assert anc.has_crossover is True and anc.crossover_layer == 4, f"預期 crossover=4，實際：{anc}"
    assert anc.late_control_layer == 9
    print(f"  Anchors = {anc}  ✅")

    loop_code = "// for (int x : a) {}\nfor (int i = 0; i < 10; i++) { while (ok) { format(); } }"
    assert count_imperative_loops(loop_code) == 2, "應精確計入 1 個 for 與 1 個 while"

    modern_stream_java = """class StreamModern {
    public static List<Integer> process(List<Integer> xs) {
        var res = xs.stream().filter(x -> x > 0).collect(Collectors.toList());
        return res;
    }
}"""
    ok_modern, msg_modern = verify_java_compilable(
        modern_stream_java, source_version=None, inject_standard_imports=True
    )
    assert ok_modern, f"Steering Java 8+ 包裝編譯應通過：{msg_modern}"
    print("  中心化檢索、迴圈計數與 Java 8+ 包裝編譯測試通過  ✅")

    print("\n✅ 所有 geometry_metrics Smoke Test 通過！")
