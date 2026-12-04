#!/usr/bin/env python3
"""
scripts/run_batch_experiments.py — 多模型批次實驗 CLI 入口

本腳本之模型根目錄（--hf-root）與執行清單（--models / --model）皆與 Notebook 完全獨立。
未指定模型清單時會直接報錯提示，不預設執行任何模型。

範例用法：
  conda run -n llm-tools python scripts/run_batch_experiments.py \
      --models Qwen3-1.7B Qwen3-4B \
      --hf-root /data/llm-models/hf \
      --tag smoke_test
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.pipeline import ExperimentConfig, run_batch_experiments  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="多模型跨語言幾何流形同構性批次實驗執行器（需明確指定 --models / --model）",
    )
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        required=True,
        help="必填：要依序執行的模型資料夾名稱清單（無預設值，例如 --models Qwen3-1.7B Qwen3-4B）",
    )
    parser.add_argument(
        "--hf-root",
        type=Path,
        default=Path(os.environ.get("HF_LOCAL_ROOT", "/data/llm-models/hf")),
        help="本地 HuggingFace 模型根目錄（與 Notebook 獨立，預設讀取環境變數 HF_LOCAL_ROOT 或 /data/llm-models/hf）",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=PROJECT_ROOT / "corpus",
        help="語料根目錄（預設專案 corpus/）",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="實驗輸出根目錄（預設專案 outputs/）",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="實驗批次自訂後綴標籤（留空則僅用時間戳 run_YYYYMMDD_HHMMSS）",
    )
    parser.add_argument(
        "--axis",
        type=str,
        default="imperative_vs_functional",
        help="Activation Steering 軸向名稱（預設 imperative_vs_functional）",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[-0.40, -0.20, 0.0, 0.20, 0.40],
        help="Steering 雙向 alpha 掃描係數清單（預設 -0.40 -0.20 0.0 0.20 0.40）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=160,
        help="Cell 4 生成 token 上限（預設 160）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Cell 1 / Cell 4 殘差流抽取批次大小（預設 8）",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="推論精度（預設 bfloat16）",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    args = parse_args()

    if not args.hf_root.exists():
        raise FileNotFoundError(
            f"找不到模型根目錄：{args.hf_root}。請透過 --hf-root 或環境變數 HF_LOCAL_ROOT 指定正確路徑。"
        )

    config = ExperimentConfig(
        hf_local_root=args.hf_root,
        corpus_root=args.corpus_root,
        outputs_root=args.outputs_root,
        steering_axis=args.axis,
        alphas=tuple(args.alphas),
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        dtype_name=args.dtype,
        run_tag=args.tag,
    )

    run_dir, df_summary = run_batch_experiments(
        target_models=args.models,
        config=config,
    )

    print("\n" + "=" * 72)
    print(f"✅ 批次實驗完成：{run_dir}")
    print("=" * 72)
    if len(df_summary) > 0:
        print(df_summary.to_string(index=False))
    else:
        print("⚠️ 無成功完成之模型，請檢查各模型資料夾下的 error.log。")


if __name__ == "__main__":
    main()
