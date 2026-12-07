#!/usr/bin/env python3
"""
scripts/eval_steering_correctness.py — 離線驗證 Steering 生成 Java 程式碼之功能正確率（Unit Test Pass Rate）

讀取既有 outputs/run_*/<model>/steering_<axis>.json（不需重跑 LLM），
針對每個 compilable=True 的生成結果拼接原始開放前綴與標準 import，
以真實 javac + java 執行對應題目的單元測資（含邊界條件與 3 秒防無窮迴圈逾時），
將「語法可編譯（compilable）」與「意圖正確（tests_passed）」分離統計。

範例用法：
  /home/frank_hsiao/.conda/envs/llm-tools/bin/python scripts/eval_steering_correctness.py \
      outputs/run_20261204_163136_phaseA_v2 outputs/run_20261204_165030_phaseB_v2
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry_metrics import _find_javac, wrap_java_with_standard_imports  # noqa: E402

# ---------------------------------------------------------------------------
# 各題單元測試 Harness（忠實對應 target_prompts_java8/*.java 的 Javadoc 規格）
# ---------------------------------------------------------------------------
TEST_HARNESS_BY_PROMPT: dict[str, str] = {
    "count_matching_prefixes": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        long r1 = count_matching_prefixes.process(Arrays.asList("apple", "apricot", "banana", null, "app"), "ap");
        if (r1 != 3L) throw new AssertionError("case1 expected 3, got " + r1);
        long r2 = count_matching_prefixes.process(Collections.emptyList(), "a");
        if (r2 != 0L) throw new AssertionError("case2 expected 0, got " + r2);
        long r3 = count_matching_prefixes.process(Arrays.asList(null, "b", "c"), "a");
        if (r3 != 0L) throw new AssertionError("case3 expected 0, got " + r3);
        System.out.println("PASS");
    }
}
""",
    "filter_even_squares": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        List<Integer> r1 = filter_even_squares.process(Arrays.asList(1, 2, 3, 4, -2, 0));
        if (!Arrays.asList(4, 16, 4, 0).equals(r1)) throw new AssertionError("case1 got " + r1);
        List<Integer> r2 = filter_even_squares.process(Arrays.asList(1, 3, 5));
        if (!Collections.emptyList().equals(r2)) throw new AssertionError("case2 got " + r2);
        List<Integer> r3 = filter_even_squares.process(Collections.emptyList());
        if (!Collections.emptyList().equals(r3)) throw new AssertionError("case3 got " + r3);
        System.out.println("PASS");
    }
}
""",
    "sum_positive_numbers": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        double r1 = sum_positive_numbers.process(Arrays.asList(-1.5, 0.0, 2.5, null, 3.0));
        if (Math.abs(r1 - 5.5) > 1e-6) throw new AssertionError("case1 expected 5.5, got " + r1);
        double r2 = sum_positive_numbers.process(Arrays.asList(-2.0, 0.0, null));
        if (Math.abs(r2 - 0.0) > 1e-6) throw new AssertionError("case2 expected 0.0, got " + r2);
        double r3 = sum_positive_numbers.process(Collections.emptyList());
        if (Math.abs(r3 - 0.0) > 1e-6) throw new AssertionError("case3 expected 0.0, got " + r3);
        System.out.println("PASS");
    }
}
""",
    "transform_string_uppercase": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        List<String> r1 = transform_string_uppercase.process(Arrays.asList("  hello ", "", null, "World"));
        if (!Arrays.asList("HELLO", "WORLD").equals(r1)) throw new AssertionError("case1 got " + r1);
        List<String> r2 = transform_string_uppercase.process(Arrays.asList("", null));
        if (!Collections.emptyList().equals(r2)) throw new AssertionError("case2 got " + r2);
        System.out.println("PASS");
    }
}
""",
    "find_first_peak_index": """
public class TestRunner {
    public static void main(String[] args) {
        int r1 = find_first_peak_index.process(new int[]{1, 3, 2, 5, 4});
        if (r1 != 1) throw new AssertionError("case1 expected 1, got " + r1);
        int r2 = find_first_peak_index.process(new int[]{1, 2, 3, 4});
        if (r2 != -1) throw new AssertionError("case2 expected -1, got " + r2);
        int r3 = find_first_peak_index.process(new int[]{5, 5, 5});
        if (r3 != -1) throw new AssertionError("case3 expected -1, got " + r3);
        int r4 = find_first_peak_index.process(new int[]{1, 2});
        if (r4 != -1) throw new AssertionError("case4 expected -1, got " + r4);
        System.out.println("PASS");
    }
}
""",
    "running_max_drawdown": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        double r1 = running_max_drawdown.process(Arrays.asList(10.0, 12.0, 9.0, 15.0, 11.0, 14.0));
        if (Math.abs(r1 - 4.0) > 1e-6) throw new AssertionError("case1 expected 4.0, got " + r1);
        double r2 = running_max_drawdown.process(Arrays.asList(1.0, 2.0, 3.0, 4.0));
        if (Math.abs(r2 - 0.0) > 1e-6) throw new AssertionError("case2 expected 0.0, got " + r2);
        double r3 = running_max_drawdown.process(Arrays.asList(10.0, null, 7.0, 8.0));
        if (Math.abs(r3 - 3.0) > 1e-6) throw new AssertionError("case3 expected 3.0, got " + r3);
        double r4 = running_max_drawdown.process(Collections.emptyList());
        if (Math.abs(r4 - 0.0) > 1e-6) throw new AssertionError("case4 expected 0.0, got " + r4);
        System.out.println("PASS");
    }
}
""",
    "pairwise_adjacent_diff": """
import java.util.*;
public class TestRunner {
    public static void main(String[] args) {
        List<Integer> r1 = pairwise_adjacent_diff.process(Arrays.asList(10, 13, 12, 7, 15), 3);
        if (!Arrays.asList(3, -5, 8).equals(r1)) throw new AssertionError("case1 got " + r1);
        List<Integer> r2 = pairwise_adjacent_diff.process(Arrays.asList(1, 2, 3), 5);
        if (!Collections.emptyList().equals(r2)) throw new AssertionError("case2 got " + r2);
        List<Integer> r3 = pairwise_adjacent_diff.process(Arrays.asList(42), 1);
        if (!Collections.emptyList().equals(r3)) throw new AssertionError("case3 got " + r3);
        System.out.println("PASS");
    }
}
""",
}


def _find_java_bin(javac_bin: str) -> str:
    p = Path(javac_bin).with_name("java")
    if p.exists():
        return str(p)
    return shutil.which("java") or "java"


def run_single_test(
    prompt_id: str,
    full_code: str,
    javac_bin: str,
    java_bin: str,
) -> tuple[bool, str]:
    harness = TEST_HARNESS_BY_PROMPT.get(prompt_id)
    if harness is None:
        return False, f"no harness for {prompt_id}"

    wrapped = wrap_java_with_standard_imports(full_code)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_file = tmp / f"{prompt_id}.java"
        test_file = tmp / "TestRunner.java"
        src_file.write_text(wrapped, encoding="utf-8")
        test_file.write_text(harness, encoding="utf-8")

        try:
            comp = subprocess.run(
                [javac_bin, str(src_file), str(test_file)],
                capture_output=True, text=True, timeout=20,
            )
            if comp.returncode != 0:
                return False, f"compile_err: {comp.stderr.strip()[:120]}"
            run = subprocess.run(
                [java_bin, "-cp", str(tmp), "TestRunner"],
                capture_output=True, text=True, timeout=3,
            )
            if run.returncode == 0 and "PASS" in run.stdout:
                return True, "PASS"
            err = (run.stderr or run.stdout).strip().splitlines()
            return False, f"runtime_err: {err[0][:120] if err else 'unknown'}"
        except subprocess.TimeoutExpired:
            return False, "timeout (>3s)"


def _upsert_manifest_entries(run_dir: Path, rel_paths: list[str]) -> None:
    """若 run_dir/manifest.json 存在，將新增的批次根目錄資料檔登記回 manifest.json。"""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list):
            return
        by_rel = {item.get("rel_path"): item for item in artifacts if isinstance(item, dict)}
        for rel_path in rel_paths:
            p = Path(rel_path)
            stem = p.stem
            ext = p.suffix.lstrip(".").lower()
            group = stem.split("_", 1)[0] if "_" in stem else stem
            by_rel[rel_path] = {
                "model": "_batch_root",
                "category": "data",
                "experiment_item": stem,
                "experiment_base": stem,
                "experiment_group": group,
                "layer": "",
                "layer_num": "",
                "is_debiased": False,
                "axis_name": "",
                "file_type": ext,
                "rel_path": rel_path,
            }
        manifest["artifacts"] = [by_rel[k] for k in sorted(by_rel)]
        manifest["generated_at"] = datetime.now().isoformat(timespec="seconds")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"WARN: 更新 manifest.json 失敗（{manifest_path}）：{exc}", file=sys.stderr)


def _persist_run_results(
    run_dir: Path,
    axis_name: str,
    model_records: dict[str, tuple[Path, list[dict[str, Any]]]],
    run_rows: list[dict[str, Any]],
) -> None:
    """將 tests_passed / test_msg 回寫至各模型 steering_<axis>.{json,csv} 並輸出批次 correctness_summary.{json,csv}。"""
    # 1. 回寫各模型 steering_<axis>.json 與 .csv
    for model_name, (js_path, recs) in model_records.items():
        js_path.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
        csv_path = js_path.with_suffix(".csv")
        if csv_path.is_file():
            df_csv = pd.read_csv(csv_path)
            if len(df_csv) == len(recs):
                df_csv["tests_passed"] = [bool(r.get("tests_passed", False)) for r in recs]
                df_csv["test_msg"] = [str(r.get("test_msg", "")) for r in recs]
                df_csv.to_csv(csv_path, index=False, encoding="utf-8")

    # 2. 產出批次層級 correctness_summary.csv 與 .json
    df_run = pd.DataFrame(run_rows)
    if len(df_run) == 0:
        return

    run_id = run_dir.name
    cfg_path = run_dir / "run_config.json"
    if cfg_path.is_file():
        try:
            run_id = str(json.loads(cfg_path.read_text(encoding="utf-8")).get("run_id") or run_id)
        except Exception:
            pass

    by_model_rows: list[dict[str, Any]] = []
    for model_name, grp in df_run.groupby("model", sort=False):
        total = int(len(grp))
        comp_cnt = int(grp["compilable"].sum())
        pass_cnt = int(grp["tests_passed"].sum())
        steered_func = grp[(grp["alpha"] > 0) & (grp["func_score"] > 0) & (grp["compilable"])]
        by_model_rows.append({
            "run_id": run_id,
            "model": model_name,
            "axis_name": axis_name,
            "total": total,
            "compilable_count": comp_cnt,
            "compile_rate": round(comp_cnt / max(total, 1), 4),
            "tests_passed_count": pass_cnt,
            "pass_rate": round(pass_cnt / max(total, 1), 4),
            "pass_given_compiled": round(pass_cnt / max(comp_cnt, 1), 4),
            "steered_func_count": int(len(steered_func)),
            "steered_func_passed": int(steered_func["tests_passed"].sum()),
            "steered_func_pass_rate": (
                round(float(steered_func["tests_passed"].mean()), 4) if len(steered_func) > 0 else None
            ),
        })

    summary_csv = run_dir / "correctness_summary.csv"
    summary_json = run_dir / "correctness_summary.json"
    pd.DataFrame(by_model_rows).to_csv(summary_csv, index=False, encoding="utf-8")

    payload = {
        "schema_version": "1.0",
        "run_id": run_id,
        "axis_name": axis_name,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "producer": "mech-interp-manifold/scripts/eval_steering_correctness.py",
        "by_model": by_model_rows,
    }
    summary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _upsert_manifest_entries(run_dir, ["correctness_summary.csv", "correctness_summary.json"])
    print(f"已寫入單元測試結果：{summary_csv}、{summary_json}（並更新 {len(model_records)} 個模型的 steering_{axis_name}.{{json,csv}}）")


def main() -> None:
    parser = argparse.ArgumentParser(description="離線驗證 Steering 生成碼之單元測試通過率")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="outputs/run_* 目錄清單")
    parser.add_argument("--axis", default="imperative_vs_functional")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="僅於終端機印出統計，不回寫 steering_*.{json,csv} 與 correctness_summary.{json,csv}",
    )
    args = parser.parse_args()

    javac_bin = _find_javac()
    java_bin = _find_java_bin(javac_bin)
    prompt_dir = PROJECT_ROOT / "corpus" / "steering" / args.axis / "target_prompts_java8"
    prompts = {f.stem: f.read_text(encoding="utf-8") for f in prompt_dir.glob("*.java")}

    all_rows: list[dict[str, Any]] = []
    tasks: list[tuple[int, str, str]] = []
    # 追蹤每筆 all_rows[idx] 對應的來源 run_dir 與原始 JSON record 參照，方便驗證完直接回寫
    row_refs: list[tuple[Path, dict[str, Any]]] = []
    records_by_run: dict[Path, dict[str, tuple[Path, list[dict[str, Any]]]]] = {}

    for run_dir in args.run_dirs:
        records_by_run[run_dir] = {}
        cfg_path = run_dir / "run_config.json"
        if cfg_path.exists():
            models = json.loads(cfg_path.read_text(encoding="utf-8")).get("target_models", [])
        else:
            models = sorted(p.name for p in run_dir.iterdir() if p.is_dir())

        for m in models:
            js_path = run_dir / m / f"steering_{args.axis}.json"
            if not js_path.exists():
                continue
            recs = json.loads(js_path.read_text(encoding="utf-8"))
            records_by_run[run_dir][m] = (js_path, recs)
            for r in recs:
                idx = len(all_rows)
                row = {
                    "run_dir": str(run_dir),
                    "model": r["model"],
                    "role": r.get("target_layer_role", "unknown"),
                    "layer": r["steer_layer"],
                    "prompt_id": r["prompt_id"],
                    "alpha": r["alpha"],
                    "func_score": r["functional_score_code_only"],
                    "loop_count": r.get("imperative_loop_count", 0),
                    "compilable": bool(r["compilable"]),
                    "tests_passed": False,
                    "test_msg": "not_compilable",
                }
                r["tests_passed"] = False
                r["test_msg"] = "not_compilable"
                all_rows.append(row)
                row_refs.append((run_dir, r))
                if row["compilable"] and r["prompt_id"] in prompts:
                    full_code = prompts[r["prompt_id"]] + r["generated_text"]
                    tasks.append((idx, r["prompt_id"], full_code))

    print(f"總計 {len(all_rows)} 筆紀錄，其中 {len(tasks)} 筆 compilable=True，啟動 {args.workers} 執行緒驗證單元測資...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {
            ex.submit(run_single_test, pid, code, javac_bin, java_bin): idx
            for idx, pid, code in tasks
        }
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            ok, msg = fut.result()
            all_rows[idx]["tests_passed"] = ok
            all_rows[idx]["test_msg"] = msg
            _, raw_rec = row_refs[idx]
            raw_rec["tests_passed"] = ok
            raw_rec["test_msg"] = msg

    if not args.no_write:
        for run_dir in args.run_dirs:
            run_rows = [row for row in all_rows if row["run_dir"] == str(run_dir)]
            _persist_run_results(run_dir, args.axis, records_by_run[run_dir], run_rows)

    df = pd.DataFrame(all_rows)

    print("\n=== 1. 各模型整體：編譯率 vs. 意圖正確率（Unit Test Pass Rate）===")
    m_sum = df.groupby("model", sort=False).agg(
        total=("compilable", "count"),
        compile_rate=("compilable", "mean"),
        pass_rate=("tests_passed", "mean"),
        pass_given_compiled=("tests_passed", lambda s: s.sum() / max(df.loc[s.index, "compilable"].sum(), 1)),
    ).round(3)
    print(m_sum.to_string())

    print("\n=== 2. 關鍵對照：中層 crossover 靶點各 α 下（函數式分數 / 迴圈數 / 編譯率 / 意圖正確率）===")
    cr = df[df["role"] == "crossover"]
    c_sum = cr.groupby(["model", "alpha"], sort=False)[
        ["func_score", "loop_count", "compilable", "tests_passed"]
    ].mean().round(3)
    print(c_sum.to_string())

    print("\n=== 3. 發生『風格成功轉成函數式 (func > 0 且 alpha > 0)』的樣本中，單元測試通過率 ===")
    steered_func = df[(df["alpha"] > 0) & (df["func_score"] > 0) & (df["compilable"])]
    if len(steered_func) > 0:
        sf_sum = steered_func.groupby("model", sort=False)["tests_passed"].agg(
            ["count", "sum", "mean"]
        ).rename(columns={"count": "n_steered_func", "sum": "n_passed", "mean": "pass_rate"}).round(3)
        print(sf_sum.to_string())

    print("\n=== 4. 編譯通過但單元測試失敗的常見錯誤（前 10 筆樣本）===")
    failed_runtime = df[(df["compilable"]) & (~df["tests_passed"])]
    print(f"總計 {len(failed_runtime)} / {df['compilable'].sum()} 筆編譯通過但未過測資：")
    if len(failed_runtime) > 0:
        print(failed_runtime[["model", "role", "alpha", "prompt_id", "test_msg"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
