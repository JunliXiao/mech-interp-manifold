#!/usr/bin/env python3
"""Corpus Verification Suite for Mechanistic Interpretability Geometric Manifold Experiments.

Validates:
1. Topic pairing across Python 3.13 and Java 8 corpora.
2. Line count constraints (100 to 200 lines recommended, 300 absolute ceiling).
3. Strict language version guardrails & forbidden syntax scanning:
   - Python 3.13: Modern generics required (list[T], dict[K, V], X | None);
                  legacy typing (typing.List, Optional, Union) forbidden.
                  Zero side effects (no network, file I/O, unseeded randomness, or system clock).
   - Java 8:      JDK 1.8 compatibility.
                  Forbidden modern Java features (var, List.of/Map.of/Set.of, record, switch expressions).
                  Zero side effects (no java.net, java.io.File, java.nio.file).
4. Real executor & compiler testing:
   - Python 3.13 execution & strict idempotency test.
   - Java 8 compilation (javac -source 8 -target 8) & JVM execution test.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ANSI color codes for terminal reporting
COLOR_RESET = "\033[0m"
COLOR_BOLD = "\033[1m"
COLOR_GREEN = "\033[32m"
COLOR_YELLOW = "\033[33m"
COLOR_RED = "\033[31m"
COLOR_CYAN = "\033[36m"
COLOR_GRAY = "\033[90m"


def find_python_tool() -> str:
    """Resolve Python 3.13 executable if present, otherwise fall back to current python."""
    for candidate in ["python3.13", "/opt/miniconda3/bin/python3.13", sys.executable]:
        resolved = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if resolved:
            return str(resolved)
    return sys.executable


def find_jdk_tool(tool_name: str) -> str:
    """Resolve JDK tool path (javac, java, javap) across system PATH and mise installations."""
    tool = shutil.which(tool_name)
    if tool:
        return tool
    mise_shim = Path.home() / ".local/share/mise/shims" / tool_name
    if mise_shim.exists() and os.access(mise_shim, os.X_OK):
        return str(mise_shim)
    mise_java_dir = Path.home() / ".local/share/mise/installs/java"
    if mise_java_dir.exists():
        for candidate in sorted(mise_java_dir.glob(f"*/bin/{tool_name}"), reverse=True):
            if candidate.exists() and os.access(candidate, os.X_OK):
                return str(candidate)
    for candidate in sorted(Path("/usr/lib/jvm").glob(f"*/bin/{tool_name}"), reverse=True):
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return tool_name


@dataclass
class CheckResult:
    topic: str
    language: str
    file_path: Path
    line_count: int
    lines_status: str  # "PASS", "WARN", "FAIL"
    lines_message: str
    syntax_status: str  # "PASS", "FAIL"
    syntax_errors: list[str] = field(default_factory=list)
    exec_status: str = "SKIP"  # "PASS", "FAIL", "SKIP"
    exec_errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.lines_status in ("PASS", "WARN")
            and self.syntax_status == "PASS"
            and self.exec_status in ("PASS", "SKIP")
        )


class PythonGuardrailChecker(ast.NodeVisitor):
    """AST Visitor enforcing Python 3.13 guardrails and zero-side-effects rules."""

    BANNED_TYPING_NAMES = {
        "List",
        "Dict",
        "Tuple",
        "Set",
        "FrozenSet",
        "Optional",
        "Union",
        "Type",
    }
    BANNED_MODULES = {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "shutil",
        "pathlib",
        "tempfile",
    }

    def __init__(self) -> None:
        self.errors: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            base_mod = alias.name.split(".")[0]
            if base_mod in self.BANNED_MODULES:
                self.errors.append(
                    f"Line {node.lineno}: Forbidden side-effect module imported: '{alias.name}'"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            base_mod = node.module.split(".")[0]
            if base_mod in self.BANNED_MODULES:
                self.errors.append(
                    f"Line {node.lineno}: Forbidden side-effect module imported: '{node.module}'"
                )
            if node.module == "typing":
                for alias in node.names:
                    if alias.name in self.BANNED_TYPING_NAMES:
                        self.errors.append(
                            f"Line {node.lineno}: Legacy typing construct 'typing.{alias.name}' is forbidden; "
                            f"use modern Python 3.13 built-in generics (e.g. list[T], dict[K, V], X | None)."
                        )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name):
            if node.value.id == "typing" and node.attr in self.BANNED_TYPING_NAMES:
                self.errors.append(
                    f"Line {node.lineno}: Legacy typing construct 'typing.{node.attr}' is forbidden; "
                    f"use modern Python 3.13 built-in generics."
                )
            if node.value.id == "time" and node.attr in ("time", "now", "monotonic"):
                self.errors.append(
                    f"Line {node.lineno}: Non-deterministic clock access 'time.{node.attr}' is forbidden."
                )
            if node.value.id == "datetime" and node.attr in ("now", "today", "utcnow"):
                self.errors.append(
                    f"Line {node.lineno}: Non-deterministic clock access 'datetime.{node.attr}' is forbidden."
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id == "open":
                self.errors.append(
                    f"Line {node.lineno}: File I/O via 'open()' is forbidden (zero side effects)."
                )
        self.generic_visit(node)


def check_python_file(
    file_path: Path,
    min_lines: int = 100,
    max_lines: int = 300,
    skip_exec: bool = False,
    python_bin: str | None = None,
) -> CheckResult:
    """Validate a Python 3.13 source file."""
    if python_bin is None:
        python_bin = find_python_tool()
    content = file_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    line_count = len(lines)
    topic = file_path.stem

    # 1. Line count check
    if line_count < min_lines:
        lines_status = "FAIL"
        lines_msg = f"Under minimum length ({line_count} < {min_lines} lines)"
    elif line_count > max_lines:
        lines_status = "FAIL"
        lines_msg = f"Exceeds absolute upper limit ({line_count} > {max_lines} lines)"
    elif line_count > 200:
        lines_status = "WARN"
        lines_msg = f"Within limits but above recommended 200 lines ({line_count} lines)"
    else:
        lines_status = "PASS"
        lines_msg = f"Optimal length ({line_count} lines)"

    # 2. Syntax & Guardrails check
    syntax_errors: list[str] = []
    try:
        tree = ast.parse(content, filename=str(file_path))
        checker = PythonGuardrailChecker()
        checker.visit(tree)
        syntax_errors.extend(checker.errors)
    except SyntaxError as e:
        syntax_errors.append(f"SyntaxError at line {e.lineno}: {e.msg}")

    syntax_status = "FAIL" if syntax_errors else "PASS"

    # 3. Execution & Idempotency check
    exec_errors: list[str] = []
    exec_status = "SKIP"
    if not skip_exec and syntax_status == "PASS":
        try:
            # Run 1
            proc1 = subprocess.run(
                [python_bin, str(file_path)],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if proc1.returncode != 0:
                exec_errors.append(
                    f"Execution failed (exit code {proc1.returncode}):\n{proc1.stderr.strip()}"
                )
            else:
                # Run 2 (verify strict idempotency & deterministic execution)
                proc2 = subprocess.run(
                    [python_bin, str(file_path)],
                    capture_output=True,
                    text=True,
                    timeout=12,
                )
                if proc2.returncode != 0:
                    exec_errors.append(
                        f"Second run failed during idempotency check:\n{proc2.stderr.strip()}"
                    )
                elif proc1.stdout != proc2.stdout:
                    exec_errors.append(
                        "Execution violated strict idempotency: consecutive runs produced differing output."
                    )
        except subprocess.TimeoutExpired:
            exec_errors.append("Execution timed out (> 12s). Infinite loop or heavy computation.")
        except Exception as e:
            exec_errors.append(f"Execution error: {e}")

        exec_status = "FAIL" if exec_errors else "PASS"

    return CheckResult(
        topic=topic,
        language="Python 3.13",
        file_path=file_path,
        line_count=line_count,
        lines_status=lines_status,
        lines_message=lines_msg,
        syntax_status=syntax_status,
        syntax_errors=syntax_errors,
        exec_status=exec_status,
        exec_errors=exec_errors,
    )


def check_java_guardrails(content: str) -> list[str]:
    """Scan Java source code for forbidden features (Java 9+ features or side-effect APIs)."""
    errors: list[str] = []

    # Strip comments and string literals to prevent false positives in text/comments
    stripped = re.sub(r"/\*[\s\S]*?\*/", "", content)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    stripped = re.sub(r'"(?:[^"\\]|\\.)*"', '""', stripped)
    stripped = re.sub(r"'(?:[^'\\]|\\.)*'", "''", stripped)

    lines = stripped.splitlines()
    for idx, line in enumerate(lines, start=1):
        # 1. Check for 'var' (Java 10+)
        if re.search(r"\bvar\s+[a-zA-Z_$][a-zA-Z0-9_$]*\s*=", line):
            errors.append(f"Line {idx}: Forbidden Java 10+ 'var' keyword detected.")

        # 2. Check for List.of / Map.of / Set.of (Java 9+)
        if re.search(r"\b(List|Map|Set)\.of\s*\(", line):
            errors.append(
                f"Line {idx}: Forbidden Java 9+ factory method (List.of/Map.of/Set.of). Use Arrays.asList() or Collections."
            )
        if re.search(r"\bMap\.ofEntries\s*\(", line):
            errors.append(f"Line {idx}: Forbidden Java 9+ Map.ofEntries() detected.")

        # 3. Check for 'record' declaration (Java 14+)
        if re.search(r"\b(?:public\s+|private\s+|protected\s+|static\s+)*record\s+[a-zA-Z_$]", line):
            errors.append(
                f"Line {idx}: Forbidden Java 14+ 'record' construct. Use standard Java 8 POJO."
            )

        # 4. Check for switch arrow syntax (Java 12/14+)
        if re.search(r"\bcase\s+[^:]+->", line):
            errors.append(
                f"Line {idx}: Forbidden modern switch arrow expression ('case ... ->'). Use standard Java 8 switch."
            )

        # 5. Check for side effects (File I/O, Network)
        if re.search(r"\bjava\.io\.(?:File|FileInputStream|FileOutputStream)\b", line):
            errors.append(f"Line {idx}: Forbidden File I/O detected (zero side effects).")
        if re.search(r"\bjava\.nio\.file\b", line):
            errors.append(f"Line {idx}: Forbidden File I/O detected (java.nio.file).")
        if re.search(r"\bjava\.net\b", line):
            errors.append(f"Line {idx}: Forbidden Network access detected (java.net).")

    return errors


def check_java_file(
    file_path: Path,
    min_lines: int = 100,
    max_lines: int = 300,
    skip_exec: bool = False,
    javac_bin: str | None = None,
    java_bin: str | None = None,
) -> CheckResult:
    """Validate a Java 8 source file."""
    if javac_bin is None:
        javac_bin = find_jdk_tool("javac")
    if java_bin is None:
        java_bin = find_jdk_tool("java")
    javap_bin = find_jdk_tool("javap")
    content = file_path.read_text(encoding="utf-8")
    lines = content.splitlines()
    line_count = len(lines)
    topic = file_path.stem

    # 1. Line count check
    if line_count < min_lines:
        lines_status = "FAIL"
        lines_msg = f"Under minimum length ({line_count} < {min_lines} lines)"
    elif line_count > max_lines:
        lines_status = "FAIL"
        lines_msg = f"Exceeds absolute upper limit ({line_count} > {max_lines} lines)"
    elif line_count > 200:
        lines_status = "WARN"
        lines_msg = f"Within limits but above recommended 200 lines ({line_count} lines)"
    else:
        lines_status = "PASS"
        lines_msg = f"Optimal length ({line_count} lines)"

    # 2. Syntax & Guardrails check
    syntax_errors = check_java_guardrails(content)
    syntax_status = "FAIL" if syntax_errors else "PASS"

    # 3. Compilation & Execution check
    exec_errors: list[str] = []
    exec_status = "SKIP"
    if not skip_exec and syntax_status == "PASS":
        with tempfile.TemporaryDirectory() as temp_dir:
            # Check compilation targeting Java 8
            compile_cmd = [
                javac_bin,
                "-Xlint:-options",
                "-source",
                "8",
                "-target",
                "8",
                "-d",
                temp_dir,
                str(file_path),
            ]
            try:
                proc = subprocess.run(
                    compile_cmd,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    exec_errors.append(f"javac compilation failed:\n{proc.stderr.strip()}")
                else:
                    # Check if there is a runnable class with main()
                    # Inspect class files
                    class_files = [f for f in os.listdir(temp_dir) if f.endswith(".class")]
                    main_classes = []
                    for cfile in class_files:
                        cname = cfile[:-6]
                        # Disassemble with javap to see if it has 'public static void main(java.lang.String[])'
                        javap_proc = subprocess.run(
                            [javap_bin, "-cp", temp_dir, cname],
                            capture_output=True,
                            text=True,
                        )
                        if "public static void main(java.lang.String[])" in javap_proc.stdout:
                            main_classes.append(cname)

                    if main_classes:
                        # Execute the first main class
                        run_target = main_classes[0]
                        run_proc1 = subprocess.run(
                            [java_bin, "-cp", temp_dir, run_target],
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        if run_proc1.returncode != 0:
                            exec_errors.append(
                                f"Java execution failed for class {run_target}:\n{run_proc1.stderr.strip()}"
                            )
                        else:
                            # Run 2 (verify strict idempotency)
                            run_proc2 = subprocess.run(
                                [java_bin, "-cp", temp_dir, run_target],
                                capture_output=True,
                                text=True,
                                timeout=10,
                            )
                            if run_proc2.returncode != 0:
                                exec_errors.append(
                                    f"Second Java run failed during idempotency check:\n{run_proc2.stderr.strip()}"
                                )
                            elif run_proc1.stdout != run_proc2.stdout:
                                exec_errors.append(
                                    "Java execution violated strict idempotency: consecutive runs produced differing output."
                                )
            except FileNotFoundError:
                exec_errors.append(
                    f"Compiler tool '{javac_bin}' not found. Please ensure JDK 8+ is available in PATH."
                )
            except subprocess.TimeoutExpired:
                exec_errors.append("Compilation or execution timed out (> 15s).")
            except Exception as e:
                exec_errors.append(f"Unexpected compilation/execution error: {e}")

        exec_status = "FAIL" if exec_errors else "PASS"

    return CheckResult(
        topic=topic,
        language="Java 8",
        file_path=file_path,
        line_count=line_count,
        lines_status=lines_status,
        lines_message=lines_msg,
        syntax_status=syntax_status,
        syntax_errors=syntax_errors,
        exec_status=exec_status,
        exec_errors=exec_errors,
    )


def verify_corpus(
    corpus_dir: Path | str = "corpus",
    mode: str = "parallel",
    skip_exec: bool = False,
    topic_filter: str | None = None,
    min_lines: int = 100,
    max_lines: int = 300,
    verbose: bool = False,
) -> tuple[list[CheckResult], dict[str, Any]]:
    """Run full verification on corpus files."""
    corpus_path = Path(corpus_dir).resolve()
    results: list[CheckResult] = []

    # Target subdirectories
    subdirs_to_check: list[tuple[str, Path, Path]] = []
    if mode in ("parallel", "all"):
        subdirs_to_check.append(
            (
                "parallel",
                corpus_path / "parallel" / "python_313",
                corpus_path / "parallel" / "java_8",
            )
        )
    if mode in ("debiased", "all"):
        subdirs_to_check.append(
            (
                "debiased",
                corpus_path / "debiased" / "python_313",
                corpus_path / "debiased" / "java_8",
            )
        )

    pairing_info: dict[str, Any] = {}

    for set_name, py_dir, java_dir in subdirs_to_check:
        py_files = {p.stem: p for p in py_dir.glob("*.py") if not p.name.startswith(".")}
        java_files = {p.stem: p for p in java_dir.glob("*.java") if not p.name.startswith(".")}

        all_topics = sorted(set(py_files.keys()) | set(java_files.keys()))
        if topic_filter:
            all_topics = [t for t in all_topics if topic_filter in t]

        paired = sorted(set(py_files.keys()) & set(java_files.keys()))
        py_only = sorted(set(py_files.keys()) - set(java_files.keys()))
        java_only = sorted(set(java_files.keys()) - set(py_files.keys()))

        pairing_info[set_name] = {
            "total_topics": len(all_topics),
            "paired_topics": paired,
            "py_only": py_only,
            "java_only": java_only,
        }

        # Check Python files
        for topic, py_file in py_files.items():
            if topic_filter and topic_filter not in topic:
                continue
            res = check_python_file(
                py_file,
                min_lines=min_lines,
                max_lines=max_lines,
                skip_exec=skip_exec,
            )
            results.append(res)

        # Check Java files
        for topic, java_file in java_files.items():
            if topic_filter and topic_filter not in topic:
                continue
            res = check_java_file(
                java_file,
                min_lines=min_lines,
                max_lines=max_lines,
                skip_exec=skip_exec,
            )
            results.append(res)

    return results, pairing_info


def format_table(results: list[CheckResult], pairing_info: dict[str, Any], verbose: bool) -> str:
    """Format check results as a human-readable table."""
    lines: list[str] = []
    lines.append("")
    lines.append(
        f"{COLOR_BOLD}{'=' * 85}{COLOR_RESET}"
    )
    lines.append(
        f"{COLOR_BOLD}{COLOR_CYAN} LLM Mechanistic Interpretability Manifold: Corpus Verification Report {COLOR_RESET}"
    )
    lines.append(
        f"{COLOR_BOLD}{'=' * 85}{COLOR_RESET}"
    )

    # Pairing Summary
    for set_name, p_data in pairing_info.items():
        total = p_data["total_topics"]
        paired = len(p_data["paired_topics"])
        py_only = len(p_data["py_only"])
        java_only = len(p_data["java_only"])
        lines.append(
            f" [Corpus: {COLOR_BOLD}{set_name}{COLOR_RESET}] "
            f"Total Topics: {total} | Paired: {COLOR_GREEN}{paired}{COLOR_RESET} | "
            f"Python only: {COLOR_YELLOW if py_only else COLOR_GRAY}{py_only}{COLOR_RESET} | "
            f"Java only: {COLOR_YELLOW if java_only else COLOR_GRAY}{java_only}{COLOR_RESET}"
        )
        if p_data["py_only"]:
            lines.append(f"   {COLOR_YELLOW}Missing Java counterpart:{COLOR_RESET} {', '.join(p_data['py_only'])}")
        if p_data["java_only"]:
            lines.append(f"   {COLOR_YELLOW}Missing Python counterpart:{COLOR_RESET} {', '.join(p_data['java_only'])}")
    lines.append(f"{COLOR_BOLD}{'-' * 85}{COLOR_RESET}")

    # Header
    col_fmt = "{:<32} {:<12} {:>7}  {:<10} {:<10} {:<8}"
    lines.append(
        COLOR_BOLD
        + col_fmt.format("Topic / File", "Language", "Lines", "Guardrails", "Exec/Comp", "Status")
        + COLOR_RESET
    )
    lines.append("-" * 85)

    if not results:
        lines.append(f"  {COLOR_GRAY}(No source files found in target corpus directories){COLOR_RESET}")

    total_pass = 0
    total_warn = 0
    total_fail = 0

    for r in results:
        # Format Line status
        if r.lines_status == "PASS":
            line_str = f"{r.line_count}"
        elif r.lines_status == "WARN":
            line_str = f"{COLOR_YELLOW}{r.line_count}*{COLOR_RESET}"
        else:
            line_str = f"{COLOR_RED}{r.line_count}!{COLOR_RESET}"

        # Format Syntax
        syntax_str = (
            f"{COLOR_GREEN}PASS{COLOR_RESET}"
            if r.syntax_status == "PASS"
            else f"{COLOR_RED}FAIL{COLOR_RESET}"
        )

        # Format Exec
        if r.exec_status == "PASS":
            exec_str = f"{COLOR_GREEN}PASS{COLOR_RESET}"
        elif r.exec_status == "FAIL":
            exec_str = f"{COLOR_RED}FAIL{COLOR_RESET}"
        else:
            exec_str = f"{COLOR_GRAY}SKIP{COLOR_RESET}"

        # Overall Status
        if r.passed:
            if r.lines_status == "WARN":
                status_str = f"{COLOR_YELLOW}WARN{COLOR_RESET}"
                total_warn += 1
            else:
                status_str = f"{COLOR_GREEN}OK{COLOR_RESET}"
                total_pass += 1
        else:
            status_str = f"{COLOR_RED}ERROR{COLOR_RESET}"
            total_fail += 1

        topic_display = r.topic[:31]
        lines.append(
            col_fmt.format(
                topic_display,
                r.language,
                line_str,
                syntax_str,
                exec_str,
                status_str,
            )
        )

        # Print details if failed or verbose
        if not r.passed or verbose:
            if r.lines_status != "PASS":
                lines.append(f"   {COLOR_GRAY}--> Line count: {r.lines_message}{COLOR_RESET}")
            for err in r.syntax_errors:
                lines.append(f"   {COLOR_RED}--> Guardrail Error: {err}{COLOR_RESET}")
            for err in r.exec_errors:
                lines.append(f"   {COLOR_RED}--> Exec Error: {err}{COLOR_RESET}")

    lines.append(f"{COLOR_BOLD}{'=' * 85}{COLOR_RESET}")
    summary_color = COLOR_GREEN if total_fail == 0 else COLOR_RED
    lines.append(
        f" Summary: Total Files: {len(results)} | "
        f"Passed: {COLOR_GREEN}{total_pass}{COLOR_RESET} | "
        f"Warnings: {COLOR_YELLOW}{total_warn}{COLOR_RESET} | "
        f"Failed: {summary_color}{total_fail}{COLOR_RESET}"
    )
    lines.append(f"{COLOR_BOLD}{'=' * 85}{COLOR_RESET}\n")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify corpus compliance for Mechanistic Interpretability Manifold experiments."
    )
    parser.add_argument(
        "--corpus-dir",
        default="corpus",
        help="Root corpus directory path (default: 'corpus')",
    )
    parser.add_argument(
        "--mode",
        choices=["parallel", "debiased", "all"],
        default="parallel",
        help="Which corpus subset to verify (default: 'parallel')",
    )
    parser.add_argument(
        "--skip-exec",
        action="store_true",
        help="Skip real python execution and javac compilation (static analysis only)",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Filter to a specific topic name (substring matching)",
    )
    parser.add_argument(
        "--min-lines",
        type=int,
        default=100,
        help="Minimum allowed lines per file (default: 100)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=300,
        help="Maximum allowed lines per file (default: 300)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed messages for all checks, even passing ones",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in JSON format",
    )

    args = parser.parse_args()

    results, pairing_info = verify_corpus(
        corpus_dir=args.corpus_dir,
        mode=args.mode,
        skip_exec=args.skip_exec,
        topic_filter=args.topic,
        min_lines=args.min_lines,
        max_lines=args.max_lines,
        verbose=args.verbose,
    )

    if args.json:
        payload = {
            "pairing_info": pairing_info,
            "results": [
                {
                    "topic": r.topic,
                    "language": r.language,
                    "file_path": str(r.file_path),
                    "line_count": r.line_count,
                    "lines_status": r.lines_status,
                    "lines_message": r.lines_message,
                    "syntax_status": r.syntax_status,
                    "syntax_errors": r.syntax_errors,
                    "exec_status": r.exec_status,
                    "exec_errors": r.exec_errors,
                    "passed": r.passed,
                }
                for r in results
            ],
            "all_passed": all(r.passed for r in results),
        }
        print(json.dumps(payload, indent=2))
    else:
        report = format_table(results, pairing_info, verbose=args.verbose)
        print(report)

    all_passed = all(r.passed for r in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
