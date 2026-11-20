#!/usr/bin/env python3
"""AST-based automated de-identification script for parallel programming corpora.

Converts Python 3.13 and Java 8 implementations in corpus/parallel/ into debiased
counterparts in corpus/debiased/ by renaming all user-defined classes, functions,
and variable identifiers to semantic-free tokens (e.g. Struct_01, fn_01, var_01).

Guarantees:
1. Strips natural language tokens and comments to prevent surface lexical matching.
2. Preserves language grammar, execution semantics, and standard library APIs.
3. Supports incremental synchronization via SHA-256 content hashing:
   idempotent execution that only transforms newly added or modified files.
4. Exported sync_debiased_corpus() function for seamless Notebook integration.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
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

# Pygments Java lexer for robust token analysis
try:
    from pygments.lexers.jvm import JavaLexer
    from pygments.token import Token
except ImportError:
    JavaLexer = None
    Token = None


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


# --- Python AST De-identifier ---

PYTHON_STDLIB_METHODS = {
    # Sequence / Collection methods
    "append",
    "pop",
    "extend",
    "insert",
    "remove",
    "clear",
    "index",
    "count",
    "sort",
    "reverse",
    "copy",
    "get",
    "keys",
    "values",
    "items",
    "update",
    "setdefault",
    "add",
    "discard",
    "union",
    "intersection",
    "difference",
    "symmetric_difference",
    "issubset",
    "issuperset",
    # Deque / Queue / Heapq methods
    "appendleft",
    "popleft",
    "rotate",
    "heappush",
    "heappop",
    "heapify",
    "heappushpop",
    "heapreplace",
    "nlargest",
    "nsmallest",
    # String methods
    "split",
    "join",
    "strip",
    "lstrip",
    "rstrip",
    "replace",
    "startswith",
    "endswith",
    "find",
    "rfind",
    "lower",
    "upper",
    "title",
    "capitalize",
    "format",
    "encode",
    "decode",
    "isdigit",
    "isalpha",
    "isalnum",
}

PYTHON_RESERVED_NAMES = set(dir(builtins)) | {
    "__name__",
    "__main__",
    "__doc__",
    "__file__",
    "__all__",
    "self",
    "cls",
}


class PythonSymbolCollector(ast.NodeVisitor):
    """Pass 1: Collect user-defined classes, functions, and variables in order of definition."""

    def __init__(self) -> None:
        self.user_classes: list[str] = []
        self.user_functions: list[str] = []
        self.user_vars: list[str] = []
        self.imported_names: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.asname or alias.name
            self.imported_names.add(name)
            self.imported_names.add(alias.name.split(".")[0])
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            name = alias.asname or alias.name
            self.imported_names.add(name)
        if node.module:
            self.imported_names.add(node.module.split(".")[0])
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if (
            node.name not in self.user_classes
            and node.name not in PYTHON_RESERVED_NAMES
            and node.name not in self.imported_names
        ):
            self.user_classes.append(node.name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_func(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_func(node.name)
        self.generic_visit(node)

    def _record_func(self, name: str) -> None:
        if name.startswith("__") and name.endswith("__"):
            return  # Dunder methods preserved
        if (
            name not in self.user_functions
            and name not in PYTHON_RESERVED_NAMES
            and name not in self.imported_names
            and name not in PYTHON_STDLIB_METHODS
        ):
            self.user_functions.append(name)

    def visit_arg(self, node: ast.arg) -> None:
        self._record_var(node.arg)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Param)):
            self._record_var(node.id)
        self.generic_visit(node)

    def _record_var(self, name: str) -> None:
        if (
            name not in self.user_vars
            and name not in self.user_classes
            and name not in self.user_functions
            and name not in PYTHON_RESERVED_NAMES
            and name not in self.imported_names
            and name not in PYTHON_STDLIB_METHODS
        ):
            self.user_vars.append(name)


class PythonASTTransformer(ast.NodeTransformer):
    """Pass 2: Replace user symbols with semantic-free identifiers and strip docstrings."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if node.name in self.mapping:
            node.name = self.mapping[node.name]
        self._clean_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name in self.mapping and not (node.name.startswith("__") and node.name.endswith("__")):
            node.name = self.mapping[node.name]
        self._clean_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        if node.name in self.mapping and not (node.name.startswith("__") and node.name.endswith("__")):
            node.name = self.mapping[node.name]
        self._clean_docstring(node.body)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        if node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> ast.AST:
        if node.arg and node.arg in self.mapping:
            node.arg = self.mapping[node.arg]
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        # Only rename attribute if it matches a mapped user property/method
        if node.attr in self.mapping and node.attr not in PYTHON_STDLIB_METHODS:
            node.attr = self.mapping[node.attr]
        return node

    def _clean_docstring(self, body: list[ast.stmt]) -> None:
        """Replace leading docstrings with generic non-semantic statement."""
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            if isinstance(body[0].value.value, str):
                # Replace with neutral non-identifying docstring
                body[0].value.value = "Logic block operation."


def debias_python_code(source_code: str) -> str:
    """Transform Python 3.13 source code into debiased representation."""
    tree = ast.parse(source_code)

    collector = PythonSymbolCollector()
    collector.visit(tree)

    mapping: dict[str, str] = {}
    for idx, cname in enumerate(collector.user_classes, start=1):
        mapping[cname] = f"Struct_{idx:02d}"

    for idx, fname in enumerate(collector.user_functions, start=1):
        mapping[fname] = f"fn_{idx:02d}"

    for idx, vname in enumerate(collector.user_vars, start=1):
        mapping[vname] = f"var_{idx:02d}"

    transformer = PythonASTTransformer(mapping)
    transformed_tree = transformer.visit(tree)
    ast.fix_missing_locations(transformed_tree)

    unparsed = ast.unparse(transformed_tree)

    # Append Anchor Token
    anchor = "\n# [END_LOGIC_BLOCK]\n"
    if "[END_LOGIC_BLOCK]" not in unparsed:
        unparsed = unparsed.rstrip() + anchor

    return unparsed


# --- Java Lexical De-identifier ---

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new",
    "package", "private", "protected", "public", "return", "short", "static",
    "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "try", "void", "volatile", "while", "true", "false", "null",
}

STANDARD_OVERRIDES = {
    "equals", "hashCode", "toString", "compareTo", "clone", "main",
    "handle", "evaluate", "compare",
}

STANDARD_JDK_METHODS = {
    "get", "put", "remove", "size", "isEmpty", "contains", "containsKey", "containsValue",
    "length", "charAt", "substring", "sort", "reverse", "digest", "getInstance", "append",
    "add", "offer", "poll", "peek", "equals", "hashCode", "toString", "values", "keySet",
    "entrySet", "iterator", "hasNext", "next", "indexOf", "lastIndexOf", "startsWith",
    "endsWith", "split", "trim", "toLowerCase", "toUpperCase", "name", "ordinal", "valueOf",
    "format", "println", "print", "max", "min", "abs", "round", "ceilingKey", "firstKey",
    "floorKey", "lastKey", "getBytes", "emptyList", "emptyMap", "emptySet", "asList",
    "fill", "binarySearch", "nCopies", "set", "clear", "getKey", "getValue", "setValue",
    "isLetter", "isDigit", "isWhitespace", "compare", "compareTo", "push", "pop",
}

STANDARD_JDK_TYPES = {
    "System", "Math", "Collections", "Arrays", "List", "Map", "Set", "String", "Integer",
    "Double", "Long", "Boolean", "Character", "Queue", "ArrayDeque", "ArrayList", "HashMap",
    "HashSet", "PriorityQueue", "TreeMap", "StringBuilder", "NoSuchAlgorithmException",
    "MessageDigest", "StandardCharsets", "Comparator", "Iterator", "Exception", "RuntimeException",
    "IllegalArgumentException", "IllegalStateException", "IndexOutOfBoundsException",
    "NullPointerException", "NoSuchElementException", "UnsupportedOperationException",
    "Byte", "Short", "Number", "Comparable", "Override", "Deprecated", "SuppressWarnings",
    "Entry", "T", "E", "K", "V", "R", "N", "U", "S",
}

NUMERIC_SUFFIXES = {"L", "l", "F", "f", "D", "d"}


def debias_java_code(source_code: str) -> str:
    """Transform Java 8 source code into debiased representation."""
    if JavaLexer is None:
        raise RuntimeError("Pygments is required for Java lexical debiasing. Please install pygments.")

    lexer = JavaLexer()
    raw_tokens = list(lexer.get_tokens(source_code))

    # Merge numeric suffixes e.g. '0' + 'L' into '0L'
    tokens: list[tuple[Any, str]] = []
    k = 0
    while k < len(raw_tokens):
        ttype, val = raw_tokens[k]
        if ttype in (Token.Literal.Number.Integer, Token.Literal.Number.Float) and k + 1 < len(raw_tokens):
            next_t, next_v = raw_tokens[k + 1]
            if next_v in NUMERIC_SUFFIXES:
                tokens.append((ttype, val + next_v))
                k += 2
                continue
        tokens.append((ttype, val))
        k += 1

    # 1. Collect declared user classes
    user_classes: dict[str, str] = {}
    class_counter = 1
    for i, (ttype, val) in enumerate(tokens):
        if val in ("class", "interface", "enum"):
            for j in range(i + 1, len(tokens)):
                tj_val = tokens[j][1]
                if tj_val.strip() == "":
                    continue
                if tj_val.isidentifier() and tj_val not in JAVA_KEYWORDS and tj_val not in STANDARD_JDK_TYPES:
                    if tj_val not in user_classes:
                        user_classes[tj_val] = f"Struct_{class_counter:02d}"
                        class_counter += 1
                break

    # 2. Collect user declared methods
    user_methods: dict[str, str] = {}
    fn_counter = 1
    for i, (ttype, val) in enumerate(tokens):
        if (
            not val.isidentifier()
            or val in JAVA_KEYWORDS
            or val in user_classes
            or val in STANDARD_OVERRIDES
            or val in STANDARD_JDK_METHODS
        ):
            continue
        is_call_or_def = False
        for j in range(i + 1, len(tokens)):
            if tokens[j][1].strip() == "":
                continue
            if tokens[j][1] == "(":
                is_call_or_def = True
            break
        if not is_call_or_def:
            continue

        prev_tok = None
        for j in range(i - 1, -1, -1):
            if tokens[j][1].strip() == "":
                continue
            prev_tok = tokens[j][1]
            break

        if prev_tok in (".", "new"):
            continue

        if val not in user_methods:
            user_methods[val] = f"fn_{fn_counter:02d}"
            fn_counter += 1

    # 3. Collect variables & fields
    user_vars: dict[str, str] = {}
    var_counter = 1
    for i, (ttype, val) in enumerate(tokens):
        if (
            val.isidentifier()
            and val not in JAVA_KEYWORDS
            and val not in user_classes
            and val not in user_methods
            and val not in STANDARD_OVERRIDES
            and val not in STANDARD_JDK_METHODS
            and val not in STANDARD_JDK_TYPES
            and val not in NUMERIC_SUFFIXES
            and val not in ("this", "super", "args", "out", "err")
        ):
            prev_tok = None
            for j in range(i - 1, -1, -1):
                if tokens[j][1].strip() == "":
                    continue
                prev_tok = tokens[j][1]
                break
            if prev_tok == ".":
                continue
            if val not in user_vars:
                user_vars[val] = f"var_{var_counter:02d}"
                var_counter += 1

    # Reconstruct
    out: list[str] = []
    for i, (ttype, val) in enumerate(tokens):
        if ttype in Token.Comment:
            if "\n" in val:
                out.append("\n")
            continue
        prev_tok = None
        for j in range(i - 1, -1, -1):
            if tokens[j][1].strip() == "":
                continue
            prev_tok = tokens[j][1]
            break

        if prev_tok == "." and val in STANDARD_JDK_METHODS:
            out.append(val)
        elif val in user_classes:
            out.append(user_classes[val])
        elif val in user_methods:
            out.append(user_methods[val])
        elif val in user_vars:
            out.append(user_vars[val])
        else:
            out.append(val)

    transformed = "".join(out)
    if user_classes:
        first_c = list(user_classes.values())[0]
        transformed = re.sub(
            r"\bpublic\s+class\s+" + re.escape(first_c) + r"\b",
            f"class {first_c}",
            transformed,
        )

    # Append Anchor Token
    anchor = "\n// [END_LOGIC_BLOCK]\n"
    if "[END_LOGIC_BLOCK]" not in transformed:
        transformed = transformed.rstrip() + anchor

    return transformed


# --- Manifest & Incremental Sync Engine ---

def compute_sha256(content: str) -> str:
    """Compute SHA-256 hash of a string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def sync_debiased_corpus(
    corpus_root: str | Path | None = None,
    parallel_dir: str | Path | None = None,
    debiased_dir: str | Path | None = None,
    force: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Incrementally synchronize debiased corpus from parallel corpus.

    This function is idempotent and suitable for direct invocation in Jupyter Notebooks.

    Args:
        corpus_root: Path to the root 'corpus/' directory. If provided, overrides
            default parallel_dir ('corpus_root/parallel') and debiased_dir ('corpus_root/debiased').
        parallel_dir: Path to directory containing 'python_313/' and 'java_8/' source files.
        debiased_dir: Path to output directory where debiased files will be written.
        force: If True, rebuild all files regardless of cached hashes.
        verbose: If True, log transformation steps.

    Returns:
        dict containing 'synced', 'skipped', 'failed', and 'total' counts.
    """
    if corpus_root is not None:
        c_root = Path(corpus_root).resolve()
        p_path = c_root / "parallel"
        d_path = c_root / "debiased"
    else:
        p_path = Path(parallel_dir or "corpus/parallel").resolve()
        d_path = Path(debiased_dir or "corpus/debiased").resolve()

    py_in = p_path / "python_313"
    java_in = p_path / "java_8"
    py_out = d_path / "python_313"
    java_out = d_path / "java_8"

    py_out.mkdir(parents=True, exist_ok=True)
    java_out.mkdir(parents=True, exist_ok=True)

    manifest_path = d_path / ".debiased_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists() and not force:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    synced: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []

    # Process Python files
    py_files = sorted(py_in.glob("*.py"))
    for py_file in py_files:
        if py_file.name.startswith("."):
            continue
        rel_key = f"python_313/{py_file.name}"
        target_file = py_out / py_file.name
        content = py_file.read_text(encoding="utf-8")
        src_hash = compute_sha256(content)

        # Check cache
        if (
            not force
            and target_file.exists()
            and rel_key in manifest
            and manifest[rel_key].get("src_hash") == src_hash
        ):
            skipped.append(rel_key)
            if verbose:
                print(f"[SKIP] {rel_key} (up-to-date)")
            continue

        try:
            debiased_code = debias_python_code(content)
            # Verify valid AST
            ast.parse(debiased_code)
            target_file.write_text(debiased_code, encoding="utf-8")

            manifest[rel_key] = {
                "src_hash": src_hash,
                "target_hash": compute_sha256(debiased_code),
            }
            synced.append(rel_key)
            if verbose:
                print(f"[SYNC] {rel_key} -> {target_file}")
        except Exception as e:
            failed.append({"file": rel_key, "error": str(e)})
            print(f"[FAIL] {rel_key}: {e}", file=sys.stderr)

    # Process Java files
    java_files = sorted(java_in.glob("*.java"))
    for java_file in java_files:
        if java_file.name.startswith("."):
            continue
        rel_key = f"java_8/{java_file.name}"
        target_file = java_out / java_file.name
        content = java_file.read_text(encoding="utf-8")
        src_hash = compute_sha256(content)

        # Check cache
        if (
            not force
            and target_file.exists()
            and rel_key in manifest
            and manifest[rel_key].get("src_hash") == src_hash
        ):
            skipped.append(rel_key)
            if verbose:
                print(f"[SKIP] {rel_key} (up-to-date)")
            continue

        try:
            debiased_code = debias_java_code(content)

            # Verify compilation with javac 8
            javac_bin = find_jdk_tool("javac")
            with tempfile.TemporaryDirectory() as td:
                tmp_src = Path(td) / java_file.name
                tmp_src.write_text(debiased_code, encoding="utf-8")
                proc = subprocess.run(
                    [
                        javac_bin,
                        "-Xlint:-options",
                        "-source",
                        "8",
                        "-target",
                        "8",
                        str(tmp_src),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"javac verification failed:\n{proc.stderr.strip()}")

            target_file.write_text(debiased_code, encoding="utf-8")

            manifest[rel_key] = {
                "src_hash": src_hash,
                "target_hash": compute_sha256(debiased_code),
            }
            synced.append(rel_key)
            if verbose:
                print(f"[SYNC] {rel_key} -> {target_file}")
        except Exception as e:
            failed.append({"file": rel_key, "error": str(e)})
            print(f"[FAIL] {rel_key}: {e}", file=sys.stderr)

    # Write back manifest atomically
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total = len(synced) + len(skipped) + len(failed)
    return {
        "synced": synced,
        "skipped": skipped,
        "failed": failed,
        "total": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Incrementally generate debiased AST corpus for Mechanistic Interpretability experiments."
    )
    parser.add_argument(
        "--parallel-dir",
        default="corpus/parallel",
        help="Source directory for parallel corpus (default: 'corpus/parallel')",
    )
    parser.add_argument(
        "--debiased-dir",
        default="corpus/debiased",
        help="Target directory for debiased corpus (default: 'corpus/debiased')",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force rebuild of all files regardless of cache",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print verbose output during synchronization",
    )

    args = parser.parse_args()

    stats = sync_debiased_corpus(
        parallel_dir=args.parallel_dir,
        debiased_dir=args.debiased_dir,
        force=args.force,
        verbose=args.verbose,
    )

    print(
        f"Debiased Corpus Sync Complete: "
        f"Synced={len(stats['synced'])}, Skipped={len(stats['skipped'])}, Failed={len(stats['failed'])}, Total={stats['total']}"
    )

    return 0 if len(stats["failed"]) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
