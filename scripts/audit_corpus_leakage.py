#!/usr/bin/env python3
"""Cross-language leakage audit and non-neural retrieval baselines (v3 corpus acceptance gate).

Why this exists
---------------
H1 claims the model matches a Python program to its Java counterpart by algorithmic structure.
That claim only has teeth if the corpus cannot be solved without structure. This script asks the
question with zero neural networks:

1. Static leakage audit (per topic pair):
   - comments / docstrings left in either file (the anchor line is ignored);
   - string-literal fragments shared verbatim by the Python and Java file of the same topic;
   - user-bound identifiers that were not replaced by a placeholder (Struct_NN / fn_NN / var_NN);
   - "discriminative shared tokens": a sub-word or number that occurs in both files of topic i
     but in at most ``--max-df`` files of the other topics.
2. Non-neural retrieval baselines: build a 12x12 (Python x Java) similarity matrix from a
   cheap representation, then score bidirectional Top-1 / Top-3 exactly like the pipeline.
   Ties are scored by their expected value under random tie-breaking, so an empty channel
   yields exactly the chance rate. Significance comes from a label-permutation test; the
   gate baselines are corrected jointly with the max-statistic method (FWER).

Baselines and their role
------------------------
gate        (leakage that v3 must remove; must NOT beat chance)
  tfidf_nl        TF-IDF over sub-words of string literals + comments + numbers
  char4_nl        TF-IDF over character 4-grams of string literals + comments
reference   (non-structural information that cannot simply be deleted; report next to model scores)
  tfidf_all       everything above + code identifiers / keywords
  tfidf_code      code identifiers and keywords only (placeholders kept whole)
  tfidf_code_noph code identifiers and keywords, placeholders dropped
  api_concepts    standard-library API usage mapped to shared cross-language concepts
                  (heapq <-> PriorityQueue, hashlib <-> MessageDigest, ...). This is the
                  "API-semantic" rung of the ladder: high here means the topic set cannot
                  separate API knowledge from control-flow structure.
  len_lines       nearest within-language z-scored line count
  len_chars       nearest within-language z-scored character count

The API concept map below is hand-curated for the v2 corpus. Extend it when the corpus changes,
otherwise ``api_concepts`` under-estimates the API channel.

Usage
-----
    python scripts/audit_corpus_leakage.py --corpus-dir corpus --set debiased
    python scripts/audit_corpus_leakage.py --set debiased --json audit.json --permutations 20000

Exit code 0 = acceptance gate passed, 1 = failed, 2 = usage / input error.
Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import keyword
import math
import random
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ANCHOR = "END_LOGIC_BLOCK"
PLACEHOLDER_RE = re.compile(r"^(?:Struct|fn|var)_\d+$")
EPS = 1e-12

GATE_BASELINES = ("tfidf_nl", "char4_nl")
REFERENCE_BASELINES = (
    "tfidf_all",
    "tfidf_code",
    "tfidf_code_noph",
    "api_concepts",
    "len_lines",
    "len_chars",
)

# concept -> (Python identifiers, Java identifiers). Matched against raw identifier lexemes.
# Only names that are reasonably specific are listed; generic verbs (add/get/put/append) are not.
API_CONCEPTS: dict[str, tuple[set[str], set[str]]] = {
    "priority_queue": ({"heapq", "heappush", "heappop", "heapify", "heapreplace"}, {"PriorityQueue"}),
    "fifo_queue": ({"deque", "popleft", "appendleft"}, {"ArrayDeque", "Queue", "Deque", "LinkedList"}),
    "hash_digest": (
        {"hashlib", "sha256", "sha1", "md5", "hexdigest", "digest"},
        {"MessageDigest", "NoSuchAlgorithmException", "digest"},
    ),
    "sorted_search": (
        {"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"},
        {"TreeMap", "TreeSet", "ceilingKey", "ceilingEntry", "floorKey", "firstKey", "binarySearch", "tailMap"},
    ),
    "hash_map": ({"dict", "defaultdict", "OrderedDict"}, {"Map", "HashMap", "LinkedHashMap", "entrySet"}),
    "hash_set": ({"set", "frozenset"}, {"Set", "HashSet", "LinkedHashSet"}),
    "sequence": ({"list", "tuple"}, {"List", "ArrayList", "Arrays", "asList"}),
    "sort": ({"sorted", "sort"}, {"sort"}),
    "ordering": ({"__lt__", "__le__", "total_ordering"}, {"Comparable", "Comparator", "compareTo", "comparing"}),
    "enum": ({"Enum", "auto", "IntEnum"}, {"enum", "ordinal", "values", "valueOf"}),
    "abstract_type": ({"ABC", "abstractmethod", "Protocol"}, {"abstract", "interface", "implements"}),
    "function_object": ({"Callable", "lambda"}, {"Function", "BiFunction", "Consumer", "Supplier", "Predicate", "Runnable"}),
    "iterator": ({"__iter__", "__next__", "iter", "next"}, {"Iterator", "Iterable", "hasNext", "next", "iterator"}),
    "string_builder": ({"join"}, {"StringBuilder"}),
    "char_class": (
        {"isdigit", "isalpha", "isspace", "isalnum"},
        {"isDigit", "isLetter", "isWhitespace", "isLetterOrDigit", "Character"},
    ),
    "char_index": ({"ord", "chr"}, {"charAt", "toCharArray"}),
    "encoding": ({"encode", "decode"}, {"getBytes", "StandardCharsets", "UTF_8"}),
    "string_ops": (
        {"startswith", "endswith", "split", "strip", "lower", "upper"},
        {"startsWith", "endsWith", "split", "trim", "toLowerCase", "toUpperCase", "substring"},
    ),
    "min_max": ({"min", "max"}, {"min", "max"}),
    "math": ({"math", "sqrt", "floor", "ceil", "inf"}, {"Math", "sqrt", "floor", "ceil", "POSITIVE_INFINITY", "MAX_VALUE"}),
    "exc_bad_argument": ({"ValueError", "TypeError"}, {"IllegalArgumentException"}),
    "exc_bad_state": ({"RuntimeError"}, {"IllegalStateException", "RuntimeException", "UnsupportedOperationException"}),
    "exc_index": ({"IndexError"}, {"IndexOutOfBoundsException", "ArrayIndexOutOfBoundsException"}),
    "exc_missing": ({"KeyError", "StopIteration"}, {"NoSuchElementException"}),
    "assertion": ({"assert", "AssertionError"}, {"AssertionError"}),
}

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "final", "finally", "float",
    "for", "goto", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "try", "void",
    "volatile", "while", "true", "false", "null",
}
IDENT_EXEMPT = {"self", "cls", "_", "main", "args"}
# Method names a Java class must use verbatim to satisfy Object / Comparable / Comparator.
# Anything else that keeps a real name (fields like `next`, user methods like `startsWith`) is reported.
JAVA_OVERRIDE_EXEMPT = {"toString", "equals", "hashCode", "compareTo", "compare"}


# --------------------------------------------------------------------------------------------
# Lexing
# --------------------------------------------------------------------------------------------


@dataclass
class Lexed:
    code: list[str] = field(default_factory=list)  # identifiers and keywords (raw lexemes)
    strings: list[str] = field(default_factory=list)  # string-literal text (f-string pieces split)
    numbers: list[str] = field(default_factory=list)  # canonicalised numeric literals
    comments: list[str] = field(default_factory=list)  # comments + docstrings, anchor excluded
    user_idents: set[str] = field(default_factory=set)  # identifiers bound by the program itself


def canonical_number(lexeme: str) -> str:
    s = lexeme.replace("_", "")
    low = s.lower()
    if low.startswith(("0x", "0b", "0o")):
        try:
            return str(int(s.rstrip("lL"), 0))
        except ValueError:
            return low
    s = s.rstrip("lLfFdD") if not low.endswith(("e",)) else s
    try:
        return str(int(s))
    except ValueError:
        pass
    try:
        value = float(s)
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    except ValueError:
        return low


def _py_string_value(lexeme: str) -> str:
    try:
        value = ast.literal_eval(lexeme)
        if isinstance(value, bytes):
            return value.decode("latin-1")
        return str(value)
    except (ValueError, SyntaxError):
        # f-string on Python < 3.12: drop the prefix/quotes and turn {expr} into a separator
        body = re.sub(r"^[A-Za-z]*('''|\"\"\"|'|\")", "", lexeme)
        body = re.sub(r"('''|\"\"\"|'|\")$", "", body)
        return re.sub(r"\{[^{}]*\}", " \x00 ", body)


def _python_user_identifiers(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return {
        n
        for n in names
        if not PLACEHOLDER_RE.match(n) and n not in IDENT_EXEMPT and not (n.startswith("__") and n.endswith("__"))
    }


def lex_python(text: str) -> Lexed:
    tree = ast.parse(text)
    doc_spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                c = first.value
                doc_spans.append(((c.lineno, c.col_offset), (c.end_lineno, c.end_col_offset)))

    def in_docstring(tok: tokenize.TokenInfo) -> bool:
        return any(start <= tok.start and tok.end <= end for start, end in doc_spans)

    fstring_middle = getattr(tokenize, "FSTRING_MIDDLE", None)
    lex = Lexed(user_idents=_python_user_identifiers(tree))
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            if ANCHOR not in tok.string:
                lex.comments.append(tok.string.lstrip("#").strip())
        elif tok.type == tokenize.STRING:
            value = _py_string_value(tok.string)
            (lex.comments if in_docstring(tok) else lex.strings).append(value)
        elif fstring_middle is not None and tok.type == fstring_middle:
            lex.strings.append(tok.string)
        elif tok.type == tokenize.NAME:
            lex.code.append(tok.string)
        elif tok.type == tokenize.NUMBER:
            lex.numbers.append(canonical_number(tok.string))
    return lex


JAVA_TOKEN_RE = re.compile(
    r"""
    (?P<block>/\*[\s\S]*?\*/)
   |(?P<line>//[^\n]*)
   |(?P<string>"(?:[^"\\\n]|\\.)*")
   |(?P<char>'(?:[^'\\\n]|\\.)+')
   |(?P<number>(?<![\w$])(?:0[xX][0-9a-fA-F_]+[lL]?|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?\d+)?[lLfFdD]?|\.\d+(?:[eE][+-]?\d+)?[fFdD]?))
   |(?P<ident>[A-Za-z_$][A-Za-z0-9_$]*)
   |(?P<ws>\s+)
   |(?P<other>.)
    """,
    re.VERBOSE,
)
JAVA_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "0": "\0", "'": "'", '"': '"', "\\": "\\"}
JAVA_DECL_RE = re.compile(
    r"\b(?:[A-Z][\w$]*(?:<[^;=(){}]*>)?|int|long|double|float|boolean|char|byte|short)(?:\[\])*"
    r"\s+([A-Za-z_$][\w$]*)\s*(?=[=;,):(])"
)
JAVA_TYPE_DECL_RE = re.compile(r"\b(?:class|interface|enum)\s+([A-Za-z_$][\w$]*)")
JAVA_THIS_RE = re.compile(r"\bthis\s*\.\s*([A-Za-z_$][\w$]*)")


def _java_unescape(body: str) -> str:
    def repl(m: re.Match[str]) -> str:
        esc = m.group(1)
        if esc.startswith("u"):
            try:
                return chr(int(esc[1:], 16))
            except ValueError:
                return esc
        return JAVA_ESCAPES.get(esc, esc)

    return re.sub(r"\\(u[0-9a-fA-F]{4}|.)", repl, body)


def lex_java(text: str) -> Lexed:
    lex = Lexed()
    code_only: list[str] = []  # source with comments/literals blanked, for declaration heuristics
    for m in JAVA_TOKEN_RE.finditer(text):
        kind, value = m.lastgroup, m.group(0)
        if kind in ("block", "line"):
            if ANCHOR not in value:
                body = value[2:-2] if kind == "block" else value[2:]
                lex.comments.append(re.sub(r"^\s*\*+", "", body, flags=re.M).strip())
            code_only.append(" ")
        elif kind in ("string", "char"):
            lex.strings.append(_java_unescape(value[1:-1]))
            code_only.append('""')
        elif kind == "number":
            lex.numbers.append(canonical_number(value))
            code_only.append(value)
        else:
            if kind == "ident":
                lex.code.append(value)
            code_only.append(value)
    src = "".join(code_only)
    names = set(JAVA_DECL_RE.findall(src)) | set(JAVA_TYPE_DECL_RE.findall(src)) | set(JAVA_THIS_RE.findall(src))
    lex.user_idents = {
        n
        for n in names
        if not PLACEHOLDER_RE.match(n)
        and n not in JAVA_KEYWORDS
        and n not in IDENT_EXEMPT
        and n not in JAVA_OVERRIDE_EXEMPT
    }
    return lex


# --------------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------------

SUBWORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def subwords(text: str) -> list[str]:
    out: list[str] = []
    for part in re.split(r"[^A-Za-z0-9]+", text):
        for m in SUBWORD_RE.finditer(part):
            w = m.group(0).lower()
            if len(w) >= 2 or w.isdigit():
                out.append(w)
    return out


def code_tokens(idents: list[str], keep_placeholders: bool = True) -> list[str]:
    out: list[str] = []
    for ident in idents:
        if PLACEHOLDER_RE.match(ident):
            if keep_placeholders:
                out.append(ident.lower())
        else:
            out.extend(subwords(ident))
    return out


def nl_tokens(lex: Lexed) -> list[str]:
    toks: list[str] = []
    for s in lex.strings + lex.comments:
        toks.extend(subwords(s))
    toks.extend("#" + n for n in lex.numbers)
    return toks


def char_ngrams(texts: list[str], n: int = 4) -> list[str]:
    joined = re.sub(r"\s+", " ", " ".join(texts).lower()).strip()
    return [joined[i : i + n] for i in range(len(joined) - n + 1)]


def api_concepts(idents: list[str], lang: str) -> list[str]:
    side = 0 if lang == "py" else 1
    out: list[str] = []
    for ident in idents:
        for concept, names in API_CONCEPTS.items():
            if ident in names[side]:
                out.append(concept)
    return out


def literal_fragments(strings: list[str], min_len: int) -> set[str]:
    frags: set[str] = set()
    for s in strings:
        for piece in re.split(r"\x00|%[sdfr]|\{[^{}]*\}", s):
            norm = re.sub(r"\s+", " ", piece.lower()).strip(" :;,.-=|")
            if len(norm) >= min_len and re.search(r"[a-z0-9]", norm):
                frags.add(norm)
    return frags


def body_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip() and ANCHOR not in ln]


# --------------------------------------------------------------------------------------------
# Similarity and retrieval scoring
# --------------------------------------------------------------------------------------------

Matrix = list[list[float]]


def tfidf_similarity(py_bags: list[Counter[str]], java_bags: list[Counter[str]]) -> Matrix:
    docs = py_bags + java_bags
    n = len(docs)
    df: Counter[str] = Counter()
    for bag in docs:
        df.update(bag.keys())
    idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}

    def vec(bag: Counter[str]) -> dict[str, float]:
        v = {t: (1.0 + math.log(c)) * idf[t] for t, c in bag.items() if c > 0}
        norm = math.sqrt(sum(x * x for x in v.values()))
        return {t: x / norm for t, x in v.items()} if norm else {}

    def dot(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(t, 0.0) for t, x in a.items())

    pv, jv = [vec(b) for b in py_bags], [vec(b) for b in java_bags]
    return [[dot(p, j) for j in jv] for p in pv]


def length_similarity(py_vals: list[float], java_vals: list[float]) -> Matrix:
    def z(vals: list[float]) -> list[float]:
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        return [(v - mu) / sd for v in vals]

    zp, zj = z(py_vals), z(java_vals)
    return [[-abs(a - b) for b in zj] for a in zp]


def _credit(scores: list[float], target: int, k: int) -> float:
    """P(target is in the top-k) when ties are broken uniformly at random."""
    s = scores[target]
    greater = sum(1 for x in scores if x > s + EPS)
    equal = sum(1 for x in scores if abs(x - s) <= EPS)
    return min(1.0, max(0.0, (k - greater) / equal))


def credit_matrix(S: Matrix, k: int) -> Matrix:
    """M[i][j] = P2J credit of row i if j were its match + J2P credit of column j if i were its match."""
    n = len(S)
    cols = [[S[r][j] for r in range(n)] for j in range(n)]
    return [[_credit(S[i], j, k) + _credit(cols[j], i, k) for j in range(n)] for i in range(n)]


def bidir_score(M: Matrix, perm: list[int] | None = None) -> float:
    n = len(M)
    if perm is None:
        return sum(M[i][i] for i in range(n)) / (2 * n)
    return sum(M[i][perm[i]] for i in range(n)) / (2 * n)


def directional(S: Matrix, k: int) -> tuple[float, float]:
    n = len(S)
    p2j = sum(_credit(S[i], i, k) for i in range(n)) / n
    j2p = sum(_credit([S[r][i] for r in range(n)], i, k) for i in range(n)) / n
    return p2j, j2p


# --------------------------------------------------------------------------------------------
# Audit driver
# --------------------------------------------------------------------------------------------


@dataclass
class Pair:
    topic: str
    py_text: str
    java_text: str
    py: Lexed
    java: Lexed


def load_pairs(corpus_dir: Path, set_name: str) -> list[Pair]:
    py_dir = corpus_dir / set_name / "python_313"
    java_dir = corpus_dir / set_name / "java_8"
    if not py_dir.is_dir() or not java_dir.is_dir():
        raise FileNotFoundError(f"expected {py_dir} and {java_dir}")
    py_files = {p.stem: p for p in py_dir.glob("*.py") if not p.name.startswith(".")}
    java_files = {p.stem: p for p in java_dir.glob("*.java") if not p.name.startswith(".")}
    unpaired = sorted(set(py_files) ^ set(java_files))
    if unpaired:
        raise ValueError(f"unpaired topics: {', '.join(unpaired)}")
    pairs: list[Pair] = []
    for topic in sorted(py_files):
        py_text = py_files[topic].read_text(encoding="utf-8")
        java_text = java_files[topic].read_text(encoding="utf-8")
        pairs.append(Pair(topic, py_text, java_text, lex_python(py_text), lex_java(java_text)))
    return pairs


def static_audit(pairs: list[Pair], min_literal_len: int, max_df: int) -> dict:
    n = len(pairs)
    # document frequency per channel over all 2n files, keyed by (channel, token)
    doc_tokens: list[dict[str, set[str]]] = []
    for p in pairs:
        for lex in (p.py, p.java):
            doc_tokens.append(
                {
                    "code": set(code_tokens(lex.code, keep_placeholders=False)),
                    "nl": set(t for s in lex.strings + lex.comments for t in subwords(s)),
                    "numbers": set(lex.numbers),
                }
            )
    topics_out = []
    for i, p in enumerate(pairs):
        py_tok, j_tok = doc_tokens[2 * i], doc_tokens[2 * i + 1]
        others = [d for k, d in enumerate(doc_tokens) if k // 2 != i]
        discriminative: dict[str, list[str]] = {}
        for ch in ("nl", "numbers", "code"):
            shared = py_tok[ch] & j_tok[ch]
            disc = sorted(t for t in shared if sum(1 for d in others if t in d[ch]) <= max_df)
            if disc:
                discriminative[ch] = disc
        shared_literals = sorted(
            literal_fragments(p.py.strings, min_literal_len) & literal_fragments(p.java.strings, min_literal_len)
        )
        topics_out.append(
            {
                "topic": p.topic,
                "py_comment_count": len(p.py.comments),
                "java_comment_count": len(p.java.comments),
                "py_comment_examples": [c[:80] for c in p.py.comments[:3]],
                "java_comment_examples": [c[:80] for c in p.java.comments[:3]],
                "shared_literals": shared_literals,
                "py_unreplaced_identifiers": sorted(p.py.user_idents),
                "java_unreplaced_identifiers": sorted(p.java.user_idents),
                "discriminative_shared_tokens": discriminative,
            }
        )

    def count(pred) -> int:
        return sum(1 for t in topics_out if pred(t))

    checks = {
        "no_comments_or_docstrings": {
            "severity": "FAIL",
            "topics_failing": count(lambda t: t["py_comment_count"] or t["java_comment_count"]),
        },
        "no_shared_literals": {"severity": "FAIL", "topics_failing": count(lambda t: t["shared_literals"])},
        "no_unreplaced_identifiers": {
            "severity": "FAIL",
            "topics_failing": count(lambda t: t["py_unreplaced_identifiers"] or t["java_unreplaced_identifiers"]),
        },
        "no_discriminative_shared_nl_or_numbers": {
            "severity": "WARN",
            "topics_failing": count(
                lambda t: "nl" in t["discriminative_shared_tokens"] or "numbers" in t["discriminative_shared_tokens"]
            ),
        },
        "no_discriminative_shared_code_tokens": {
            "severity": "WARN",
            "topics_failing": count(lambda t: "code" in t["discriminative_shared_tokens"]),
        },
    }
    for c in checks.values():
        c["passed"] = c["topics_failing"] == 0
    return {"n_topics": n, "checks": checks, "topics": topics_out}


def build_similarities(pairs: list[Pair]) -> dict[str, Matrix]:
    def bags(fn) -> tuple[list[Counter[str]], list[Counter[str]]]:
        return [Counter(fn(p.py, "py", p.py_text)) for p in pairs], [Counter(fn(p.java, "java", p.java_text)) for p in pairs]

    feats = {
        "tfidf_nl": lambda lex, lang, text: nl_tokens(lex),
        "char4_nl": lambda lex, lang, text: char_ngrams(lex.strings + lex.comments),
        "tfidf_all": lambda lex, lang, text: nl_tokens(lex) + code_tokens(lex.code),
        "tfidf_code": lambda lex, lang, text: code_tokens(lex.code),
        "tfidf_code_noph": lambda lex, lang, text: code_tokens(lex.code, keep_placeholders=False),
        "api_concepts": lambda lex, lang, text: api_concepts(lex.code, lang),
    }
    sims = {name: tfidf_similarity(*bags(fn)) for name, fn in feats.items()}
    sims["len_lines"] = length_similarity(
        [len(body_lines(p.py_text)) for p in pairs], [len(body_lines(p.java_text)) for p in pairs]
    )
    sims["len_chars"] = length_similarity(
        [sum(map(len, body_lines(p.py_text))) for p in pairs], [sum(map(len, body_lines(p.java_text))) for p in pairs]
    )
    return sims


def baseline_tests(sims: dict[str, Matrix], gate: tuple[str, ...], B: int, seed: int) -> dict:
    n = len(next(iter(sims.values())))
    M1 = {name: credit_matrix(S, 1) for name, S in sims.items()}
    M3 = {name: credit_matrix(S, 3) for name, S in sims.items()}
    obs1 = {name: bidir_score(M) for name, M in M1.items()}
    obs3 = {name: bidir_score(M) for name, M in M3.items()}
    ge1 = Counter()
    ge3 = Counter()
    ge_fwer = Counter()
    rng = random.Random(seed)
    perm = list(range(n))
    for _ in range(B):
        rng.shuffle(perm)
        null1 = {name: bidir_score(M, perm) for name, M in M1.items()}
        gate_max = max((null1[g] for g in gate), default=-1.0)
        for name in sims:
            if null1[name] >= obs1[name] - EPS:
                ge1[name] += 1
            if bidir_score(M3[name], perm) >= obs3[name] - EPS:
                ge3[name] += 1
            if name in gate and gate_max >= obs1[name] - EPS:
                ge_fwer[name] += 1
    out = {}
    for name, S in sims.items():
        p2j1, j2p1 = directional(S, 1)
        out[name] = {
            "role": "gate" if name in gate else "reference",
            "top1_bidir": obs1[name],
            "top3_bidir": obs3[name],
            "top1_p2j": p2j1,
            "top1_j2p": j2p1,
            "p_top1": (1 + ge1[name]) / (B + 1),
            "p_top3": (1 + ge3[name]) / (B + 1),
            "p_top1_fwer_gate": (1 + ge_fwer[name]) / (B + 1) if name in gate else None,
        }
    return out


# --------------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------------


def _fmt_list(items: list[str], show: int) -> str:
    shown = ", ".join(repr(x) if " " in x else x for x in items[:show])
    return shown + (f", ... (+{len(items) - show})" if len(items) > show else "")


def format_report(set_name: str, audit: dict, tests: dict, alpha: float, B: int, show: int, verdict: bool) -> str:
    n = audit["n_topics"]
    L: list[str] = []
    L.append("=" * 96)
    L.append(f" Corpus leakage audit: set='{set_name}', {n} paired topics")
    L.append("=" * 96)
    for name, c in audit["checks"].items():
        status = "PASS" if c["passed"] else c["severity"]
        L.append(f" [{status:4}] {name:42} topics affected: {c['topics_failing']}/{n}")
    L.append("-" * 96)
    for t in audit["topics"]:
        lines: list[str] = []
        if t["py_comment_count"] or t["java_comment_count"]:
            ex = t["py_comment_examples"] or t["java_comment_examples"]
            lines.append(
                f"comments/docstrings py={t['py_comment_count']} java={t['java_comment_count']}  e.g. {ex[0]!r}"
            )
        if t["shared_literals"]:
            lines.append(f"shared literals ({len(t['shared_literals'])}): {_fmt_list(t['shared_literals'], show)}")
        if t["py_unreplaced_identifiers"]:
            lines.append(f"py unreplaced identifiers: {_fmt_list(t['py_unreplaced_identifiers'], show)}")
        if t["java_unreplaced_identifiers"]:
            lines.append(f"java unreplaced identifiers: {_fmt_list(t['java_unreplaced_identifiers'], show)}")
        for ch, toks in t["discriminative_shared_tokens"].items():
            lines.append(f"discriminative shared [{ch}]: {_fmt_list(toks, show)}")
        if lines:
            L.append(f" {t['topic']}")
            L.extend(f"    - {ln}" for ln in lines)
    L.append("-" * 96)
    L.append(f" Non-neural retrieval baselines (bidirectional; chance Top-1 {1/n:.1%}, Top-3 {min(1, 3/n):.1%}; B={B})")
    L.append(f" {'baseline':16} {'role':10} {'Top-1':>7} {'P2J':>7} {'J2P':>7} {'Top-3':>7} {'p(T1)':>8} {'p(T3)':>8} {'p FWER':>8}")
    for name, r in tests.items():
        fwer = f"{r['p_top1_fwer_gate']:.4f}" if r["p_top1_fwer_gate"] is not None else "-"
        L.append(
            f" {name:16} {r['role']:10} {r['top1_bidir']:7.1%} {r['top1_p2j']:7.1%} {r['top1_j2p']:7.1%}"
            f" {r['top3_bidir']:7.1%} {r['p_top1']:8.4f} {r['p_top3']:8.4f} {fwer:>8}"
        )
    L.append("-" * 96)
    L.append(" gate baselines must not beat chance (FWER-corrected p >= alpha);")
    L.append(" reference baselines are the non-structural ceiling a model score should be read against.")
    L.append(f" VERDICT: {'PASS' if verdict else 'FAIL'} (alpha={alpha})")
    L.append("=" * 96)
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus-dir", default="corpus", type=Path)
    ap.add_argument("--set", default="debiased", help="corpus subset under --corpus-dir (default: debiased)")
    ap.add_argument("--permutations", "-B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--gate", default=",".join(GATE_BASELINES), help="comma-separated gate baselines")
    ap.add_argument("--max-df", type=int, default=2, help="max other-topic files a token may appear in to count as discriminative")
    ap.add_argument("--min-literal-len", type=int, default=4)
    ap.add_argument("--show", type=int, default=8, help="max items listed per topic line")
    ap.add_argument("--json", type=Path, default=None, help="also write the full result as JSON")
    args = ap.parse_args()

    gate = tuple(g for g in args.gate.split(",") if g)
    unknown = set(gate) - set(GATE_BASELINES) - set(REFERENCE_BASELINES)
    if unknown:
        print(f"unknown baseline(s) in --gate: {sorted(unknown)}", file=sys.stderr)
        return 2
    try:
        pairs = load_pairs(args.corpus_dir, args.set)
    except (FileNotFoundError, ValueError, SyntaxError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    audit = static_audit(pairs, args.min_literal_len, args.max_df)
    tests = baseline_tests(build_similarities(pairs), gate, args.permutations, args.seed)
    static_ok = all(c["passed"] for c in audit["checks"].values() if c["severity"] == "FAIL")
    gate_ok = all(tests[g]["p_top1_fwer_gate"] >= args.alpha for g in gate)
    verdict = static_ok and gate_ok

    print(format_report(args.set, audit, tests, args.alpha, args.permutations, args.show, verdict))
    if args.json:
        payload = {
            "set": args.set,
            "params": {
                "permutations": args.permutations,
                "seed": args.seed,
                "alpha": args.alpha,
                "gate": list(gate),
                "max_df": args.max_df,
                "min_literal_len": args.min_literal_len,
            },
            "static_audit": audit,
            "baselines": tests,
            "passed": verdict,
        }
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
