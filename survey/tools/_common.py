"""Shared helpers for the survey pipeline tools (stdlib only).

The common record schema written by every search tool is ``RECORD_FIELDS``;
tools may append extra columns (e.g. ``citationCount``) after these.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

SURVEY_DIR = Path(__file__).resolve().parent.parent
QUERIES_JSON = SURVEY_DIR / "protocol" / "queries.json"
SEED_CSV = SURVEY_DIR / "corpus" / "corpus_seed.csv"

RECORD_FIELDS = ["id", "title", "abstract", "authors", "date", "primary_category", "url"]

# Taxonomy codes (kept here so every tool agrees on them).
AXIS_A = {"A1": "Whether (query-level gate)",
          "A2": "When (step-level trigger)",
          "A3": "How much / when to stop",
          "A4": "Which-or-none (tool necessity)"}
AXIS_B = {"B1": "External classifier", "B2": "Internal uncertainty",
          "B3": "Verbalized self-knowledge", "B4": "Hidden-state probe",
          "B5": "Evidence sufficiency", "B6": "Learned RL policy"}
AXIS_C = {"C1": "Training-free", "C2": "SFT", "C3": "Preference opt.", "C4": "RL (efficiency reward)"}
AXIS_D = {"D1": "Accuracy only", "D2": "Accuracy + cost",
          "D3": "Accuracy + abstention", "D4": "Budget-conditioned"}
CATEGORIES = {"T1": "Query-level adaptive retrieval",
              "T2": "Step-level / dynamic RAG",
              "T3": "RL-trained search agents",
              "T4": "Tool-call necessity",
              "T5": "Knowledge boundary & abstention",
              "T6": "Benchmarks & analyses",
              "T7": "Surveys (background)"}

_ARXIV_RE = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(v\d+)?(?![\d])")
_OLD_ARXIV_RE = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?")


def normalize_arxiv_id(value: str | None) -> str:
    """Return a version-less arXiv id from an id or URL, or '' if none found."""
    if not value:
        return ""
    value = str(value).strip()
    low = value.lower()
    # DOIs / S2 ids / non-arXiv URLs can contain digit patterns that look like arXiv ids
    if low.startswith(("doi:", "s2:", "10.")) or ("://" in low and "arxiv" not in low):
        return ""
    m = _ARXIV_RE.search(value)
    if m:
        return m.group(1)
    m = _OLD_ARXIV_RE.search(value)
    return m.group(1) if m else ""


def normalize_title(title: str | None) -> str:
    """Lower-case, strip accents, punctuation and whitespace for fuzzy-exact matching."""
    if not title:
        return ""
    t = unicodedata.normalize("NFKD", str(title))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.lower()
    return re.sub(r"[^a-z0-9]", "", t)


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    d = str(doi).strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    return d


def load_queries(path: Path | str = QUERIES_JSON) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(rows: Iterable[dict], path: Path | str, fields: list[str]) -> int:
    """Write dict rows to CSV with a fixed column order; returns number of rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
            n += 1
    return n


def split_multi(value) -> list[str]:
    """Split a ';'-separated multi-label cell into clean codes."""
    if value is None:
        return []
    s = str(value).strip()
    if not s or s.lower() in {"nan", "nr", "none"}:
        return []
    return [p.strip() for p in re.split(r"[;,|]", s) if p.strip()]


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


# ---------------------------------------------------------------------------
# Local boolean filter (Semantic-Scholar-style syntax) used for pre-filtering
# snowball candidates and for filtering ACL Anthology / OpenReview dumps with
# exactly the protocol's query strings.
#   +  AND      |  OR      -x  NOT      "a phrase"      ( ... ) grouping
# '+' binds tighter than '|'.
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r'\s*(?:(\()|(\))|(\+)|(\|)|(-)(?=["(\w])|"([^"]*)"|([^\s()+|"]+))')


def _norm_text(s: str) -> str:
    s = (s or "").lower().replace("-", " ")
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)) + " "


class BoolQuery:
    """Compile a boolean query once, then call ``.match(text)``.

    >>> BoolQuery('("adaptive retrieval" | "when to retrieve") + (LLM | "language model")').match(
    ...     "We study adaptive retrieval for LLMs")
    False
    >>> BoolQuery('("adaptive retrieval") + (LLM | LLMs)').match("Adaptive-retrieval for LLMs")
    True
    """

    def __init__(self, query: str):
        self.query = query
        self.tokens = self._tokenize(query)
        self.pos = 0
        self.tree = self._expr()
        if self.pos != len(self.tokens):
            raise ValueError(f"trailing tokens in query: {self.tokens[self.pos:]}")

    @staticmethod
    def _tokenize(q: str):
        toks, i = [], 0
        while i < len(q):
            m = _TOKEN_RE.match(q, i)
            if not m or m.end() == i:
                if q[i:].strip() == "":
                    break
                raise ValueError(f"cannot parse query near: {q[i:i + 20]!r}")
            i = m.end()
            lp, rp, plus, bar, neg, phrase, word = m.groups()
            if lp: toks.append(("(", None))
            elif rp: toks.append((")", None))
            elif plus: toks.append(("+", None))
            elif bar: toks.append(("|", None))
            elif neg: toks.append(("-", None))
            elif phrase is not None: toks.append(("T", phrase))
            elif word is not None: toks.append(("T", word))
        return toks

    def _peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def _expr(self):
        node = self._term()
        while self._peek() == "|":
            self.pos += 1
            node = ("or", node, self._term())
        return node

    def _term(self):
        node = self._factor()
        while self._peek() in ("+", "(", "T", "-"):  # implicit AND between adjacent factors
            if self._peek() == "+":
                self.pos += 1
            node = ("and", node, self._factor())
        return node

    def _factor(self):
        kind = self._peek()
        if kind == "-":
            self.pos += 1
            return ("not", self._factor())
        if kind == "(":
            self.pos += 1
            node = self._expr()
            if self._peek() != ")":
                raise ValueError("unbalanced parentheses")
            self.pos += 1
            return node
        if kind == "T":
            val = self.tokens[self.pos][1]
            self.pos += 1
            return ("term", _norm_text(val).strip())
        raise ValueError(f"unexpected token {kind!r} in {self.query!r}")

    def _eval(self, node, text: str) -> bool:
        op = node[0]
        if op == "term":
            return f" {node[1]} " in text
        if op == "not":
            return not self._eval(node[1], text)
        if op == "and":
            return self._eval(node[1], text) and self._eval(node[2], text)
        return self._eval(node[1], text) or self._eval(node[2], text)

    def match(self, text: str) -> bool:
        return self._eval(self.tree, _norm_text(text))


def protocol_filter(queries: dict | None = None):
    """Return a function(text)->list[block names matched] using the S2 blocks."""
    queries = queries or load_queries()
    compiled = {k: BoolQuery(v) for k, v in queries["semantic_scholar"]["blocks"].items()}

    def f(text: str) -> list[str]:
        return [k for k, bq in compiled.items() if bq.match(text)]
    return f
