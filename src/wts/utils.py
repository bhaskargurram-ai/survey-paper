"""Small shared helpers: answer normalisation, EM/F1, abstention detection, JSONL IO."""
from __future__ import annotations

import hashlib
import json
import os
import re
import string
from collections import Counter
from typing import Iterable, Iterator


# ---------------------------------------------------------------- answers ---
def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation (lowercase, strip punctuation/articles/whitespace)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> float:
    p = normalize_answer(pred or "")
    return float(any(p == normalize_answer(g) for g in golds))


def cover_match(pred: str, golds: list[str]) -> float:
    """1 if any normalised gold answer is a substring of the normalised prediction.

    This is the "Acc" used by Self-RAG / FLARE-style papers. It rewards verbose
    answers, so always report it next to EM.
    """
    p = normalize_answer(pred or "")
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def f1_score(pred: str, golds: list[str]) -> float:
    best = 0.0
    p_toks = normalize_answer(pred or "").split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        common = Counter(p_toks) & Counter(g_toks)
        same = sum(common.values())
        if same == 0:
            continue
        prec, rec = same / len(p_toks), same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


_ABSTAIN_PATTERNS = [
    r"\bi (do not|don't) know\b", r"\bunknown\b", r"\bcannot (be )?(determined|answered|answer)\b",
    r"\bcan't (be )?(determined|answered|answer)\b", r"\bnot (enough|sufficient) information\b",
    r"\bno (reliable )?(answer|information)\b", r"\bunable to (find|answer|determine)\b",
    r"\binsufficient (information|evidence)\b", r"\bunanswerable\b", r"\bfalse premise\b",
    r"\bthere is no\b.*\b(record|evidence|information)\b",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)


def is_abstention(pred: str) -> bool:
    """Heuristic abstention detector. Validate it on a labelled sample (see notebook 08)."""
    if pred is None:
        return True
    s = pred.strip()
    return s == "" or bool(_ABSTAIN_RE.search(s))


# --------------------------------------------------------------------- io ---
def read_jsonl(path: str) -> Iterator[dict]:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:  # a torn last line after a Colab disconnect
                    continue


def append_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def stable_hash(*parts) -> str:
    return hashlib.sha1("␟".join(map(str, parts)).encode()).hexdigest()[:16]


def chunks(xs: list, n: int) -> Iterator[list]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
