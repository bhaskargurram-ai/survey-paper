#!/usr/bin/env python3
"""LLM second screener for title/abstract screening (PROTOCOL.md section 7).

Applies the protocol's inclusion/exclusion criteria to each record's title and
abstract through any OpenAI-compatible ``/chat/completions`` endpoint (OpenAI,
Together, OpenRouter, a local vLLM server on Colab, ...), and returns strict JSON:

    {"label": "include|exclude|maybe", "exclusion_code": "E1_always_retrieve|...|",
     "reason": "...", "axis_A": ["A1"], "axis_B": ["B2"], "axis_C": ["C1"],
     "axis_D": ["D2"], "failure_modes": ["over_search"]}

Configuration (environment variables, CLI flags override):

    LLM_BASE_URL   default http://localhost:8000/v1   (falls back to OPENAI_BASE_URL)
    LLM_MODEL      e.g. Qwen/Qwen2.5-32B-Instruct      (falls back to OPENAI_MODEL)
    LLM_API_KEY    "EMPTY" for vLLM                    (falls back to OPENAI_API_KEY)

Every response is appended to a JSONL cache keyed by (record id, prompt hash,
model), so an interrupted run resumes where it stopped and re-runs are free.
Changing the prompt or model invalidates only the affected cache keys.

Local vLLM on Colab (example):

    !pip install vllm
    !nohup python -m vllm.entrypoints.openai.api_server \\
        --model Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 --port 8000 &
    %env LLM_BASE_URL=http://localhost:8000/v1
    %env LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
    %env LLM_API_KEY=EMPTY
    !python survey/tools/screen_llm.py data/merged.csv -o data/screen_llm.csv --workers 16

``--backend mock`` runs a deterministic keyword heuristic instead of an LLM; it
exists only to test the pipeline offline and must never be used for the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import eprint, protocol_filter  # noqa: E402

PROMPT_VERSION = "screen-v1.0"

SYSTEM_PROMPT = """You are the second screener in a systematic literature review. You judge ONE paper from its title and abstract only, following the written eligibility criteria exactly. Be conservative: if the abstract is ambiguous but plausibly eligible, answer "maybe". Respond with a single JSON object and nothing else."""

CRITERIA = """REVIEW TOPIC: how a large language model (LLM) decides WHETHER, WHEN, HOW OFTEN, or WHEN TO STOP invoking retrieval, web search, or tools (including the option of not calling anything), with explicit treatment of necessity, cost, budget, stopping, or abstention.

INCLUDE only if ALL hold:
I1  The paper proposes, analyzes, or benchmarks how an LLM decides whether/when/how often/when to stop calling retrieval, search, or tools.
I2  It explicitly treats at least one of: retrieval/tool NECESSITY, COST (calls/tokens/latency/money), BUDGET, STOPPING/termination, or ABSTENTION in connection with external calls. Fixed-schedule interleaving (e.g. retrieve at every reasoning step) qualifies only if the schedule or its cost is analyzed.
I3  First version 2022 or later.
I4  A scholarly paper (preprint or peer-reviewed).

EXCLUDE (give the code) if any holds:
E1_always_retrieve           retrieval-quality work under always-retrieve (rerankers, chunking, query rewriting, compression) with no decision about whether/when to retrieve
E2_tool_selection_no_none    tool selection/routing without a "no tool / answer directly" option
E3_overthinking_no_external  reasoning-length/overthinking efficiency with no external calls
E4_non_llm_qpp               query performance prediction / selective search without an LLM decision maker
E5_multimodal_only           multimodal-only retrieval decisions
E7_not_scholarly             not a research paper
E9_no_decision_treatment     mentions retrieval/tools but no necessity/cost/budget/stopping/abstention treatment
Surveys of the topic: label "maybe" with reason "survey".

TAXONOMY (multi-label; suggest codes even for "maybe"; use [] if not applicable):
axis_A decision granularity: A1 whether (query-level gate); A2 when (step-level trigger during generation/reasoning); A3 how much / when to stop (episode budget, termination); A4 which-or-none (tool-call necessity).
axis_B signal: B1 external query classifier; B2 internal uncertainty (logprob/entropy/consistency); B3 verbalized self-knowledge; B4 hidden-state probe; B5 evidence-sufficiency feedback; B6 learned RL policy.
axis_C learning: C1 training-free; C2 SFT on necessity labels / reflection tokens; C3 preference optimization; C4 RL (incl. efficiency-aware reward).
axis_D objective: D1 accuracy only; D2 accuracy + cost; D3 accuracy + abstention; D4 budget-conditioned.
failure_modes: over_search, under_search, harmful_search, search_loop, premature_stop, over_calling.

OUTPUT exactly this JSON schema:
{"label": "include" | "exclude" | "maybe", "exclusion_code": "<code or empty string>", "reason": "<one sentence citing the abstract>", "axis_A": [...], "axis_B": [...], "axis_C": [...], "axis_D": [...], "failure_modes": [...]}"""

USER_TEMPLATE = """{criteria}

PAPER
Title: {title}
Abstract: {abstract}

JSON:"""

VALID_LABELS = {"include", "exclude", "maybe"}
LIST_KEYS = ["axis_A", "axis_B", "axis_C", "axis_D", "failure_modes"]
OUT_COLS = ["id", "title", "llm_label", "llm_exclusion_code", "llm_reason"] + \
    [f"llm_{k}" for k in LIST_KEYS] + ["llm_model", "prompt_version", "llm_error"]


def prompt_hash() -> str:
    return hashlib.sha256((SYSTEM_PROMPT + CRITERIA + USER_TEMPLATE).encode()).hexdigest()[:12]


def parse_json_response(text: str) -> dict:
    """Extract and validate the JSON object from a model reply (tolerates code fences / prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    obj = json.loads(m.group(0))
    label = str(obj.get("label", "")).strip().lower()
    if label not in VALID_LABELS:
        raise ValueError(f"invalid label {label!r}")
    out = {"label": label,
           "exclusion_code": str(obj.get("exclusion_code") or "").strip(),
           "reason": " ".join(str(obj.get("reason", "")).split())}
    for k in LIST_KEYS:
        v = obj.get(k) or []
        if isinstance(v, str):
            v = [x for x in re.split(r"[;,\s]+", v) if x]
        out[k] = [str(x).strip() for x in v]
    return out


class OpenAICompatClient:
    def __init__(self, base_url: str, model: str, api_key: str, temperature: float,
                 max_tokens: int, json_mode: bool, timeout: int = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.temperature, self.max_tokens, self.json_mode, self.timeout = temperature, max_tokens, json_mode, timeout
        self.local = threading.local()

    def _session(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        return self.local.s

    def __call__(self, title: str, abstract: str, retries: int = 5) -> tuple[dict, str]:
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": USER_TEMPLATE.format(
                                 criteria=CRITERIA, title=title, abstract=abstract or "(no abstract available)")}]}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(retries):
            try:
                r = self._session().post(self.url, headers=self.headers, json=body, timeout=self.timeout)
                if r.status_code == 200:
                    raw = r.json()["choices"][0]["message"]["content"] or ""
                    return parse_json_response(raw), raw
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code == 400 and self.json_mode:  # server without json mode support
                    body.pop("response_format", None)
            except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(last)


def mock_screen(title: str, abstract: str) -> tuple[dict, str]:
    """Deterministic keyword heuristic for OFFLINE PIPELINE TESTS ONLY."""
    text = f"{title} {abstract}"
    hits = protocol_filter()(text)
    t = text.lower()
    a = []
    if "Q1_adaptive_retrieval" in hits or "whether" in t: a.append("A1")
    if any(w in t for w in ("dynamic", "active retrieval", "step", "interleav")): a.append("A2")
    if any(w in t for w in ("budget", "stop", "agent", "reinforcement")): a.append("A3")
    if "tool" in t: a.append("A4")
    c = ["C4"] if any(w in t for w in ("reinforcement", "grpo", "ppo", " rl")) else \
        (["C3"] if "preference" in t or "dpo" in t else (["C2"] if "fine-tun" in t or "sft" in t else ["C1"]))
    label = "include" if hits else ("maybe" if "retriev" in t or "search" in t or "tool" in t else "exclude")
    out = {"label": label, "exclusion_code": "" if label != "exclude" else "E9_no_decision_treatment",
           "reason": f"mock keyword match: {hits or 'none'}", "axis_A": a, "axis_B": [], "axis_C": c,
           "axis_D": ["D2"] if any(w in t for w in ("cost", "efficien", "calls")) else ["D1"],
           "failure_modes": [f for f, kws in {"over_search": ("over-search", "oversearch", "unnecessary"),
                                              "over_calling": ("overuse", "over-calling")}.items()
                             if any(k in t for k in kws)]}
    return out, json.dumps(out)


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    cache[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
    return cache


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="CSV with id,title,abstract columns (e.g. merge_dedupe.py output)")
    ap.add_argument("-o", "--output", help="output CSV of LLM screening decisions")
    ap.add_argument("--cache", default=None, help="JSONL cache (default: <output>.cache.jsonl)")
    ap.add_argument("--backend", choices=["openai", "mock"], default="openai")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
                    or "http://localhost:8000/v1")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL"))
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--json-mode", action="store_true", help="send response_format=json_object")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (vLLM: 16-64)")
    ap.add_argument("--limit", type=int, default=None, help="only screen the first N records")
    ap.add_argument("--print-prompt", action="store_true", help="print the prompt for a dummy paper and exit")
    args = ap.parse_args(argv)

    if args.print_prompt:
        print("SYSTEM:\n" + SYSTEM_PROMPT + "\n\nUSER:\n" +
              USER_TEMPLATE.format(criteria=CRITERIA, title="<title>", abstract="<abstract>"))
        print(f"\nprompt_version={PROMPT_VERSION} prompt_hash={prompt_hash()}")
        return 0

    if not args.input or not args.output:
        ap.error("input and -o/--output are required (unless --print-prompt)")
    if args.backend == "openai":
        if not args.model:
            ap.error("set LLM_MODEL (or --model) for the openai backend")
        client = OpenAICompatClient(args.base_url, args.model, args.api_key, args.temperature,
                                    args.max_tokens, args.json_mode)
        model_name = args.model
    else:
        eprint("WARNING: mock backend = keyword heuristic, for pipeline tests only")
        client, model_name = mock_screen, "mock-keyword"

    df = pd.read_csv(args.input, dtype=str).fillna("")
    if args.limit:
        df = df.head(args.limit)
    cache_path = Path(args.cache or f"{args.output}.cache.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_path)
    ph = prompt_hash()

    def key_of(rid):
        return f"{rid}|{ph}|{model_name}"

    todo = [r for _, r in df.iterrows() if key_of(r["id"]) not in cache or cache[key_of(r["id"])].get("error")]
    eprint(f"{len(df)} records, {len(df) - len(todo)} cached, {len(todo)} to screen with {model_name}")
    lock = threading.Lock()

    def work(row):
        try:
            parsed, raw = client(row["title"], row.get("abstract", ""))
            rec = {"key": key_of(row["id"]), "id": row["id"], "result": parsed, "raw": raw, "error": ""}
        except Exception as exc:  # noqa: BLE001 - keep going, record the error
            rec = {"key": key_of(row["id"]), "id": row["id"], "result": None, "raw": "", "error": str(exc)}
        with lock, open(cache_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = [ex.submit(work, r) for r in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            cache[rec["key"]] = rec
            done += 1
            if done % 25 == 0 or done == len(todo):
                eprint(f"  {done}/{len(todo)}")

    rows = []
    for _, r in df.iterrows():
        rec = cache.get(key_of(r["id"]), {})
        res = rec.get("result") or {}
        rows.append({"id": r["id"], "title": r["title"], "llm_label": res.get("label", ""),
                     "llm_exclusion_code": res.get("exclusion_code", ""), "llm_reason": res.get("reason", ""),
                     **{f"llm_{k}": ";".join(res.get(k, [])) for k in LIST_KEYS},
                     "llm_model": model_name, "prompt_version": f"{PROMPT_VERSION}/{ph}",
                     "llm_error": rec.get("error", "missing")})
    out = pd.DataFrame(rows, columns=OUT_COLS)
    out.to_csv(args.output, index=False)
    eprint(f"wrote {args.output}: " + json.dumps(out["llm_label"].value_counts().to_dict()))
    n_err = int((out["llm_error"] != "").sum())
    if n_err:
        eprint(f"{n_err} records failed; re-run the same command to retry them")
    return 0


if __name__ == "__main__":
    sys.exit(main())
