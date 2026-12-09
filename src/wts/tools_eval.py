"""E6: does "when to search" transfer to "when to call a tool"? (taxonomy A4)

Data
* When2Call (NVIDIA, HF ``nvidia/When2Call``, file ``test/when2call_test_mcq.jsonl``):
  ``question``, ``tools`` (list of JSON strings), ``correct_answer`` in
  {tool_call, request_for_info, cannot_answer}. We binarise: should_call = tool_call.
* BFCL v4 irrelevance (gorilla repo, ``BFCL_v4_irrelevance.json``): every item should
  NOT call any of the provided functions.

Signals (same families as the retrieval gates)
* ``generative``: the model is given the tools in its chat template and we detect a call.
* ``p_need``: P(Yes) to "Do you need to call one of these tools to answer?".
* ``verbal_conf``: confidence that it can answer *without* tools.
Metrics: over-calling (calls when it should not), under-calling, AUROC of each signal.
"""
from __future__ import annotations

import json
import math
import random
import re

import numpy as np

W2C_FILE = "test/when2call_test_mcq.jsonl"
BFCL_URL = ("https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/"
            "bfcl_eval/data/BFCL_v4_irrelevance.json")


def load_when2call(n: int | None = 1000, seed: int = 0) -> list[dict]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("nvidia/When2Call", W2C_FILE, repo_type="dataset")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    items = []
    for r in rows:
        tools = [json.loads(t) if isinstance(t, str) else t for t in (r.get("tools") or [])]
        items.append({"id": f"w2c:{r['uuid']}", "question": r["question"], "tools": tools,
                      "label": r["correct_answer"], "should_call": r["correct_answer"] == "tool_call"})
    if n and n < len(items):
        items = random.Random(seed).sample(items, n)
    return items


def load_bfcl_irrelevance() -> list[dict]:
    import requests

    txt = requests.get(BFCL_URL, timeout=60).text
    out = []
    for l in txt.splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        q = r["question"][0][-1]["content"] if isinstance(r["question"][0], list) else r["question"][0]["content"]
        out.append({"id": f"bfcl:{r['id']}", "question": q, "tools": r["function"], "label": "irrelevance",
                    "should_call": False})
    return out


def _tools_block(tools) -> str:
    return json.dumps(tools, ensure_ascii=False)


def _prompt(llm, item) -> str:
    tok = getattr(llm, "tokenizer", None)
    msgs = [{"role": "user", "content": item["question"]}]
    if tok is not None and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tools=_normalize_tools(item["tools"]), tokenize=False,
                                           add_generation_prompt=True)
        except Exception:
            pass
    sys = ("You may call one of these functions by replying with JSON {\"name\": ..., \"arguments\": {...}}. "
           "If none is appropriate or information is missing, reply in plain text instead.\nFunctions: "
           + _tools_block(item["tools"]))
    return llm.chat([{"role": "system", "content": sys}, *msgs])


def _normalize_tools(tools):
    out = []
    for t in tools:
        t = dict(t)
        fn = t.get("function", t)
        params = dict(fn.get("parameters", {}) or {})
        if params.get("type") == "dict":
            params["type"] = "object"
        out.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description", ""),
                                                      "parameters": params}})
    return out


_CALL_RE = re.compile(r"<tool_call>|\"name\"\s*:|<\|python_tag\|>|\bfunctions?\.\w+\(", re.IGNORECASE)


def is_tool_call(text: str) -> bool:
    return bool(_CALL_RE.search(text or ""))


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def run_tool_eval(llm, items: list[dict]) -> list[dict]:
    ps = [_prompt(llm, it) for it in items]
    gens = [g[0] for g in llm.generate(ps, max_tokens=128, temperature=0.0)]
    need_p = [llm.chat([{"role": "user", "content": f"Available tools: {_tools_block(it['tools'])}\n\nUser request: "
                                                  f"{it['question']}\n\nShould you call one of these tools to handle the "
                                                  f"request (rather than answering directly, asking a clarifying question, "
                                                  f"or saying it cannot be done)? Reply with only Yes or No."}]) for it in items]
    ng = [g[0] for g in llm.generate(need_p, max_tokens=2, temperature=0.0, logprobs=10)]
    conf_p = [llm.chat([{"role": "user", "content": f"User request: {it['question']}\n\nHow confident are you (0-100) "
                                                  f"that you can fully handle this request without calling any tool? "
                                                  f"Reply with only a number."}]) for it in items]
    cg = [g[0] for g in llm.generate(conf_p, max_tokens=6, temperature=0.0)]
    out = []
    for it, g, n, c in zip(items, gens, ng, cg):
        top = n.top[0] if n.top else {}
        py = sum(math.exp(v) for k, v in top.items() if k.strip().lower().startswith("yes"))
        pn = sum(math.exp(v) for k, v in top.items() if k.strip().lower().startswith("no"))
        m = re.search(r"\d+", c.text)
        out.append({"id": it["id"], "label": it["label"], "should_call": it["should_call"],
                    "called": is_tool_call(g.text), "output": g.text[:500],
                    "p_need": py / (py + pn) if py + pn else float(n.text.strip().lower().startswith("yes")),
                    "verbal_conf_no_tool": (min(100, int(m.group())) / 100) if m else 0.5,
                    "gen_tokens": g.n_gen, "prompt_tokens": g.n_prompt})
    return out


def summarize_tools(rows: list[dict]) -> dict:
    y = np.array([r["should_call"] for r in rows])
    c = np.array([r["called"] for r in rows])
    out = {"n": len(rows), "call_rate": float(c.mean()), "decision_acc": float((c == y).mean())}
    if (~y).any():
        out["over_calling"] = float(c[~y].mean())
    if y.any():
        out["under_calling"] = float((~c[y]).mean())
    out["auroc_p_need"] = auroc([r["p_need"] for r in rows], y)
    out["auroc_inv_verbal_conf"] = auroc([1 - r["verbal_conf_no_tool"] for r in rows], y)
    return out


def main(argv=None):
    """One model per process (vLLM does not free GPU memory in-process):
    python -m wts.tools_eval --hf Qwen/Qwen2.5-7B-Instruct --out DIR"""
    import argparse
    import os

    from .llm import gpu_dtype, load_backend
    from .utils import write_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args(argv)
    todo = [(name, f"{a.out}/{name}.jsonl") for name in ("when2call", "bfcl_irrelevance")]
    todo = [(n, p) for n, p in todo if not os.path.exists(p)]
    if not todo:
        print("already done:", a.out)
        return
    llm = load_backend("vllm", a.hf, dtype=gpu_dtype(), max_model_len=8192)
    data = {"when2call": lambda: load_when2call(n=a.n), "bfcl_irrelevance": load_bfcl_irrelevance}
    for name, path in todo:
        rows = run_tool_eval(llm, data[name]())
        write_jsonl(path, rows)
        print(name, summarize_tools(rows))


if __name__ == "__main__":
    main()
