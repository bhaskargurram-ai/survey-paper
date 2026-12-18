"""G3 - label stability (not run yet; needs a GPU).

Re-labels Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct with m=16 closed-book samples at
T=0.7 and T=1.0 on the same 6 x 500 questions (and optionally n=1,000 per dataset), so that the
K/F/H partition, OSR/USR and HR(theta) can be recomputed with less sampling noise.
Each label run stores per-question n_correct and the full sample list is NOT stored by
wts.labels; this script stores every sample so later threshold studies need no re-run.

Estimated cost: closed-book sampling is short (32 tokens); 16 samples x 3,000 questions x 2 readers
x 2 temperatures ~ 0.5-1 h on one L4/A100 (~US$1-2). Estimate.
"""
import argparse
import json
import os

from wts import prompts as P
from wts.runner import build_llm, load_data
from wts.methods.baselines import clean_short
from wts.utils import cover_match

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-dataset", type=int, default=500)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--only-model", default=None)
    a = ap.parse_args()
    READERS = [("qwen2.5-7b-it", "Qwen/Qwen2.5-7B-Instruct"), ("llama3.1-8b-it", "meta-llama/Llama-3.1-8B-Instruct")]
    if a.only_model is None:   # one process per model: vLLM does not free GPU memory reliably in-process
        import subprocess, sys
        for tag, _ in READERS:
            subprocess.run([sys.executable, *sys.argv, "--only-model", tag])
        raise SystemExit(0)
    data = load_data({"datasets": ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"], "n": a.n_per_dataset, "seed": 0})
    for tag, hf in [r for r in READERS if r[0] == a.only_model]:
        llm = build_llm({"tag": tag, "hf": hf})
        for T in (0.7, 1.0):
            for ds, exs in data.items():
                p = os.path.join(a.out, "labels_m%d_T%.1f" % (a.m, T), tag, ds + ".jsonl")
                if os.path.exists(p):
                    continue
                os.makedirs(os.path.dirname(p), exist_ok=True)
                ps = [llm.chat([{"role": "system", "content": P.SYSTEM}, {"role": "user", "content": P.closed_book(e.question)}]) for e in exs]
                outs = llm.generate(ps, max_tokens=32, temperature=T, top_p=1.0, n=a.m, stop=["\n"], seed=0)
                with open(p, "w") as f:
                    for e, gs in zip(exs, outs):
                        ans = [clean_short(g.text) for g in gs]
                        f.write(json.dumps({"id": e.id, "samples": ans, "correct": [bool(cover_match(x, e.answers)) for x in ans]}) + "\n")
