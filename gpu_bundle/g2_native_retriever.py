"""G2 - native-retriever check for the agents other than Search-R1.

The matched retriever is Search-R1's released e5-base-v2 index over Wikipedia-2018, so Search-R1 already
runs natively. This script runs R1-Searcher and ReSearch (and Search-R1 as a control) on NQ and HotpotQA
(500 each, the E1 subsets) with a retrieval stack you build from each release, plus the Qwen reader's
single-call baseline on the same stack, so matched-minus-native isolates retriever mismatch.

Build the native index first from the agent's release README (for example a BGE-large-en-v1.5 index over
its Wikipedia dump) as a faiss index plus a jsonl corpus in the repository's DocStore format.
For a BGE encoder pass --encoder BAAI/bge-large-en-v1.5: queries then get BGE's retrieval instruction
instead of the e5 "query: " prefix (patched below).

Usage: python g2_native_retriever.py --agent r1searcher --native-index IDX --native-corpus CORPUS \
           --encoder BAAI/bge-large-en-v1.5 --out RUNS
Outputs: RUNS/g2_native/<model>/native/<dataset>/<method>.jsonl
Cost: estimate only; building a large Wikipedia index takes hours on one GPU; each agent x 1,000 questions
is comparable to the E1 agent runs (0.5-1.5 GPU-hours by the repository timing table).
"""
import argparse
import sys

import numpy as np

from wts import retrieval as R
from _common import run_models

BGE_QUERY = "Represent this sentence for searching relevant passages: "

HF = {"searchr1": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo",
      "r1searcher": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL", "research": "agentrl/ReSearch-Qwen-7B-Instruct"}


def patch_bge():
    def queries(self, qs, bs=256):
        return self.model.encode([BGE_QUERY + q for q in qs], batch_size=bs, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    R.E5Encoder.queries = queries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=list(HF), required=True)
    ap.add_argument("--native-index", required=True)
    ap.add_argument("--native-corpus", required=True)
    ap.add_argument("--encoder", default="intfloat/e5-base-v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-model", default=None)
    a = ap.parse_args()
    if "bge" in a.encoder.lower():
        patch_bge()
    cfg = {"exp": "g2_native", "out_dir": a.out, "batch": 256, "seed": 0,
           "data": {"datasets": ["nq", "hotpotqa"], "n": 500, "seed": 0},
           "retriever": {"kind": "e5", "encoder": a.encoder, "name": "native", "index": a.native_index, "corpus": a.native_corpus},
           "models": [{"tag": f"{a.agent}-7b", "hf": HF[a.agent], "methods": [a.agent]},
                      {"tag": "qwen2.5-7b-it", "hf": "Qwen/Qwen2.5-7B-Instruct", "methods": ["single_rag"]}]}
    run_models(cfg, a.only_model, sys.argv)
