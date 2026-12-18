"""G2 - like-for-like native-retriever check (NOT RUN in v4; no GPU available).

SEARCHCAL's matched retriever is Search-R1's own released e5-base-v2 vectors over Wikipedia-2018
(IVF-PQ + exact re-ranking), so Search-R1 already runs on its native retriever/corpus; the
remaining differences are top-k (each agent keeps its trained top-k) and IVF-PQ vs flat search.
R1-Searcher was trained with BGE + KILT Wikipedia and ReSearch with its own Wikipedia dump
(src/wts/methods/agents.py header). This script runs those agents (and Search-R1 with a flat
index as a sanity check) under their native retrieval stacks on NQ and HotpotQA (500 each),
so that "matched E5" minus "native" isolates retriever mismatch from policy behaviour.

The native indexes are not part of SEARCHCAL; build them first following each release README
(R1-Searcher: BGE-large-en-v1.5 over KILT-2019 Wikipedia; ReSearch: its released Wikipedia index).
Pass them with --native-index/--native-corpus. The repository's retriever kinds are e5, bm25,
hybrid and bm25s; a BGE index is loaded through kind "e5" with --encoder BAAI/bge-large-en-v1.5,
BUT wts.retrieval.E5Encoder adds the e5 "query: " prefix: patch it to BGE's query instruction
before running R1-Searcher (marked TODO below; not tested without a GPU).

Estimated cost: building a BGE/KILT index ~2-4 h on one A100 (~US$4-8); each agent x 1,000 questions
~0.5-1 h (README timing for notebook 04). Estimates only.
"""
import argparse

from wts.runner import run_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["searchr1", "r1searcher", "research"], required=True)
    ap.add_argument("--native-index", required=True)
    ap.add_argument("--native-corpus", required=True)
    ap.add_argument("--encoder", default="intfloat/e5-base-v2")  # TODO for BGE: fix query prefix in E5Encoder
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hf = {"searchr1": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo",
          "r1searcher": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL", "research": "agentrl/ReSearch-Qwen-7B-Instruct"}[a.agent]
    cfg = {"exp": "g2_native", "out_dir": a.out, "batch": 256, "seed": 0,
           "data": {"datasets": ["nq", "hotpotqa"], "n": 500, "seed": 0},
           "retriever": {"kind": "e5", "encoder": a.encoder, "name": "native", "index": a.native_index, "corpus": a.native_corpus},
           "models": [{"tag": f"{a.agent}-7b", "hf": hf, "methods": [a.agent]},
                      {"tag": "qwen2.5-7b-it", "hf": "Qwen/Qwen2.5-7B-Instruct", "methods": ["single_rag"]}]}
    run_config(cfg)
