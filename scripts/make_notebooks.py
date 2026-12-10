"""Generate the Colab notebooks in notebooks/ (run: python scripts/make_notebooks.py).

Keeping notebooks as generated artifacts keeps them consistent with the package API.
"""
import json
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "notebooks")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def nb(cells, gpu="A100"):
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": gpu},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}


SETUP = code(r'''
# @title Setup: GPU check, Drive, repo, packages  (run every session)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
import os, sys
from google.colab import drive, userdata
drive.mount("/content/drive")
DRIVE = "/content/drive/MyDrive/wts"; os.makedirs(DRIVE, exist_ok=True)
REPO = "bhaskargurram-ai/survey-paper"
def _secret(k):
    try: return userdata.get(k)
    except Exception: return None
if not os.path.exists("/content/survey-paper"):
    tok = _secret("GH_TOKEN")   # private repo: add a read-only GitHub token as Colab secret GH_TOKEN
    url = f"https://{tok}@github.com/{REPO}.git" if tok else f"https://github.com/{REPO}.git"
    !git clone -q {url} /content/survey-paper
else:
    !git -C /content/survey-paper pull -q
%cd /content/survey-paper
!pip install -q -e ".[gpu]"
!pip install -q -U "protobuf>=7.36.1"   # transformers' sentencepiece conversion (Llama-2 / Self-RAG tokenizer) needs it
# make packages that register themselves through .pth files (e.g. nvidia-cutlass-dsl, needed by
# vLLM 0.34) importable without restarting the runtime
import site; [site.addsitedir(d) for d in site.getsitepackages()]
try:
    import cutlass  # noqa: F401
except ImportError:
    !pip install -q "nvidia-cutlass-dsl==4.8.0"
    [site.addsitedir(d) for d in site.getsitepackages()]
import time
for _try in range(3):   # the secret fetch sometimes times out; Llama-3.1 is gated and needs it
    _hf = _secret("HF_TOKEN")
    if _hf: os.environ["HF_TOKEN"] = _hf; break
    time.sleep(5)
else:
    print("!! HF_TOKEN could not be read: Llama-3.1 will be skipped. Re-run this cell, and allow the secret if asked.")
sys.path.insert(0, "/content/survey-paper/src")
# run vLLM's engine in this process (Colab's spawned engine process tends to die silently)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
# save everything this notebook prints (cell output, shell commands, vLLM logs) to Drive
import datetime
LOG_DIR = f"{DRIVE}/logs"; os.makedirs(LOG_DIR, exist_ok=True)
class _Tee:
    def __init__(self, s, f): self._s, self._f = s, f
    def write(self, x):
        try: self._f.write(x)
        except Exception: pass
        return self._s.write(x)
    def flush(self):
        try: self._f.flush()
        except Exception: pass
        return self._s.flush()
    def __getattr__(self, a): return getattr(self._s, a)
def _install_tee(*_):
    if not isinstance(sys.stdout, _Tee): sys.stdout = _Tee(sys.stdout, _LOGF)
    if not isinstance(sys.stderr, _Tee): sys.stderr = _Tee(sys.stderr, _LOGF)
if "_LOGF" not in globals():
    # write locally (fast); every 5 min and after each cell, copy to Drive as a fresh file and rename it
    # into place. (Drive defers uploading a file that keeps being rewritten in place.)
    import shutil, threading, time
    LOG = f"{LOG_DIR}/__NB___{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
    _LOCAL_LOG = "/content/" + os.path.basename(LOG)
    _LOGF = open(_LOCAL_LOG, "a", buffering=1)
    def _sync_log(*_):
        try: _LOGF.flush(); shutil.copyfile(_LOCAL_LOG, LOG + ".tmp"); os.replace(LOG + ".tmp", LOG)
        except Exception as e: sys.__stderr__.write(f"log sync to Drive failed: {e}\n")
    def _sync_loop():
        while True: time.sleep(300); _sync_log()
    threading.Thread(target=_sync_loop, daemon=True).start()
    get_ipython().events.register("pre_run_cell", _install_tee)
    get_ipython().events.register("post_run_cell", _sync_log)
_install_tee()
print("this session's full log is saved to", LOG, "| results go to", f"{DRIVE}/runs")
''')

CORPUS = code(r'''
# @title Retrieval files on local disk: wiki-18 corpus + (optional) exact e5 vectors
# Same corpus and e5 embeddings that Search-R1 / StepSearch / HiPRAG were trained with
# (HF: PeterJinGo/wiki-18-corpus, PeterJinGo/wiki-18-e5-index). Row i of the index = line i.
import gzip, shutil, subprocess
from huggingface_hub import hf_hub_download
CORPUS = "/content/wiki18/wiki-18.jsonl"
FLAT = "/content/e5flat/e5_Flat.index"
EXACT = True        # also fetch the exact 65 GB float32 vectors (re-ranks PQ candidates exactly)
os.makedirs("/content/wiki18", exist_ok=True); os.makedirs("/content/e5flat", exist_ok=True)
if not os.path.exists(CORPUS):
    gz = hf_hub_download("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", repo_type="dataset", local_dir="/content/wiki18")
    !gzip -dc {gz} > {CORPUS} && rm -f {gz}
# The ".jsonl.gz" is really a gzipped *tar* archive: if what we unpacked starts with a tar
# header ("ustar" at byte 257), extract the real JSONL from it and drop offsets built on it.
with open(CORPUS, "rb") as f:
    head = f.read(512)
if head[257:262] == b"ustar":
    print("corpus is a tar stream: extracting the JSONL inside it (~3 min)")
    !mkdir -p /content/wiki18/_x && tar -xf {CORPUS} -C /content/wiki18/_x
    inner = max((os.path.join(r, f) for r, _, fs in os.walk("/content/wiki18/_x") for f in fs), key=os.path.getsize)
    os.replace(inner, CORPUS)
    !rm -rf /content/wiki18/_x
    for stale in (CORPUS + ".offsets.npy", f"{DRIVE}/index_sr1/wiki-18.jsonl.offsets.npy"):
        if os.path.exists(stale): os.remove(stale)
free_gb = shutil.disk_usage("/content").free / 1e9
if EXACT and not os.path.exists(FLAT):
    if free_gb < 105:
        print(f"only {free_gb:.0f} GB free disk: skipping exact vectors (needs ~100 GB). Results use PQ only.")
        EXACT = False
    else:
        for part in ["part_aa", "part_ab"]:
            hf_hub_download("PeterJinGo/wiki-18-e5-index", part, repo_type="dataset", local_dir="/content/e5flat")
        # concatenate without needing 2x disk: append ab to aa, then rename
        !cat /content/e5flat/part_ab >> /content/e5flat/part_aa && rm -f /content/e5flat/part_ab && mv /content/e5flat/part_aa {FLAT}
FLAT = FLAT if (EXACT and os.path.exists(FLAT)) else None
# hf_hub_download can leave a second full copy of these datasets in the HF cache (~80 GB): drop it,
# unless our files are links into it
import glob
for d in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--PeterJinGo--*")):
    if not any(os.path.realpath(p).startswith(os.path.realpath(d)) for p in [CORPUS] + ([FLAT] if FLAT else [])):
        shutil.rmtree(d, ignore_errors=True)
# byte offsets for random access into the corpus: build once (~5 min), keep a copy on Drive
OFF_DRIVE = f"{DRIVE}/index_sr1/wiki-18.jsonl.offsets.npy"
os.makedirs(f"{DRIVE}/index_sr1", exist_ok=True)
if os.path.exists(OFF_DRIVE) and not os.path.exists(CORPUS + ".offsets.npy"):
    shutil.copy(OFF_DRIVE, CORPUS + ".offsets.npy")
import json, numpy as np
def _offsets_ok(path, off_path):
    """Offsets must match *this* file: every sampled line starts with a JSON object."""
    if not os.path.exists(off_path): return False
    off = np.load(off_path, mmap_mode="r"); size = os.path.getsize(path)
    if len(off) == 0 or off[0] != 0 or off[-1] >= size: return False
    with open(path, "rb") as f:
        for i in [0, 1, len(off) // 2, len(off) - 1]:
            f.seek(int(off[i])); line = f.readline()
            try: json.loads(line)
            except Exception: return False
    return True
if not _offsets_ok(CORPUS, CORPUS + ".offsets.npy"):
    print("offsets missing or stale for this corpus file: rebuilding (~5 min)")
    for stale in (CORPUS + ".offsets.npy", OFF_DRIVE):
        if os.path.exists(stale): os.remove(stale)
from wts.retrieval import DocStore
store = DocStore(CORPUS)
assert _offsets_ok(CORPUS, CORPUS + ".offsets.npy"), "corpus file itself is not clean JSONL: check its first bytes"
if not os.path.exists(OFF_DRIVE): shutil.copy(CORPUS + ".offsets.npy", OFF_DRIVE)
INDEX = f"{DRIVE}/index_sr1/e5_ivfpq.index"
print(f"{len(store):,} passages | exact vectors: {FLAT} | disk free {shutil.disk_usage('/content').free/1e9:.0f} GB")
print(store.get(0))
''')

RUN = lambda cfg, extra="": code(f'''
from wts.runner import load_config, run_config
cfg = load_config("configs/{cfg}"{extra})
run_config(cfg)          # resumable: re-run this cell after a disconnect
''')

nbs = {}

nbs["00_setup_and_smoke_test.ipynb"] = nb([
    md("""
# 00 · Setup and smoke test
*To Search or Not to Search* benchmark. Run this first on any GPU (T4 is fine).

1. Add Colab secrets (key icon on the left): `GH_TOKEN` (read-only GitHub token, because the repo is private) and `HF_TOKEN` (Hugging Face, needed only for Llama-3.1).
2. Run all cells. The first test uses a scripted mock model (no GPU); the second runs a real 0.5B model through vLLM on a 6-passage toy corpus.
"""),
    SETUP,
    code("!python -m pytest -q -p no:logging tests"),
    md("""
## Check that vLLM starts on this GPU
If this cell fails, the error printed here is the real cause. The runner will still work: it falls back to
the (slower) transformers backend automatically, which is fine for the smoke test but too slow for full runs.
"""),
    code(r'''
import importlib.metadata as md_
for p in ("vllm", "torch", "transformers"):
    try: print(p, md_.version(p))
    except Exception: print(p, "not installed")
from wts.llm import VLLMBackend, gpu_dtype, compute_capability
print("compute capability:", compute_capability(), "| dtype:", gpu_dtype())
llm = VLLMBackend("Qwen/Qwen2.5-0.5B-Instruct", dtype=gpu_dtype(), max_model_len=2048, gpu_memory_utilization=0.4)
g = llm.generate([llm.chat([{"role": "user", "content": "What is the capital of France? One word."}])],
                 max_tokens=8, logprobs=5)[0][0]
print(repr(g.text), g.logprobs[:3]); llm.close(); del llm
'''),
    md("## Real model, toy corpus (checks vLLM, logprobs, stop strings, the agent loop)"),
    code(r'''
from wts.runner import load_config, run_config
cfg = load_config("configs/smoke.yaml")
run_config(cfg, labels=True); run_config(cfg)
from wts.analysis import analyze
df, cv = analyze(cfg["out_dir"], "smoke", "/content/wts_smoke/results")
df[["model","method","acc","calls_per_q","tokens_per_correct"]]
'''),
    code(r'''
# inspect one agent transcript
from wts.utils import read_jsonl
import glob
p = glob.glob("/content/wts_smoke/smoke/*/toy/toy/prompted_searchr1.jsonl")[0]
for r in list(read_jsonl(p))[:2]:
    print(r["id"], "| answer:", r["answer"], "| calls:", r["n_calls"]); print(r["transcript"][:1500]); print("-"*80)
'''),
], gpu="T4")

nbs["01_build_retrieval_index.ipynb"] = nb([
    md("""
# 01 · Retrieval index (run once; the index lives on Drive)

**Fast path (default, ~1 h, mostly downloads and CPU):** Search-R1 released the exact e5-base-v2
embeddings of all 21M Wikipedia-2018 passages (`PeterJinGo/wiki-18-e5-index`, ~65 GB). We download
them, then build a compressed **IVF16384,PQ64** index (~1.5 GB) from those vectors, with no GPU encoding.
At query time the top PQ candidates are re-scored with the exact vectors, so retrieval matches the
exact flat index the RL agents were trained with.

Needs ~100 GB of free local disk (A100 and L4 runtimes have it). Re-running is safe: every step
skips what is already done, and the index build resumes from `progress.json`.

The old path (encoding the corpus ourselves, 3-4 h) is still available as `wts.retrieval.build_e5_ivfpq`.
"""),
    SETUP,
    CORPUS,
    code(r'''
# @title Build IVF-PQ from the precomputed e5 vectors (CPU; ~30-60 min; resumable)
!pip install -q faiss-cpu
assert FLAT, "exact vectors were not downloaded (not enough disk?)"
from wts.retrieval import build_ivfpq_from_flat
build_ivfpq_from_flat(FLAT, f"{DRIVE}/index_sr1", factory="IVF16384,PQ64x8", train_size=500_000, chunk=500_000)
'''),
    md("## Check: PQ+refine vs exact flat search, and answer recall@k on NQ"),
    code(r'''
import numpy as np, faiss
from wts.data import load_qa
from wts.retrieval import E5FaissRetriever, E5Encoder
from wts.utils import normalize_answer
enc = E5Encoder()
e5 = E5FaissRetriever(INDEX, store, enc, flat_index=FLAT)   # defaults: nprobe=256, refine=50
qs = load_qa("nq", n=200, seed=1)
# agreement of top-3 with exact brute force on 50 queries (exact search over 21M rows takes a few minutes)
qv = enc.queries([q.question for q in qs[:50]])
best_s, best_i = np.full((50, 3), -np.inf), np.zeros((50, 3), dtype=np.int64)
for lo in range(0, len(e5.xb), 1_000_000):          # one sequential pass over the 65 GB file
    sc = np.asarray(e5.xb[lo:lo + 1_000_000]) @ qv.T   # (chunk, 50)
    top = np.argpartition(-sc, 3, axis=0)[:3].T        # (50, 3) local ids
    cand_s = np.concatenate([best_s, np.take_along_axis(sc.T, top, 1)], 1)
    cand_i = np.concatenate([best_i, top + lo], 1)
    o = np.argsort(-cand_s, 1)[:, :3]
    best_s, best_i = np.take_along_axis(cand_s, o, 1), np.take_along_axis(cand_i, o, 1)
exact = best_i
ivf = faiss.extract_index_ivf(e5.index)
for nprobe, refine in [(64, 10), (256, 50), (1024, 100)]:     # target: >= 0.95 at the default (256, 50)
    ivf.nprobe, e5.refine = nprobe, refine
    approx = e5.search_ids([q.question for q in qs[:50]], 3)
    print(f"nprobe {nprobe:5d} refine {refine:3d}: top-3 overlap with exact search",
          round(float(np.mean([len(set(a) & set(b)) / 3 for a, b in zip(exact, approx)])), 3))
ivf.nprobe, e5.refine = 256, 50
def recall(ret, k):
    res = ret.search([q.question for q in qs], k)
    hit = [any(normalize_answer(a) in normalize_answer(d["title"] + " " + d["text"]) for d in docs for a in q.answers)
           for q, docs in zip(qs, res)]
    return sum(hit) / len(hit)
for k in (1, 3, 5, 20):
    print(f"answer recall@{k}: {recall(e5, k):.3f}")
'''),
    md("## BM25 (Pyserini) for E3 (optional now; needed by notebook 06)"),
    code(r'''
!apt-get -qq install -y openjdk-21-jdk-headless > /dev/null
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"
!pip install -q pyserini
!pip install -q -U "huggingface_hub>=2.0"   # pyserini downgrades it to 1.x, which breaks vLLM
from wts.retrieval import PyseriniBM25
bm25 = PyseriniBM25("wikipedia-dpr-100w")
print(bm25.search(["who wrote the declaration of independence"], 3)[0][:1])
'''),
])

nbs["02_necessity_labels_and_probe.ipynb"] = nb([
    md("""
# 02 · Necessity labels and probe scores (per reader model)

For every reader (including each RL checkpoint) we sample 8 closed-book answers per question at T=1.0:
**known** if >= 6 correct, **unknown** if <= 2, else **uncertain**. These labels define over-search and under-search.

The probe gate is a logistic regression on hidden states of the closed-book prompt, **cross-fitted** (5 folds) so no question is scored by a probe trained on it.

Cost: ~6 x 500 questions x 9 samples per model; about 5-10 min per 7B model on an A100.
"""),
    SETUP,
    code(r'''
from wts.runner import load_config, run_config
cfg = load_config("configs/e1_main.yaml")
cfg.pop("retriever", None)       # labels are closed-book only: no retrieval index needed here
run_config(cfg, labels=True)     # all models in the config; use only_model="..." to do one
'''),
    code(r'''
# label distribution per model / dataset
import pandas as pd, glob
from wts.utils import read_jsonl
rows = []
for p in glob.glob(f"{cfg['out_dir']}/labels/*/*.jsonl"):
    m, ds = p.split("/")[-2], p.split("/")[-1][:-6]
    for r in read_jsonl(p): rows.append({"model": m, "dataset": ds, "label": r["label"]})
pd.crosstab([pd.DataFrame(rows).model, pd.DataFrame(rows).dataset], pd.DataFrame(rows).label, normalize="index").round(2)
'''),
    md("## Probe scores (HF forward pass, one model at a time)"),
    code(r'''
import numpy as np, os
from wts.llm import HFBackend
from wts.runner import load_data
from wts import prompts as P
from wts.routers import train_probe
from wts.analysis import folds, load_labels
from wts.utils import write_jsonl
PROBE_MODELS = ["qwen2.5-7b-it", "llama3.1-8b-it"]       # add RL checkpoints if you want their probes
data = load_data(cfg["data"])
for mc in cfg["models"]:
    if mc["tag"] not in PROBE_MODELS: continue
    if all(os.path.exists(f"{cfg['out_dir']}/probe/{mc['tag']}/{ds}.jsonl") for ds in data): continue
    if not all(os.path.exists(f"{cfg['out_dir']}/labels/{mc['tag']}/{ds}.jsonl") for ds in data):
        print("!! no labels yet for", mc["tag"], "- skipping its probe"); continue
    try:
        hf = HFBackend(mc["hf"], dtype="bfloat16")
    except Exception as e:
        print("!! could not load", mc["tag"], "-", type(e).__name__, str(e)[:200]); continue
    for ds, exs in data.items():
        out = f"{cfg['out_dir']}/probe/{mc['tag']}/{ds}.jsonl"
        if os.path.exists(out): continue
        lab = load_labels(cfg["out_dir"], mc["tag"], ds)
        prompts = [hf.chat([{"role":"system","content":P.SYSTEM},{"role":"user","content":P.closed_book(e.question)}]) for e in exs]
        X = hf.hidden_states(prompts, layers=(-8, -16), bs=16)
        y = np.array([bool(lab[e.id]["cb_greedy_correct"]) for e in exs])
        ids = [e.id for e in exs]; pos = {i: j for j, i in enumerate(ids)}; score = {}
        for test in folds(ids, 5):
            tr = [pos[i] for i in ids if i not in set(test)]; te = [pos[i] for i in test]
            clf = train_probe(X[tr], y[tr])
            score.update(dict(zip(test, clf.predict_proba(X[te])[:, 1].tolist())))
        write_jsonl(out, [{"id": i, "score": score[i]} for i in ids])
        print(mc["tag"], ds, "done")
    del hf; import gc, torch; gc.collect(); torch.cuda.empty_cache()
'''),
])

nbs["03_E1_prompted_and_training_free.ipynb"] = nb([
    md("""
# 03 · E1 part 1: prompted and training-free methods
Readers: Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (L4 or A100). Methods: closed-book (+ gate signals), single-shot RAG, IRCoT, FLARE (2 thresholds), DRAGIN-lite (2 thresholds), the Search-R1 prompt on the untrained model, and Self-RAG-7B.

Gates (confidence, entropy, verbalized, SKR-style, self-consistency, probe, popularity, oracle, random) and the Adaptive-RAG router need **no extra runs**: notebook 05 derives them from the cached closed-book and RAG runs.

Approximate cost on an A100: 1-2 h per reader for all six datasets.
"""),
    SETUP, CORPUS,
    code(r'''
from wts.runner import load_config, run_config
cfg = load_config("configs/e1_main.yaml")
for tag in ["qwen2.5-7b-it", "llama3.1-8b-it", "selfrag-7b"]:
    run_config(cfg, only_model=tag)
'''),
])

nbs["04_E1_rl_search_agents.ipynb"] = nb([
    md("""
# 04 · E1 part 2: released RL search agents
Search-R1, ZeroSearch, StepSearch, HiPRAG, R1-Searcher, ReSearch, ASearcher (7B checkpoints), each run with its **own** prompt, tags, stop strings and default top-k (see `src/wts/methods/agents.py` for sources), and all with the same e5/wiki-18 retriever and greedy decoding.

Before the full run, check the ZeroSearch prompt (cell 3): our spec assumes the Search-R1 prompt because the original lives in an HF dataset we could not read from the sandbox.

Approximate cost on an A100: 30-90 min per agent for six datasets x 500 questions.
"""),
    SETUP, CORPUS,
    code(r'''
# Verify the ZeroSearch prompt against its released test data (update agents.py if it differs)
import pandas as pd
from huggingface_hub import hf_hub_download
try:
    p = hf_hub_download("sunhaonlp/ZeroSearch_dataset", "test.parquet", repo_type="dataset")
    row = pd.read_parquet(p).iloc[0]
    print(row.get("prompt", row)) 
except Exception as e:
    print("could not fetch:", e)
'''),
    code(r'''
from wts.runner import load_config, run_config
cfg = load_config("configs/e1_main.yaml")
AGENTS = ["searchr1-7b", "zerosearch-7b", "stepsearch-7b", "hiprag-7b", "r1searcher-7b", "research-7b", "asearcher-7b"]
for tag in AGENTS:
    run_config(cfg, only_model=tag)
'''),
    code(r'''
# sanity check: does each agent reproduce roughly its published NQ/HotpotQA EM? (differences are expected
# from greedy decoding, the PQ index and shared top-k; large gaps mean a protocol bug)
from wts.analysis import load_runs
import pandas as pd, numpy as np
runs = load_runs(cfg["out_dir"], "e1")
pd.DataFrame([{"model": m, "dataset": d, "method": meth, "EM": np.mean([r["em"] for r in rows.values()]),
               "calls/q": np.mean([r["n_calls"] for r in rows.values()]),
               "unfinished": np.mean([not r["finished"] for r in rows.values()])}
              for (m, rt, d, meth), rows in runs.items() if d in ("nq", "hotpotqa") and meth != "closed_book"]).round(3)
'''),
], gpu="A100")

nbs["05_E1_E2_analysis.ipynb"] = nb([
    md("""
# 05 · E1 leaderboard, Pareto frontiers, and E2 over/under-search decomposition
CPU is enough. Produces `results/e1/summary.csv`, `curves.csv`, `frontier_auc.csv` and figures.
Gate thresholds and the Adaptive-RAG router are **cross-fitted** (5 folds) with utility U = acc - 0.1 x calls/q.
"""),
    SETUP,
    code(r'''
from wts.analysis import analyze, plot_pareto, plot_over_under
OUT = "/content/drive/MyDrive/wts/results/e1"
df, cv = analyze("/content/drive/MyDrive/wts/runs", "e1", OUT, lam=0.1)
cols = ["model","dataset","method","em","acc","calls_per_q","tokens_per_correct","over_search","under_search","harm_rate"]
df[df.dataset=="nq"][cols].sort_values("acc", ascending=False).round(3)
'''),
    code(r'''
# Macro-average leaderboard across datasets
lb = (df[df.retriever.isin(["e5","none"])].groupby(["model","method"])
        [["em","acc","calls_per_q","tokens_per_correct","over_search","under_search","harm_rate"]].mean())
lb.sort_values("acc", ascending=False).round(3)
'''),
    code(r'''
for ds in df.dataset.unique():
    plot_pareto(df, cv, ds, "e5", f"{OUT}/pareto_{ds}.pdf", models=["qwen2.5-7b-it"] + [m for m in df.model.unique() if "-7b" in m and "it" not in m])
plot_over_under(df, f"{OUT}/over_under.pdf", "e5")
from IPython.display import IFrame; IFrame(f"{OUT}/over_under.pdf", 700, 500)
'''),
    md("## E2: where do methods waste or miss searches? PopQA popularity buckets"),
    code(r'''
import numpy as np, pandas as pd
from wts.analysis import load_runs, load_labels
runs = load_runs("/content/drive/MyDrive/wts/runs", "e1")
rows = []
for (m, rt, ds, meth), rr in runs.items():
    if ds != "popqa": continue
    for r in rr.values():
        pop = r.get("_meta", {}).get("s_pop") or 0
        rows.append({"model": m, "method": meth, "bucket": pd.cut([np.log10(pop + 1)], [-1, 2, 3, 4, 9],
                     labels=["<100", "100-1k", "1k-10k", ">10k"])[0], "searched": r["n_calls"] > 0, "acc": r["acc"]})
pd.DataFrame(rows).pivot_table(index=["model","method"], columns="bucket", values=["searched","acc"]).round(2)
'''),
    md("## Significance: paired bootstrap vs. the best gate"),
    code(r'''
from wts.metrics import paired_bootstrap
def acc_vec(key): return np.array([runs[key][i]["acc"] for i in sorted(runs[key])])
# example: Search-R1 vs single-shot RAG on the Qwen reader (same questions, same order)
for ds in ["nq", "hotpotqa"]:
    a = acc_vec(("searchr1-7b", "e5", ds, "searchr1")); b = acc_vec(("qwen2.5-7b-it", "e5", ds, "single_rag"))
    print(ds, paired_bootstrap(a, b))
'''),
    md("## Validate cover-match with an LLM judge on 300 random outputs (appendix)"),
    code(r'''
import random
from wts.judge import judge_backend
from wts.llm import VLLMBackend
judge = VLLMBackend("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", max_model_len=4096)
pool = [r for rr in runs.values() for r in rr.values()]
sample = random.Random(0).sample(pool, 300)
items = [{"question": r["_question"], "answers": r["_answers"], "answer": r["answer"]} for r in sample]
j = judge_backend(judge, items)
print("agreement judge vs cover-match:", np.mean([bool(x) == bool(r["acc"]) for x, r in zip(j, sample)]),
      "| vs EM:", np.mean([bool(x) == bool(r["em"]) for x, r in zip(j, sample)]))
'''),
], gpu="T4")

nbs["06_E3_retriever_robustness.ipynb"] = nb([
    md("""
# 06 · E3: does search calibration survive a retriever change?
Same methods with BM25, BM25+e5 rerank, e5, and a noisy e5 (half the top-k replaced by rank 20-50 passages).
The question: do RL agents (trained with e5) keep their call patterns and accuracy, or are they over-fitted to their training retriever?
"""),
    SETUP, CORPUS,
    code(r'''
!apt-get -qq install -y openjdk-21-jdk-headless > /dev/null
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"
!pip install -q pyserini
!pip install -q -U "huggingface_hub>=2.0"   # pyserini downgrades it to 1.x, which breaks vLLM
from wts.runner import load_config, run_config
for variant in ["e5", "e5_noisy", "bm25", "hybrid"]:
    cfg = load_config("configs/e3_retrievers.yaml", retriever_variant=variant)
    run_config(cfg)
'''),
    code(r'''
from wts.analysis import analyze
df, cv = analyze("/content/drive/MyDrive/wts/runs", "e3", "/content/drive/MyDrive/wts/results/e3")
df.pivot_table(index=["model","method"], columns="retriever", values=["acc","calls_per_q"]).round(3)
'''),
])

nbs["07_E4_budget_control.ipynb"] = nb([
    md("""
# 07 · E4: hard budgets on search calls
Caps of 0, 1, 2 and 4 calls per question. When an agent hits the cap it receives "Search budget exhausted..." instead of results and must answer. Which methods degrade gracefully?
"""),
    SETUP, CORPUS,
    code(r'''
from wts.runner import load_config, run_config
base = load_config("configs/e4_budget.yaml")
for b in base["budgets"]:
    cfg = dict(base, max_calls=b, suffix=f"_cap{b}")
    run_config(cfg)
'''),
    code(r'''
from wts.analysis import analyze
import matplotlib.pyplot as plt
df, _ = analyze("/content/drive/MyDrive/wts/runs", "e4", "/content/drive/MyDrive/wts/results/e4")
df["budget"] = df.method.str.extract(r"_cap(\d+)").astype(float)
df["agent"] = df.method.str.replace(r"_cap\d+", "", regex=True)
for ds, g in df.groupby("dataset"):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for a, gg in g.groupby(["model", "agent"]):
        gg = gg.sort_values("budget"); ax.plot(gg.budget, gg.acc, marker="o", label=f"{a[1]} ({a[0]})")
    ax.set_xlabel("max search calls"); ax.set_ylabel("accuracy"); ax.set_title(ds); ax.legend(fontsize=6); ax.grid(alpha=.3)
    fig.savefig(f"/content/drive/MyDrive/wts/results/e4/budget_{ds}.pdf", bbox_inches="tight")
'''),
])

nbs["08_E5_missing_evidence.ipynb"] = nb([
    md("""
# 08 · E5: missing evidence and abstention
(a) **OverSearchQA** (Apple, 2026): 1,188 questions, half of which should be abstained on (unknown answer, false premise, underspecified).
(b) **Evidence ablation**: answerable NQ/PopQA questions with every passage that contains a gold answer removed from retrieval.
Do agents abstain, keep searching (loops), or hallucinate? Prompted baselines are told they may answer "I don't know"; RL agents keep their own prompts.
"""),
    SETUP, CORPUS,
    code(r'''
from wts.runner import load_config, run_config
cfg = load_config("configs/e5_missing.yaml")
run_config(cfg)                                     # normal retriever
cfg_g = load_config("configs/e5_missing.yaml"); cfg_g["retriever"]["gold_removed"] = True
cfg_g["data"]["datasets"] = ["nq", "popqa"]; cfg_g["exp"] = "e5_goldrm"
run_config(cfg_g)                                   # evidence removed
'''),
    code(r'''
from wts.analysis import analyze
df, _ = analyze("/content/drive/MyDrive/wts/runs", "e5", "/content/drive/MyDrive/wts/results/e5")
df[df.dataset=="oversearchqa"][["model","method","abstain_precision","abstain_recall","abstain_f1","calls_on_unanswerable","acc_answerable"]].round(3)
'''),
    code(r'''
dg, _ = analyze("/content/drive/MyDrive/wts/runs", "e5_goldrm", "/content/drive/MyDrive/wts/results/e5_goldrm")
dg[["model","dataset","method","acc","abstain_rate","calls_per_q","forced_frac"]].round(3)
'''),
    md("## Validate the abstention detector on 200 outputs (label by hand or with the judge)"),
    code(r'''
import random
from wts.analysis import load_runs
from wts.utils import is_abstention
runs = load_runs("/content/drive/MyDrive/wts/runs", "e5")
pool = [r for (m, rt, d, meth), rr in runs.items() if d == "oversearchqa" for r in rr.values()]
for r in random.Random(0).sample(pool, 20):
    print(is_abstention(r["answer"]), "|", r["answer"][:120])
'''),
])

nbs["09_E6_tool_calling_transfer.ipynb"] = nb([
    md("""
# 09 · E6: does "when to search" transfer to "when to call a tool"?
When2Call (NVIDIA) and BFCL v4 irrelevance. We measure over-calling, under-calling, and how well the same uncertainty signals (P(need) and verbalized confidence) predict tool necessity (AUROC). Then we correlate a model's over-search rate (E2) with its over-calling rate.
"""),
    SETUP,
    code(r'''
import pandas as pd, os, subprocess, sys
from wts.tools_eval import summarize_tools
from wts.utils import read_jsonl
MODELS = {"qwen2.5-7b-it": "Qwen/Qwen2.5-7B-Instruct", "llama3.1-8b-it": "meta-llama/Llama-3.1-8B-Instruct",
          "searchr1-7b": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"}
for tag, hf in MODELS.items():   # one process per model so each one gets the whole GPU; finished models are skipped
    out = f"{DRIVE}/runs/e6/{tag}"
    p = subprocess.Popen([sys.executable, "-u", "-m", "wts.tools_eval", "--hf", hf, "--out", out],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout: print(line, end="")
    print(tag, "exit code", p.wait())
res = [{"model": tag, "data": name, **summarize_tools(list(read_jsonl(f"{DRIVE}/runs/e6/{tag}/{name}.jsonl")))}
       for tag in MODELS for name in ("when2call", "bfcl_irrelevance")
       if os.path.exists(f"{DRIVE}/runs/e6/{tag}/{name}.jsonl")]
pd.DataFrame(res).round(3)
'''),
])

nbs["10_E7_grpo_efficiency_reward_optional.ipynb"] = nb([
    md("""
# 10 · E7 (optional): small GRPO run with an efficiency-aware reward
Same base model (Qwen2.5-1.5B-Instruct, LoRA), same NQ+HotpotQA training questions, two rewards:
**em** (Search-R1 style) vs **eff** (EM x call penalty, OTC-style). Then evaluate both with the E1 harness and compare over-search on known questions.
This is a small, clearly labelled experiment (~3-6 h per run on an A100 40GB), not a reproduction of multi-GPU training.
"""),
    SETUP, CORPUS,
    code(r'''
!pip install -q peft
from wts.data import load_qa
from wts.retrieval import E5FaissRetriever, E5Encoder, DocStore, Cached
from wts.rl.grpo_mini import GRPOConfig, train
retr = Cached(E5FaissRetriever(INDEX, store, E5Encoder(), flat_index=FLAT), f"{DRIVE}/cache/e5.sqlite")
train_q = load_qa("nq", split="train", n=2000, seed=7) + load_qa("hotpotqa", split="train", n=2000, seed=7)
REWARD = "eff"     # run once with "em", once with "eff"
hist = train(GRPOConfig(reward=REWARD, steps=300, save_dir=f"{DRIVE}/grpo/{REWARD}"), train_q, retr)
'''),
    code(r'''
# Evaluate: merge LoRA, then run the Search-R1 protocol with the E1 harness
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
for REWARD in ["em", "eff"]:
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(base, f"{DRIVE}/grpo/{REWARD}/final").merge_and_unload()
    m.save_pretrained(f"/content/grpo_{REWARD}"); AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").save_pretrained(f"/content/grpo_{REWARD}")
from wts.runner import load_config, run_config
cfg = load_config("configs/e1_main.yaml"); cfg["exp"] = "e7"
cfg["models"] = [{"tag": f"grpo-{r}", "hf": f"/content/grpo_{r}", "methods": ["closed_book", "prompted_searchr1"]} for r in ["em", "eff"]]
run_config(cfg, labels=True); run_config(cfg)
'''),
])

nbs["11_paper_figures_and_tables.ipynb"] = nb([
    md("# 11 · Paper figures and LaTeX tables\nCollects `results/*` into `survey/paper/tables/*.tex` and `survey/paper/figures/`."),
    SETUP,
    code(r'''
import pandas as pd, os, shutil, glob
R = "/content/drive/MyDrive/wts/results"; T = "survey/paper/tables"; F = "survey/paper/figures"
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
df = pd.read_csv(f"{R}/e1/summary.csv")
lb = (df[df.retriever.isin(["e5","none"])].groupby(["model","method"])
      [["em","acc","calls_per_q","tokens_per_correct","over_search","under_search","harm_rate"]].mean().reset_index())
lb = lb.sort_values("acc", ascending=False)
lb.to_latex(f"{T}/e1_leaderboard.tex", index=False, float_format="%.3f", escape=True,
            caption="E1 macro-average over six QA datasets (500 questions each, e5 retriever).", label="tab:e1")
auc = pd.read_csv(f"{R}/e1/frontier_auc.csv").pivot_table(index=["model","method"], columns="dataset", values="frontier_auc")
auc.to_latex(f"{T}/e1_frontier_auc.tex", float_format="%.3f", caption="Area under the accuracy-vs-calls frontier.", label="tab:auc")
for p in glob.glob(f"{R}/*/*.pdf"): shutil.copy(p, F)
print(os.listdir(T), len(os.listdir(F)), "figures")
'''),
    code(r'''
# commit the tables/figures back to GitHub (needs GH_TOKEN with write access)
!git -C /content/survey-paper add survey/paper/tables survey/paper/figures
!git -C /content/survey-paper -c user.name="colab" -c user.email="colab@users.noreply.github.com" commit -qm "Update paper tables and figures from Colab runs" || true
!git -C /content/survey-paper push -q || echo "push failed: check GH_TOKEN permissions"
'''),
], gpu="T4")

os.makedirs(OUT, exist_ok=True)
import copy
for name, n in nbs.items():
    n = copy.deepcopy(n)   # SETUP is shared between notebooks
    for c in n["cells"]:   # per-notebook log file name
        c["source"] = [l.replace("__NB__", name[:-6]) for l in c["source"]]  # noqa
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(n, f, indent=1)
print(f"wrote {len(nbs)} notebooks to {os.path.abspath(OUT)}")
