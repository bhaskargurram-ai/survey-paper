"""Experiment runner: one model at a time, all its methods x datasets, resumable.

Outputs one JSONL per (exp, model, retriever, dataset, method): each line is a
Trajectory plus scores and gold answers. Re-running skips ids already written, so a
Colab disconnect costs at most one batch.

Usage (CLI)::

    wts-run --config configs/e1_main.yaml [--only-model qwen7b] [--only-method flare@0.4]
    wts-run --config configs/e1_main.yaml --labels      # necessity labels (notebook 02)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

import yaml

from .data import Example, load_oversearchqa, load_qa, toy_corpus, toy_examples
from .methods import Ctx, build_method
from .metrics import score_row
from .utils import append_jsonl, read_jsonl


# ---------------------------------------------------------------- builders ---
def _existing(path):
    if path and not os.path.exists(path):
        print(f"[wts] {path} not found: dense retrieval uses the PQ index without exact re-ranking")
        return None
    return path


def build_retriever(cfg: dict | None):
    from . import retrieval as R

    if not cfg:
        return None
    kind = cfg["kind"]
    if kind == "toy":
        base = R.BM25sRetriever(toy_corpus(), name="toy")
    elif kind == "bm25s":
        base = R.BM25sRetriever.from_jsonl(cfg["corpus"], max_docs=cfg.get("max_docs"), name=cfg.get("name", "bm25s"))
    elif kind == "bm25":
        base = R.PyseriniBM25(cfg.get("prebuilt", "wikipedia-dpr-100w"), threads=cfg.get("threads", 8))
    elif kind == "e5":
        enc = R.E5Encoder(cfg.get("encoder", "intfloat/e5-base-v2"), device=cfg.get("device"))
        base = R.E5FaissRetriever(cfg["index"], R.DocStore(cfg["corpus"]), enc, nprobe=cfg.get("nprobe", 256),
                                  flat_index=_existing(cfg.get("flat_index")), refine=cfg.get("refine", 50))
    elif kind == "hybrid":
        enc = R.E5Encoder(cfg.get("encoder", "intfloat/e5-base-v2"), device=cfg.get("device"))
        base = R.HybridRerank(R.PyseriniBM25(cfg.get("prebuilt", "wikipedia-dpr-100w")), enc, cfg.get("n_candidates", 50))
    else:
        raise ValueError(kind)
    if cfg.get("cache"):
        base = R.Cached(base, cfg["cache"])
    if cfg.get("degraded"):
        base = R.Degraded(base, p=float(cfg["degraded"]), seed=cfg.get("seed", 0))
    if cfg.get("gold_removed"):
        base = R.GoldRemoved(base)
    return base


def build_llm(mcfg: dict):
    from .llm import gpu_dtype, load_backend

    kw = dict(mcfg.get("engine_kwargs", {}))
    kw.setdefault("dtype", gpu_dtype())
    return load_backend(mcfg.get("backend", "vllm"), mcfg["hf"], fallback=mcfg.get("fallback", True), **kw)


def load_data(dcfg: dict) -> dict[str, list[Example]]:
    out = {}
    for name in dcfg["datasets"]:
        if name == "toy":
            out[name] = toy_examples()
        elif name == "oversearchqa":
            out[name] = load_oversearchqa(n=dcfg.get("n_oversearch"), seed=dcfg.get("seed", 0))
        else:
            out[name] = load_qa(name, split=dcfg.get("split"), n=dcfg.get("n", 500), seed=dcfg.get("seed", 0),
                                cache_dir=dcfg.get("cache_dir"))
    return out


def out_path(cfg, model_tag, retr_name, dataset, method, suffix="") -> str:
    safe = method.replace("@", "_at_")
    return os.path.join(cfg["out_dir"], cfg["exp"], model_tag, retr_name or "none", dataset, f"{safe}{suffix}.jsonl")


def retr_tag(rcfg: dict | None) -> str:
    if not rcfg:
        return "none"
    t = rcfg.get("name") or rcfg["kind"]
    if rcfg.get("degraded"):
        t += f"+deg{rcfg['degraded']}"
    if rcfg.get("gold_removed"):
        t += "+goldrm"
    return t


# ------------------------------------------------------------------- run ---
def run_method(method_name, examples, ctx: Ctx, path: str, batch: int = 256, method_kwargs=None, log=print):
    done = {r["id"] for r in read_jsonl(path)}
    todo = [e for e in examples if e.id not in done]
    if not todo:
        log(f"  [skip] {os.path.relpath(path)} ({len(done)} done)")
        return
    m = build_method(method_name, **(method_kwargs or {}))
    t0 = time.time()
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        trajs = m.run(part, ctx)
        rows = []
        for e, t in zip(part, trajs):
            d = t.to_dict()
            d.update(score_row(d, e.answers))
            d["_answers"] = e.answers
            d["_dataset"] = e.dataset
            d["_question"] = e.question
            d["_meta"] = {k: e.meta[k] for k in ("s_pop", "should_abstain", "category", "hops") if k in e.meta}
            rows.append(d)
        append_jsonl(path, rows)
        log(f"  {method_name}: {min(i + batch, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)")


def run_config(cfg: dict, only_model=None, only_method=None, only_dataset=None, labels=False, log=print,
               isolate: bool = True):
    """Run every (model, dataset, method) in ``cfg``; resumable.

    With ``isolate`` (default) each model runs in its own Python subprocess. vLLM does not
    reliably give GPU memory back inside one process, so the second model would run out of
    memory; a fresh process per model also picks up packages upgraded after the kernel started.
    """
    data = load_data(cfg["data"])
    rcfg = cfg.get("retriever")
    retr = None
    skipped = []
    for mcfg in cfg["models"]:
        if only_model and mcfg["tag"] != only_model:
            continue
        methods = [m for m in mcfg.get("methods", []) if not only_method or m == only_method]
        if not methods and not labels:
            continue
        if not labels and not cfg.get("_llm_override") and _runs_done(cfg, mcfg, methods, data, rcfg, only_dataset):
            log(f"== model {mcfg['tag']}: all runs already complete, skipping (not loading the model)")
            continue
        if labels and not cfg.get("_llm_override") and _labels_done(cfg, mcfg, data, only_dataset):
            log(f"== model {mcfg['tag']}: labels already complete, skipping")
            continue
        if isolate and not cfg.get("_llm_override") and not cfg.get("_retriever_override"):
            if not _run_isolated(cfg, mcfg, only_method, only_dataset, labels, log):
                skipped.append(mcfg["tag"])
            continue
        log(f"== model {mcfg['tag']} ({mcfg['hf']})")
        try:
            llm = cfg.get("_llm_override") or build_llm(mcfg)
        except Exception as e:  # e.g. gated repo without access: skip this model, keep the run going
            log(f"!! could not load {mcfg['tag']} ({mcfg['hf']}): {type(e).__name__}: {str(e)[:300]}")
            log("   skipping it; fix the cause and re-run this cell, finished work is not redone")
            skipped.append(mcfg["tag"])
            _cleanup_gpu()
            continue
        if retr is None and not labels and any(m != "closed_book" for m in methods) and rcfg:
            retr = cfg.get("_retriever_override") or build_retriever(rcfg)
        for ds, exs in data.items():
            if only_dataset and ds != only_dataset:
                continue
            if labels:
                from .labels import necessity_labels

                p = os.path.join(cfg["out_dir"], "labels", mcfg["tag"], f"{ds}.jsonl")
                done = {r["id"] for r in read_jsonl(p)}
                todo = [e for e in exs if e.id not in done]
                lc = cfg.get("labels", {})
                for i in range(0, len(todo), 512):
                    append_jsonl(p, necessity_labels(llm, todo[i : i + 512], n=lc.get("n", 8),
                                                     temperature=lc.get("temperature", 1.0)))
                log(f"  labels {ds}: {len(done) + len(todo)}")
                continue
            for method in methods:
                ctx = Ctx(llm=llm, retriever=retr, k=cfg.get("k"), max_calls=cfg.get("max_calls"),
                          abstain_prompt=cfg.get("abstain_prompt", False), seed=cfg.get("seed", 0))
                path = out_path(cfg, mcfg["tag"], retr_tag(rcfg) if method != "closed_book" else "none", ds, method,
                                cfg.get("suffix", ""))
                run_method(method, exs, ctx, path, batch=cfg.get("batch", 256),
                           method_kwargs=cfg.get("method_kwargs", {}).get(method), log=log)
        if not cfg.get("_llm_override"):
            _free(llm)
    if skipped:
        log(f"!! skipped models (could not load): {', '.join(skipped)}")
    return skipped


def _run_isolated(cfg, mcfg, only_method, only_dataset, labels, log) -> bool:
    import subprocess
    import sys
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f)
    cmd = [sys.executable, "-u", "-m", "wts.runner", "--config", f.name, "--only-model", mcfg["tag"]]
    if only_method:
        cmd += ["--only-method", only_method]
    if only_dataset:
        cmd += ["--only-dataset", only_dataset]
    if labels:
        cmd.append("--labels")
    env = dict(os.environ)
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    out_lines = []
    for line in p.stdout:
        line = line.rstrip("\n")
        log(line)
        out_lines.append(line)
    rc = p.wait()
    os.unlink(f.name)
    _drop_model_cache(mcfg["hf"], log)
    if rc != 0:
        log(f"!! {mcfg['tag']} subprocess exited with code {rc}; skipping it (re-run to retry, finished work is kept)")
        return False
    return not any(l.startswith(f"!! could not load {mcfg['tag']}") for l in out_lines)


def _drop_model_cache(hf_id: str, log, min_free_gb: float = 60.0) -> None:
    """Delete a finished model's weights from the HF cache when local disk runs low.

    Colab's disk also holds the 65 GB exact e5 vectors, so ten 15 GB checkpoints do not fit.
    Results are on Drive; a rerun simply downloads the model again (~1 min).
    """
    import shutil

    try:
        if shutil.disk_usage("/").free / 1e9 >= min_free_gb:
            return
        from huggingface_hub.constants import HF_HUB_CACHE

        d = os.path.join(HF_HUB_CACHE, "models--" + hf_id.replace("/", "--"))
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            log(f"  (freed disk: removed cached weights of {hf_id})")
        xet = os.path.join(os.path.dirname(HF_HUB_CACHE), "xet")   # hf-xet chunk cache grows with every download
        if os.path.isdir(xet):
            shutil.rmtree(xet, ignore_errors=True)
    except Exception:
        pass


def _runs_done(cfg, mcfg, methods, data, rcfg, only_dataset=None) -> bool:
    for ds, exs in data.items():
        if only_dataset and ds != only_dataset:
            continue
        for method in methods:
            p = out_path(cfg, mcfg["tag"], retr_tag(rcfg) if method != "closed_book" else "none", ds, method,
                         cfg.get("suffix", ""))
            done = {r["id"] for r in read_jsonl(p)} if os.path.exists(p) else set()
            if any(e.id not in done for e in exs):
                return False
    return True


def _labels_done(cfg, mcfg, data, only_dataset=None) -> bool:
    for ds, exs in data.items():
        if only_dataset and ds != only_dataset:
            continue
        p = os.path.join(cfg["out_dir"], "labels", mcfg["tag"], f"{ds}.jsonl")
        done = {r["id"] for r in read_jsonl(p)} if os.path.exists(p) else set()
        if any(e.id not in done for e in exs):
            return False
    return True


def _cleanup_gpu():
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _free(llm):
    if hasattr(llm, "close"):
        llm.close()
    try:
        import torch
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        del llm
        gc.collect()


def load_config(path: str, retriever_variant: str | None = None, **overrides) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if retriever_variant:
        cfg["retriever"] = cfg["retriever_variants"][retriever_variant]
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only-model")
    ap.add_argument("--only-method")
    ap.add_argument("--only-dataset")
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--out-dir")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--retriever-variant")
    ap.add_argument("--suffix")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.retriever_variant, out_dir=a.out_dir, max_calls=a.max_calls, suffix=a.suffix)
    run_config(cfg, a.only_model, a.only_method, a.only_dataset, a.labels, isolate=False)


if __name__ == "__main__":
    main()
