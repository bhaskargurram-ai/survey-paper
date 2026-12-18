"""Shared helpers for the GPU bundle: run one model per process (vLLM does not release GPU memory
reliably inside one process) while keeping in-process monkey-patches (G1 abstention hint, G2 BGE prefix)."""
import copy
import subprocess
import sys

from wts.runner import run_config


def run_models(cfg: dict, only_model: str | None, argv: list[str]):
    """With --only-model: run that model in this process. Without: re-launch this script once per model."""
    if only_model:
        c = copy.deepcopy(cfg)
        c["models"] = [m for m in c["models"] if m["tag"] == only_model]
        run_config(c, isolate=False)
        return
    for m in cfg["models"]:
        r = subprocess.run([sys.executable, argv[0], *argv[1:], "--only-model", m["tag"]])
        if r.returncode != 0:
            print(f"!! {m['tag']} exited with {r.returncode}; continuing", flush=True)
