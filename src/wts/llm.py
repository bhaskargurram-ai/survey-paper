"""LLM backends with one interface: ``generate(prompts, **sampling) -> list[list[Gen]]``.

* ``VLLMBackend``  - main backend on Colab (T4: dtype="half"; L4/A100: bf16).
* ``HFBackend``    - transformers fallback; also gives hidden states for the probe gate.
* ``MockBackend``  - deterministic scripted model for tests/smoke runs (no GPU).

Token accounting: ``Gen.n_prompt`` / ``Gen.n_gen`` are real token counts, so cost
metrics (tokens per correct answer) are comparable across methods.
"""
from __future__ import annotations

import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence


@dataclass
class Gen:
    text: str
    n_prompt: int = 0
    n_gen: int = 0
    tokens: list[str] = field(default_factory=list)          # decoded generated tokens
    logprobs: list[float] = field(default_factory=list)      # log p of each chosen token
    entropies: list[float] = field(default_factory=list)     # top-k entropy per position (approx.)
    top: list[dict] = field(default_factory=list)            # per position {token_str: logprob} (top-k)
    stop_reason: str | None = None                           # stop string hit, or None (EOS/length)
    finish_reason: str | None = None

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / len(self.logprobs) if self.logprobs else 0.0

    @property
    def min_prob(self) -> float:
        return math.exp(min(self.logprobs)) if self.logprobs else 1.0

    @property
    def mean_entropy(self) -> float:
        return sum(self.entropies) / len(self.entropies) if self.entropies else 0.0


def _entropy_from_top(lps: Sequence[float]) -> float:
    """Entropy of the renormalised top-k distribution (a lower bound proxy)."""
    if not lps:
        return 0.0
    m = max(lps)
    ps = [math.exp(l - m) for l in lps]
    z = sum(ps)
    return -sum((p / z) * math.log(p / z) for p in ps if p > 0)


class Backend:
    name = "base"

    def generate(self, prompts: list[str], max_tokens: int = 256, temperature: float = 0.0,
                 top_p: float = 1.0, stop: list[str] | None = None, n: int = 1,
                 logprobs: int | None = None, seed: int | None = 0,
                 logprob_token_ids: list[int] | None = None) -> list[list[Gen]]:
        raise NotImplementedError

    # chat formatting ---------------------------------------------------------
    def chat(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        tok = getattr(self, "tokenizer", None)
        if tok is not None and getattr(tok, "chat_template", None):
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        # plain fallback
        s = ""
        for m in messages:
            s += f"{m['role'].capitalize()}: {m['content']}\n"
        return s + ("Assistant:" if add_generation_prompt else "")

    def has_chat_template(self) -> bool:
        tok = getattr(self, "tokenizer", None)
        return tok is not None and bool(getattr(tok, "chat_template", None))

    def token_id(self, s: str) -> int | None:
        tok = getattr(self, "tokenizer", None)
        if tok is None:
            return None
        ids = tok.convert_tokens_to_ids([s])
        return ids[0] if ids and ids[0] != tok.unk_token_id else None


# -------------------------------------------------------------------- vLLM ---
class VLLMBackend(Backend):
    def __init__(self, model: str, dtype: str = "auto", max_model_len: int = 8192,
                 gpu_memory_utilization: float = 0.88, max_logprobs: int = 20,
                 enable_prefix_caching: bool = True, **kw):
        import os

        # In notebooks, vLLM's default is to start the engine in a separate *spawned* process.
        # On Colab that process often dies silently ("Engine core initialization failed ...
        # Failed core proc(s): {}") and hides the real error. Running the engine in-process
        # avoids the spawn entirely and surfaces any real error in the notebook.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        refresh_site_packages()
        from vllm import LLM

        cc = compute_capability()
        if cc is not None and cc < 8.0:
            # T4 (7.5): no bf16, and CUDA-graph capture / compiled kernels are the usual
            # failure points on pre-Ampere GPUs, so run eagerly.
            dtype = "half" if dtype in ("auto", "bfloat16") else dtype
            kw.setdefault("enforce_eager", True)

        self.name = model
        max_model_len = min(max_model_len, native_context(model) or max_model_len)
        base_tok = kw.pop("tokenizer_base", None)
        if base_tok and "tokenizer" not in kw:
            kw["tokenizer"] = rebuilt_tokenizer_dir(model, base_tok)
        self.max_model_len = max_model_len
        self.llm = LLM(model=model, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, max_logprobs=max_logprobs,
                       enable_prefix_caching=enable_prefix_caching, trust_remote_code=True, **kw)
        self.tokenizer = self.llm.get_tokenizer()
        from vllm import SamplingParams

        self._SP = SamplingParams
        self._sp_args = set(inspect.signature(SamplingParams).parameters) | set(
            getattr(SamplingParams, "__annotations__", {}))

    def close(self):
        """Best-effort release of GPU memory so the next model can load in the same session."""
        try:
            core = getattr(self.llm.llm_engine, "engine_core", None)
            if core is not None and hasattr(core, "shutdown"):
                core.shutdown()
        except Exception:
            pass
        self.llm = None
        _cleanup_cuda()

    def generate(self, prompts, max_tokens=256, temperature=0.0, top_p=1.0, stop=None, n=1,
                 logprobs=None, seed=0, logprob_token_ids=None):
        if not prompts:
            return []
        kw = dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p, n=n,
                  stop=stop or None, include_stop_str_in_output=True, seed=seed)
        if logprobs is not None:
            kw["logprobs"] = logprobs
        if logprob_token_ids is not None and "logprob_token_ids" in self._sp_args:
            kw["logprob_token_ids"] = list(logprob_token_ids)
            kw["logprobs"] = len(kw["logprob_token_ids"])   # vLLM requires the two to agree
        # Context guard: a long agent transcript must not crash the whole batch. Each request gets
        # max_tokens clipped to the room left; a prompt with no room returns an empty "length" output.
        prompts = list(prompts)
        limit = getattr(self, "max_model_len", None)
        lens = [len(x) for x in self.tokenizer(prompts, add_special_tokens=True)["input_ids"]] if limit else None
        ok = [i for i in range(len(prompts)) if not limit or limit - lens[i] - 1 >= 1]
        sps = [self._SP(**{**kw, "max_tokens": max_tokens if not limit else min(max_tokens, limit - lens[i] - 1)})
               for i in ok]
        outs_ok = self.llm.generate([prompts[i] for i in ok], sps, use_tqdm=len(ok) > 64) if ok else []
        outs = [None] * len(prompts)
        for i, o in zip(ok, outs_ok):
            outs[i] = o
        res = []
        for i, o in enumerate(outs):
            if o is None:
                res.append([Gen(text="", n_prompt=lens[i], finish_reason="length") for _ in range(n)])
                continue
            gens = []
            for c in o.outputs:
                g = Gen(text=c.text, n_prompt=len(o.prompt_token_ids or []), n_gen=len(c.token_ids),
                        stop_reason=c.stop_reason if isinstance(c.stop_reason, str) else None,
                        finish_reason=c.finish_reason)
                if c.logprobs:
                    for tid, d in zip(c.token_ids, c.logprobs):
                        chosen = d.get(tid)
                        g.logprobs.append(chosen.logprob if chosen is not None else -20.0)
                        g.tokens.append((chosen.decoded_token if chosen is not None else "") or "")
                        top = {(v.decoded_token or str(k)): v.logprob for k, v in d.items()}
                        g.top.append(top)
                        g.entropies.append(_entropy_from_top(list(top.values())))
                gens.append(g)
            res.append(gens)
        return res


# --------------------------------------------------------------------- HF ---
class HFBackend(Backend):
    """Slow but dependable. Used for hidden-state features and as a vLLM fallback."""

    def __init__(self, model: str, dtype: str = "auto", device_map: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        td = {"auto": "auto", "half": torch.float16, "bfloat16": torch.bfloat16, "float16": torch.float16,
              "bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype, "auto")
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=td, device_map=device_map)
        self.model.eval()

    def generate(self, prompts, max_tokens=256, temperature=0.0, top_p=1.0, stop=None, n=1,
                 logprobs=None, seed=0, logprob_token_ids=None):
        torch = self.torch
        res = []
        for p in prompts:
            enc = self.tokenizer(p, return_tensors="pt").to(self.model.device)
            gens = []
            for j in range(n):
                if seed is not None:
                    torch.manual_seed(seed + j)
                out = self.model.generate(
                    **enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None, top_p=top_p if temperature > 0 else None,
                    stop_strings=stop or None, tokenizer=self.tokenizer, output_scores=logprobs is not None,
                    return_dict_in_generate=True, pad_token_id=self.tokenizer.pad_token_id)
                ids = out.sequences[0, enc["input_ids"].shape[1]:]
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                g = Gen(text=text, n_prompt=int(enc["input_ids"].shape[1]), n_gen=int(len(ids)))
                if stop:
                    for s in stop:
                        if s in text:
                            g.text = text[: text.index(s) + len(s)]
                            g.stop_reason = s
                            break
                if logprobs is not None:
                    for t, sc in zip(ids, out.scores):
                        lp = torch.log_softmax(sc[0].float(), -1)
                        g.logprobs.append(float(lp[t]))
                        g.tokens.append(self.tokenizer.decode([int(t)]))
                        topv, topi = lp.topk(max(1, logprobs))
                        top = {self.tokenizer.decode([int(i)]): float(v) for v, i in zip(topv, topi)}
                        g.top.append(top)
                        g.entropies.append(_entropy_from_top(list(top.values())))
                gens.append(g)
            res.append(gens)
        return res

    def hidden_states(self, prompts: list[str], layers: Sequence[int] = (-8, -16), bs: int = 8):
        """Last-token hidden states (concatenated over ``layers``) for the probe gate."""
        import numpy as np

        torch = self.torch
        feats = []
        for i in range(0, len(prompts), bs):
            enc = self.tokenizer(prompts[i : i + bs], return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=True)
            hs = [out.hidden_states[l][:, -1, :].float().cpu().numpy() for l in layers]
            feats.append(np.concatenate(hs, axis=1))
        return np.concatenate(feats, axis=0)


# ------------------------------------------------------------------- mock ---
class MockBackend(Backend):
    """Deterministic fake model: ``policy(prompt) -> text``.

    Each whitespace token gets log-prob ``conf(prompt)`` so gates can be tested.
    Stop strings are honoured like vLLM with ``include_stop_str_in_output``.
    """

    def __init__(self, policy: Callable[[str], str], conf: Callable[[str], float] | None = None, name="mock"):
        self.policy, self.conf, self.name = policy, conf or (lambda p: -0.1), name
        self.tokenizer = None
        self.calls = 0

    def generate(self, prompts, max_tokens=256, temperature=0.0, top_p=1.0, stop=None, n=1,
                 logprobs=None, seed=0, logprob_token_ids=None):
        res = []
        for p in prompts:
            self.calls += 1
            full = self.policy(p)
            text, reason = full, None
            if stop:
                hits = [(full.find(s), s) for s in stop if s in full]
                if hits:
                    pos, s = min(hits)
                    text, reason = full[: pos + len(s)], s
            toks = re.findall(r"\S+\s*", text) or [""]
            lp = self.conf(p)
            g = Gen(text=text, n_prompt=len(p.split()), n_gen=len(toks), tokens=toks,
                    logprobs=[lp] * len(toks), entropies=[-lp] * len(toks),
                    top=[{t: lp} for t in toks], stop_reason=reason)
            res.append([g] * n)
        return res


_VLLM_BROKEN: str | None = None   # set after a failed start; later loads go straight to HF


def refresh_site_packages() -> None:
    """Process .pth files of packages installed *after* the kernel started.

    vLLM 0.34 imports ``cutlass`` from ``nvidia-cutlass-dsl``, which is only importable via a
    ``.pth`` file. Python reads .pth files at start-up, so after ``pip install`` inside a
    running Colab kernel ``import cutlass`` fails until the runtime restarts. Re-scanning the
    site-packages directories fixes that without a restart.
    """
    import site

    for d in site.getsitepackages() + [site.getusersitepackages()]:
        try:
            site.addsitedir(d)
        except Exception:
            pass


def native_context(model: str) -> int | None:
    """The model's trained context length from its config.json (e.g. 4096 for Llama-2 based Self-RAG)."""
    try:
        import json

        from huggingface_hub import hf_hub_download

        cfg = json.load(open(hf_hub_download(model, "config.json")))
        cfg = cfg.get("text_config", cfg)
        n = cfg.get("max_position_embeddings")
        return int(n) if n else None
    except Exception:
        return None


def rebuilt_tokenizer_dir(model: str, base: str) -> str:
    """A fast tokenizer for ``model`` = ``base``'s tokenizer.json plus ``model``'s added tokens.

    Self-RAG ships only a SentencePiece ``tokenizer.model``; converting it needs a protobuf
    runtime newer than Colab's, which fails. Its vocabulary is Llama-2's 32,000 pieces plus the
    reflection tokens in ``added_tokens.json``, so we rebuild it exactly from a Llama-2
    tokenizer.json and check every added token lands on its original id.
    """
    import json
    import os

    from huggingface_hub import hf_hub_download
    from tokenizers import AddedToken
    from transformers import AutoTokenizer

    out = f"/tmp/wts_tok/{model.replace('/', '__')}"
    if os.path.exists(os.path.join(out, "tokenizer.json")):
        return out
    tok = AutoTokenizer.from_pretrained(base)
    try:
        added = json.load(open(hf_hub_download(model, "added_tokens.json")))
    except Exception:
        added = {}
    vocab = tok.get_vocab()
    for t, i in sorted(added.items(), key=lambda x: x[1]):
        if t in vocab:
            assert vocab[t] == i, f"{t}: id {vocab[t]} in base, {i} in {model}"
            continue
        assert i == len(tok), f"{t}: expected id {i}, next free id is {len(tok)}"
        # not "special": vLLM strips special tokens from output text, and Self-RAG reads them there
        tok.add_tokens([AddedToken(t, special=False, normalized=False)])
    for t, i in added.items():
        assert tok.convert_tokens_to_ids(t) == i, (t, i)
    if tok.pad_token is None and "<pad>" in added:
        tok.pad_token = "<pad>"
    tok.save_pretrained(out)
    print(f"[wts] rebuilt tokenizer for {model} from {base} (+{len(added)} added tokens) -> {out}")
    return out


_VLLM_ONLY = {"tokenizer_base", "tokenizer", "max_model_len", "gpu_memory_utilization", "max_logprobs", "enable_prefix_caching",
              "enforce_eager", "tensor_parallel_size", "swap_space", "kv_cache_dtype", "quantization"}


def load_backend(kind: str, model: str, fallback: bool = True, **kw) -> Backend:
    """``kind`` is "vllm", "hf" or "auto". With ``fallback`` a vLLM start-up failure
    falls back to the (slower) HF backend instead of stopping the notebook."""
    global _VLLM_BROKEN
    if kind in ("vllm", "auto") and _VLLM_BROKEN and fallback:
        print(f"[wts] vLLM failed earlier in this session ({_VLLM_BROKEN}); using transformers. "
              "Restart the runtime to retry vLLM.")
        kind = "hf"
    if kind in ("vllm", "auto"):
        try:
            return VLLMBackend(model, **kw)
        except Exception as e:  # noqa: BLE001
            if not fallback:
                raise
            if not isinstance(e, ValueError):   # config/validation errors are per-model, not a broken vLLM
                _VLLM_BROKEN = f"{type(e).__name__}: {str(e)[:120]}"
            import traceback

            print("[wts] vLLM failed to start; falling back to transformers (much slower).\n"
                  f"[wts] reason: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
            _cleanup_cuda()
            kind = "hf"
    if kind == "hf":
        hf_kw = {k: v for k, v in kw.items() if k not in _VLLM_ONLY}
        return HFBackend(model, **hf_kw)
    raise ValueError(kind)


def _cleanup_cuda():
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def compute_capability() -> float | None:
    """GPU compute capability via nvidia-smi, *without* initialising CUDA in this process
    (initialising CUDA before vLLM starts forces the fragile 'spawn' start method)."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except Exception:
        return None


def gpu_dtype() -> str:
    """bf16 on Ampere+ (L4, A100); fp16 on T4 (compute capability 7.5)."""
    cc = compute_capability()
    if cc is None:
        return "auto"
    return "bfloat16" if cc >= 8.0 else "half"
