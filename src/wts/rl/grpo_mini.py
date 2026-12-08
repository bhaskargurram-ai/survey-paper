"""E7 (optional): a small, single-GPU GRPO run that adds an efficiency term to the reward.

Question it answers: on the *same* base model and data, does adding an OTC-style
call penalty to Search-R1's exact-match reward reduce over-search on questions the
model already knows, and what does it cost in accuracy on unknown ones?

This is deliberately small (Qwen2.5-1.5B/3B-Instruct + LoRA, a few hundred steps) and
labelled as such in the paper. It is NOT a reproduction of Search-R1 or OTC training
(those use multi-GPU veRL). Expected runtime: 3-6 h on an A100 40GB for 300 steps.

Algorithm: on-policy GRPO with one gradient step per batch (so the PPO ratio is 1),
group-normalised advantages, token-level k3 KL to the frozen base (LoRA disabled),
loss only on model-generated tokens (retrieved text is masked out).
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

from ..methods.agents import SEARCHR1_PROMPT, TAG_RE, _searchr1_docs
from ..utils import cover_match, exact_match


@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    reward: str = "eff"               # "em" (Search-R1 style) or "eff" (EM x call penalty)
    beta_calls: float = 0.3           # strength of the call penalty when reward == "eff"
    max_calls_norm: int = 4
    group_size: int = 4
    questions_per_step: int = 4
    steps: int = 300
    lr: float = 1e-5
    kl_coef: float = 0.01
    max_turns: int = 4
    max_new_tokens: int = 256
    topk: int = 3
    temperature: float = 1.0
    lora_r: int = 16
    seed: int = 0
    save_dir: str = "grpo_ckpt"


def reward_fn(answer: str, golds: list[str], n_calls: int, cfg: GRPOConfig) -> float:
    em = exact_match(answer, golds)
    if cfg.reward == "em":
        return em
    # OTC-style: correctness scaled down by the number of calls (only when correct, so
    # the policy is never rewarded for giving up on search when it is wrong).
    pen = 1.0 - cfg.beta_calls * min(n_calls, cfg.max_calls_norm) / cfg.max_calls_norm
    return em * pen


def segments_to_ids(tok, segments: list[tuple[str, bool]]):
    """Tokenise (text, is_model_generated) segments; return ids and a loss mask."""
    ids, mask = [], []
    for text, is_model in segments:
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        mask += [1 if is_model else 0] * len(t)
    return ids, mask


def rollout(model, tok, retriever, question: str, cfg: GRPOConfig, device):
    """One Search-R1-protocol episode with HF generate. Returns segments, answer, n_calls."""
    import torch

    prompt = tok.apply_chat_template([{"role": "user", "content": SEARCHR1_PROMPT.format(question=question)}],
                                     tokenize=False, add_generation_prompt=True)
    segs: list[tuple[str, bool]] = [(prompt, False)]
    ctx, n_calls, answer = prompt, 0, ""
    for turn in range(cfg.max_turns + 1):
        enc = tok(ctx, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=cfg.temperature,
                                 top_p=1.0, stop_strings=["</search>", "</answer>"], tokenizer=tok,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        segs.append((text, True))
        ctx += text
        a = TAG_RE["answer"].findall(text)
        q = TAG_RE["search"].findall(text)
        if a:
            answer = a[-1].strip()
            break
        if q and turn < cfg.max_turns:
            docs = retriever.search([q[-1].strip()], cfg.topk)[0]
            info = f"\n\n<information>{_searchr1_docs(docs)}</information>\n\n"
            segs.append((info, False))
            ctx += info
            n_calls += 1
        else:
            break
    return segs, answer, n_calls


def train(cfg: GRPOConfig, train_examples, retriever, log=print):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(device)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=cfg.lora_r, lora_alpha=2 * cfg.lora_r, lora_dropout=0.0,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    hist = []
    for step in range(cfg.steps):
        batch = random.sample(train_examples, cfg.questions_per_step)
        seqs, advs, stats = [], [], {"acc": 0.0, "calls": 0.0, "r": 0.0}
        model.eval()
        for ex in batch:
            group = [rollout(model, tok, retriever, ex.question, cfg, device) for _ in range(cfg.group_size)]
            rs = [reward_fn(a, ex.answers, c, cfg) for _, a, c in group]
            mu, sd = sum(rs) / len(rs), (sum((r - sum(rs) / len(rs)) ** 2 for r in rs) / len(rs)) ** 0.5
            for (segs, a, c), r in zip(group, rs):
                seqs.append(segments_to_ids(tok, segs))
                advs.append((r - mu) / (sd + 1e-4))
                stats["acc"] += cover_match(a, ex.answers) / len(batch) / cfg.group_size
                stats["calls"] += c / len(batch) / cfg.group_size
                stats["r"] += r / len(batch) / cfg.group_size
        model.train()
        opt.zero_grad()
        total = 0.0
        for (ids, mask), adv in zip(seqs, advs):
            if adv == 0 or sum(mask) == 0:
                continue
            x = torch.tensor([ids], device=device)
            m = torch.tensor([mask[1:]], device=device, dtype=torch.float32)
            logits = model(x).logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).squeeze(-1)
            with torch.no_grad(), model.disable_adapter():
                ref = torch.log_softmax(model(x).logits[:, :-1].float(), -1).gather(-1, x[:, 1:, None]).squeeze(-1)
            kl = torch.exp(ref - lp) - (ref - lp) - 1
            loss = (-(adv * lp) + cfg.kl_coef * kl)
            loss = (loss * m).sum() / m.sum() / len(seqs)
            loss.backward()
            total += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats.update(step=step, loss=total)
        hist.append(stats)
        if step % 10 == 0:
            log(f"step {step}: reward {stats['r']:.3f} acc {stats['acc']:.3f} calls/q {stats['calls']:.2f}")
        if (step + 1) % 50 == 0:
            model.save_pretrained(f"{cfg.save_dir}/step{step+1}")
    model.save_pretrained(f"{cfg.save_dir}/final")
    return hist
