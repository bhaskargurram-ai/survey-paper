"""LLM-as-judge for answer correctness (used to validate cover-match / EM on a sample).

Works with any ``Backend`` (e.g. a local vLLM Qwen2.5-7B-Instruct) or an
OpenAI-compatible endpoint. Report judge-vs-EM agreement in the appendix.
"""
from __future__ import annotations

import os
import re

JUDGE_PROMPT = ("You are grading a question-answering system.\nQuestion: {q}\nGold answers: {golds}\n"
                "Predicted answer: {pred}\n\nIs the predicted answer correct (it means the same thing as one of the "
                "gold answers)? Reply with only Yes or No.")


def judge_backend(llm, items: list[dict]) -> list[bool]:
    ps = [llm.chat([{"role": "user", "content": JUDGE_PROMPT.format(q=i["question"], golds="; ".join(i["answers"]),
                                                                     pred=i["answer"])}]) for i in items]
    return [g[0].text.strip().lower().startswith("yes") for g in llm.generate(ps, max_tokens=2, temperature=0.0)]


def judge_openai(items: list[dict], model: str | None = None, base_url: str | None = None) -> list[bool]:
    import requests

    url = (base_url or os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1")).rstrip("/") + "/chat/completions"
    key = os.environ.get("JUDGE_API_KEY", "")
    model = model or os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
    out = []
    for i in items:
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=60, json={
            "model": model, "temperature": 0, "max_tokens": 2,
            "messages": [{"role": "user", "content": JUDGE_PROMPT.format(q=i["question"], golds="; ".join(i["answers"]),
                                                                          pred=i["answer"])}]})
        txt = r.json()["choices"][0]["message"]["content"]
        out.append(bool(re.match(r"\s*yes", txt, re.IGNORECASE)))
    return out
