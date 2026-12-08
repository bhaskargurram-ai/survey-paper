"""Method registry. ``build_method("flare@0.4")`` etc."""
from __future__ import annotations

from .active import DRAGINLite, FLARE
from .agents import SPECS, TagAgent
from .base import Ctx, Method, Trajectory
from .baselines import IRCoT, ClosedBook, SingleRAG
from .selfrag import SelfRAG


def build_method(name: str, **kw) -> Method:
    base, _, arg = name.partition("@")
    if base == "closed_book":
        return ClosedBook(**kw)
    if base == "single_rag":
        return SingleRAG(**kw)
    if base == "ircot":
        return IRCoT(**kw)
    if base == "flare":
        return FLARE(theta=float(arg or 0.4), **kw)
    if base == "dragin_lite":
        return DRAGINLite(theta=float(arg or 1.2), **kw)
    if base == "selfrag":
        return SelfRAG(threshold=float(arg or 0.2), **kw)
    if base in SPECS:
        return TagAgent(base, **kw)
    raise KeyError(f"unknown method {name!r}")


__all__ = ["build_method", "Ctx", "Method", "Trajectory", "SPECS", "TagAgent"]
