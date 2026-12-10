"""Figures for the preprint: Figure 1 (teaser) and corpus growth.

Run from the repository root:  python scripts/paper_figures.py
Inputs: survey/paper/results/e1/summary.csv, survey/corpus/*.  Outputs: survey/paper/figures/*.pdf
"""
import csv, json, os
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG = "survey/paper/figures"
# Reference categorical palette (light mode), fixed order.
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "legend.frameon": False,
})


def teaser():
    d = pd.read_csv("survey/paper/results/e1/summary.csv")
    d = d[d.retriever.isin(["e5", "none"])]
    m = d.groupby(["model", "method"])[["acc", "calls_per_q"]].mean()
    reader = "llama3.1-8b-it"
    pipe = {"closed_book": "Closed book", "gate:random": "Random gate",
            "gate:mean_logprob": "Uncertainty gate", "single_rag": "Always retrieve",
            "gate:oracle": "Oracle gate"}
    agents = {"searchr1": "Search-R1", "r1searcher": "R1-Searcher", "research": "ReSearch",
              "asearcher": "ASearcher", "stepsearch": "StepSearch", "zerosearch": "ZeroSearch"}
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    # Reader pipelines: one call or fewer.
    xs, ys = [], []
    for k, lab in pipe.items():
        r = m.loc[(reader, k)]
        xs.append(r.calls_per_q); ys.append(r.acc)
    ax.scatter(xs[:4], ys[:4], s=26, color=S[0], edgecolor="white", lw=0.8, zorder=3,
               label="Llama-3.1-8B + gate / one call")
    ax.scatter([xs[4]], [ys[4]], s=70, marker="*", color=S[0], edgecolor="white", lw=0.6, zorder=4)
    ag = []
    for k, lab in agents.items():
        mod = [i for i in m.index if i[1] == k][0]
        r = m.loc[mod]; ag.append((r.calls_per_q, r.acc, lab))
    ax.scatter([a[0] for a in ag], [a[1] for a in ag], s=26, marker="s", color=S[1],
               edgecolor="white", lw=0.8, zorder=3, label="RL-trained search agents (7B)")
    best = max(a[1] for a in ag)
    ax.axhline(best, color=S[1], lw=0.8, ls=(0, (3, 2)), zorder=1)
    # Selective labels.
    def lab(x, y, t, dx, dy, ha="left"):
        ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=INK, fontsize=7.5)
    lab(xs[0], ys[0], "closed book", 5, 0)
    lab(xs[1], ys[1], "random gate", -6, -3, ha="right")
    lab(xs[2], ys[2], "uncertainty gate", -6, 2, ha="right")
    lab(xs[3], ys[3], "always retrieve", 0, 9, ha="center")
    lab(xs[4], ys[4], "oracle gate", -6, -7, ha="right")
    lo = min(ag, key=lambda a: a[0]); hi = max(ag, key=lambda a: a[0])
    ax.text(3.3, best + 0.004, "best agent", ha="right", va="bottom", color=INK2, fontsize=7)
    ax.set_xlabel("Search calls per question")
    ax.set_ylabel("Accuracy (cover match)")
    ax.set_xlim(-0.75, 3.35); ax.set_ylim(0.235, 0.47)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{FIG}/teaser.pdf"); fig.savefig(f"{FIG}/teaser.png", dpi=200)
    plt.close(fig)
    print("teaser: oracle", xs[4], ys[4], "agents", [(round(a[0], 2), round(a[1], 3)) for a in ag])


def corpus_growth():
    meta = json.load(open("survey/corpus/arxiv_metadata.json"))
    rows = list(csv.DictReader(open("survey/corpus/corpus_seed.csv")))
    cats = [("T1", "A1 whether (query-level)"), ("T2", "A2 when (step-level)"),
            ("T3", "A3 how much (RL agents)"), ("T4", "A4 which tool or none"),
            ("T5", "Knowledge boundary, abstention"), ("T6", "Benchmarks, analyses"),
            ("T7", "Surveys")]
    # Half-years so that the 2025-2026 growth is visible.
    def period(d):
        y, mth = int(d[:4]), int(d[5:7])
        return f"{y}\nH{1 if mth <= 6 else 2}"
    c = Counter((period(meta[r["id"]]["published"]), r["category"]) for r in rows)
    periods = sorted({p for p, _ in c}, key=lambda s: (s[:4], s[-1]))
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    ax.grid(True, axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    bottom = [0] * len(periods)
    for i, (t, name) in enumerate(cats):
        h = [c[(p, t)] for p in periods]
        ax.bar(range(len(periods)), h, bottom=bottom, width=0.72, color=S[i], edgecolor="white",
               lw=1.0, label=name)
        bottom = [b + x for b, x in zip(bottom, h)]
    for i, b in enumerate(bottom):
        ax.text(i, b + 0.8, str(b), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(periods))); ax.set_xticklabels(periods, fontsize=7.5)
    ax.set_ylabel("Papers")
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.legend(loc="upper left", fontsize=7, ncol=2, handlelength=1.0, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{FIG}/corpus_growth.pdf"); fig.savefig(f"{FIG}/corpus_growth.png", dpi=200)
    plt.close(fig)
    print("periods", periods, bottom)


GATES = ["gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:verbal_conf",
         "gate:consistency", "gate:no_need", "gate:probe"]
A2 = ["flare@0.3", "flare@0.5", "dragin_lite@1.0", "dragin_lite@1.5", "ircot", "prompted_searchr1"]
AGENTS = ["searchr1", "r1searcher", "research", "asearcher", "stepsearch", "zerosearch"]


def _e1():
    d = pd.read_csv("survey/paper/results/e1/summary.csv")
    return d[d.retriever.isin(["e5", "none"])]


def pareto(dataset):
    d = _e1(); d = d[d.dataset == dataset]
    q = d[d.model == "qwen2.5-7b-it"].set_index("method")
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    g = q.loc[[m for m in GATES if m in q.index]]
    ax.scatter(g.calls_per_q, g.acc, s=20, color=S[0], edgecolor="white", lw=0.7, zorder=3,
               label="Qwen2.5-7B + uncertainty gates")
    a2 = q.loc[[m for m in A2 if m in q.index]]
    ax.scatter(a2.calls_per_q, a2.acc, s=22, marker="D", color=S[2], edgecolor="white", lw=0.7,
               zorder=3, label="Qwen2.5-7B + multi-step methods")
    ag = d[d.method.isin(AGENTS)]
    ax.scatter(ag.calls_per_q, ag.acc, s=24, marker="s", color=S[1], edgecolor="white", lw=0.7,
               zorder=3, label="RL-trained agents")
    ax.scatter([], [], s=20, color="white", edgecolor=S[0], lw=0.9, label="Always retrieve, random gate")
    for m, t, dx, dy, ha in [("closed_book", "closed book", 5, 0, "left"),
                             ("single_rag", None, 0, 0, "left"),
                             ("gate:random", None, 0, 0, "left"),
                             ("gate:oracle", "oracle gate", -6, 4, "right")]:
        r = q.loc[m]
        ax.scatter([r.calls_per_q], [r.acc], s=(60 if m == "gate:oracle" else 20),
                   marker=("*" if m == "gate:oracle" else "o"),
                   color=(S[0] if m == "gate:oracle" else "white"), edgecolor=S[0], lw=0.9, zorder=4)
        if t:
            ax.annotate(t, (r.calls_per_q, r.acc), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=7, color=INK)
    ax.set_xlabel("Search calls per question"); ax.set_ylabel("Accuracy (cover match)")
    ax.set_title({"nq": "Natural Questions", "hotpotqa": "HotpotQA"}.get(dataset, dataset),
                 fontsize=8.5, color=INK)
    ax.set_xlim(-0.6, max(pd.concat([q.calls_per_q, ag.calls_per_q]).max() + 0.4, 3.5))
    ax.legend(loc="lower right", fontsize=6.3, handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/pareto_{dataset}.pdf"); fig.savefig(f"{FIG}/pareto_{dataset}.png", dpi=200)
    plt.close(fig)


def over_under():
    d = _e1()
    d = d[d.over_search.notna() & (d.method != "closed_book") & (d.method != "hiprag")
          & (d.method != "gate:popularity")]
    g = d.groupby(["model", "method"])[["over_search", "under_search"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    groups = [("Gates and router (both readers)", lambda m: m.startswith("gate:") or m.startswith("adaptive"), S[0], "o"),
              ("Multi-step methods (both readers)", lambda m: m in A2 or m in ("single_rag", "selfrag"), S[2], "D"),
              ("RL-trained agents", lambda m: m in AGENTS, S[1], "s")]
    for lab, f, c, mk in groups:
        h = g[g.method.map(f) & (g.method != "gate:oracle")]
        ax.scatter(h.over_search, h.under_search, s=20, marker=mk, color=c, edgecolor="white", lw=0.7,
                   zorder=3, label=lab)
    o = g[g.method == "gate:oracle"]
    ax.scatter(o.over_search, o.under_search, s=60, marker="*", color=S[0], edgecolor="white", lw=0.6, zorder=4)
    for r in o.head(1).itertuples():
        ax.annotate("oracle gates", (r.over_search, r.under_search), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xlabel("Over-search rate (searched on known questions)")
    ax.set_ylabel("Under-search rate")
    ax.set_xlim(-0.04, 1.06); ax.set_ylim(-0.04, 1.0)
    ax.legend(loc="upper right", fontsize=6.3, handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/over_under.pdf"); fig.savefig(f"{FIG}/over_under.png", dpi=200)
    plt.close(fig)


def budget(dataset):
    d = pd.read_csv("survey/paper/results/e4/summary.csv")
    d = d[d.dataset == dataset].copy()
    d["base"] = d.method.str.replace(r"_cap\d", "", regex=True)
    d["cap"] = d.method.str.extract(r"_cap(\d)").astype(int)
    names = [("searchr1", "Search-R1"), ("r1searcher", "R1-Searcher"), ("research", "ReSearch"),
             ("stepsearch", "StepSearch"), ("prompted_searchr1", "Prompted agent"), ("ircot", "IRCoT")]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for i, (b, lab) in enumerate(names):
        h = d[d.base == b].sort_values("cap")
        ax.plot(h.cap, h.acc, color=S[i], lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, label=lab)
    ax.set_xticks([0, 1, 2, 4]); ax.set_xlabel("Cap on search calls"); ax.set_ylabel("Accuracy (cover match)")
    ax.set_title({"hotpotqa": "HotpotQA", "musique": "MuSiQue", "nq": "Natural Questions"}[dataset],
                 fontsize=8.5, color=INK)
    ax.legend(loc=("lower right" if dataset == "hotpotqa" else "upper left"), fontsize=6.3, ncol=2, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3); fig.savefig(f"{FIG}/budget_{dataset}.pdf"); fig.savefig(f"{FIG}/budget_{dataset}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    teaser(); corpus_growth()
    for ds in ("nq", "hotpotqa"):
        pareto(ds)
    over_under()
    for ds in ("hotpotqa", "musique"):
        budget(ds)
