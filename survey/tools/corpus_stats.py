#!/usr/bin/env python3
"""Corpus statistics and figures for the survey.

Figures (PDF + PNG, written to ``--outdir``):

  papers_per_year.{pdf,png}      stacked bars: papers per year x category (T1..T7)
  heatmap_A_x_C.{pdf,png}        taxonomy coverage, Axis A (granularity) x Axis C
                                 (learning); empty cells hatched = research gaps
  heatmap_A_x_B / A_x_D          additional pairs via ``--pairs``

plus ``corpus_stats.json`` with all counts (for tables in the paper).

Axis codes are read from ``axis_A``..``axis_D`` columns (';'-separated, see
corpus/extraction_schema.yaml). If those columns are missing (e.g. the seed
corpus before extraction), ``--infer-axes`` derives PROVISIONAL codes from the
category and the title/note text with a transparent keyword heuristic, writes
them to ``<outdir>/inferred_axes.csv`` and stamps "provisional" on the figures.
Never report inferred codes as extracted data.

Examples
--------
    python tools/corpus_stats.py corpus/corpus_seed.csv --infer-axes --outdir figures/seed
    python tools/corpus_stats.py corpus/corpus_extracted.csv --only-included --pairs A:C A:B A:D
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AXIS_A, AXIS_B, AXIS_C, AXIS_D, CATEGORIES, split_multi  # noqa: E402

AXES = {"A": AXIS_A, "B": AXIS_B, "C": AXIS_C, "D": AXIS_D}
# Categorical slots in fixed order (validated reference palette, light mode).
CAT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

CATEGORY_TO_A = {"T1": ["A1"], "T2": ["A2"], "T3": ["A3"], "T4": ["A4"]}


def infer_axes(row: pd.Series) -> dict:
    """Keyword heuristic for provisional axis codes (documented, deterministic)."""
    text = " ".join(str(row.get(c, "")) for c in ("title", "one_line_note", "abstract")).lower()
    cat = str(row.get("category", ""))
    a = list(CATEGORY_TO_A.get(cat, []))
    if re.search(r"\bwhether\b|query[- ]level|complexity|classif|router|routing", text) and "A1" not in a:
        a.append("A1")
    if re.search(r"budget|stop|terminat|over-?search|number of (search|call)|efficien|turns?\b", text) and "A3" not in a:
        a.append("A3")
    if re.search(r"\btools?\b|function call|api call", text) and "A4" not in a:
        a.append("A4")
    if re.search(r"step|token-level|dynamic|interleav|during generation|active retrieval", text) and "A2" not in a:
        a.append("A2")

    c = []
    if re.search(r"reinforcement|\brl\b|grpo|ppo|reward|r1\b|-r1", text):
        c.append("C4")
    if re.search(r"\bdpo\b|preference|kto|simpo", text):
        c.append("C3")
    if re.search(r"fine-?tun|\bsft\b|instruction[- ]tun|distill|reflection token|trained classifier|train(ed)? a", text):
        c.append("C2")
    if not c and re.search(r"training-free|prompt|threshold|zero-shot|uncertainty|entropy|logit|probab", text):
        c.append("C1")
    if not c and cat in {"T1", "T2"}:
        c.append("C1")

    b = []
    if re.search(r"classif|complexity|router", text): b.append("B1")
    if re.search(r"uncertaint|entropy|logit|probab|confidence|consisten", text): b.append("B2")
    if re.search(r"self-knowledge|verbali|ask (the )?model|know(s)? (what|whether)", text): b.append("B3")
    if re.search(r"hidden|internal state|probe|representation", text): b.append("B4")
    if re.search(r"sufficien|evidence|context (is )?enough", text): b.append("B5")
    if "C4" in c: b.append("B6")

    d = []
    if re.search(r"cost|efficien|calls|latency|token|over-?search|overuse", text): d.append("D2")
    if re.search(r"abstain|abstention|refus|i don.?t know|unanswerable", text): d.append("D3")
    if re.search(r"budget", text): d.append("D4")
    if not d: d.append("D1")
    return {"axis_A": ";".join(a), "axis_B": ";".join(b), "axis_C": ";".join(c), "axis_D": ";".join(d)}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plot_year_category(df: pd.DataFrame, out: Path, note: str = ""):
    import matplotlib.pyplot as plt
    tab = pd.crosstab(df["year"].astype(str), df["category"]).sort_index()
    cats = [c for c in CATEGORIES if c in tab.columns] + [c for c in tab.columns if c not in CATEGORIES]
    tab = tab[cats]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bottom = pd.Series(0, index=tab.index)
    for i, c in enumerate(cats):
        ax.bar(tab.index, tab[c], bottom=bottom, color=CAT_COLORS[i % len(CAT_COLORS)],
               edgecolor="white", linewidth=1.5, width=0.62,
               label=f"{c} {CATEGORIES.get(c, '')}")
        bottom += tab[c]
    for x, tot in zip(tab.index, bottom):
        ax.text(x, tot + 0.8, str(int(tot)), ha="center", va="bottom", fontsize=8, color=TEXT)
    _style(ax)
    ax.set_ylabel("papers", color=TEXT2, fontsize=9)
    ax.set_xlabel("year of first version", color=TEXT2, fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
    title = "Papers per year and category"
    if note:
        title += f" ({note})"
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return tab


def coverage_matrix(df: pd.DataFrame, ax1: str, ax2: str) -> pd.DataFrame:
    rows, cols = list(AXES[ax1]), list(AXES[ax2])
    m = pd.DataFrame(0, index=rows, columns=cols)
    for _, r in df.iterrows():
        for a in split_multi(r.get(f"axis_{ax1}")):
            for b in split_multi(r.get(f"axis_{ax2}")):
                if a in m.index and b in m.columns:
                    m.loc[a, b] += 1
    return m


def plot_heatmap(m: pd.DataFrame, ax1: str, ax2: str, out: Path, note: str = ""):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#eaf2fc", "#9cc3f2", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(figsize=(1.35 * m.shape[1] + 2.6, 0.62 * m.shape[0] + 1.6))
    vmax = max(1, int(m.values.max()))
    ax.imshow(m.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = int(m.iat[i, j])
            if v == 0:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#f6f6f6", ec="#c8102e",
                                       lw=1.4, hatch="////"))
                ax.text(j, i, "0 (gap)", ha="center", va="center", fontsize=8, color="#c8102e", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
            else:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                        color="white" if v > 0.55 * vmax else TEXT)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels([f"{c}\n{AXES[ax2][c]}" for c in m.columns], fontsize=7.5, color=TEXT2)
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels([f"{r} {AXES[ax1][r]}" for r in m.index], fontsize=7.5, color=TEXT2)
    ax.set_xticks([x - 0.5 for x in range(1, m.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, m.shape[0])], minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    title = f"Taxonomy coverage: Axis {ax1} x Axis {ax2} (paper counts; hatched = empty cell)"
    if note:
        title += f"\n[{note}]"
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="corpus CSV (seed or extracted)")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--pairs", nargs="*", default=["A:C"], help="axis pairs for heatmaps, e.g. A:C A:B")
    ap.add_argument("--infer-axes", action="store_true", help="derive PROVISIONAL axis codes if missing")
    ap.add_argument("--only-included", action="store_true", help="keep decision == include")
    ap.add_argument("--exclude-categories", nargs="*", default=["T7"],
                    help="categories left out of heatmaps (default: T7 surveys)")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    df = pd.read_csv(args.input, dtype=str).fillna("")
    if args.only_included and "decision" in df.columns:
        df = df[df["decision"].str.lower() == "include"]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    note = ""
    have_axes = all(f"axis_{a}" in df.columns for a in "ABCD")
    if not have_axes:
        if not args.infer_axes:
            print("no axis_A..axis_D columns; pass --infer-axes for provisional codes", file=sys.stderr)
        else:
            inferred = df.apply(infer_axes, axis=1, result_type="expand")
            for c in inferred.columns:
                df[c] = inferred[c]
            df[["id", "title", "category", "axis_A", "axis_B", "axis_C", "axis_D"]].to_csv(
                outdir / "inferred_axes.csv", index=False)
            note = "provisional: keyword-inferred axes"
            have_axes = True

    stats: dict = {"n_papers": int(len(df))}
    if "year" not in df.columns and "date" in df.columns:
        df["year"] = df["date"].str[:4]
    if "category" in df.columns and "year" in df.columns:
        tab = plot_year_category(df, outdir / "papers_per_year", "")
        stats["per_year_category"] = {y: {k: int(v) for k, v in r.items()} for y, r in tab.iterrows()}
        stats["per_category"] = {k: int(v) for k, v in df["category"].value_counts().sort_index().items()}
        stats["per_year"] = {k: int(v) for k, v in df["year"].value_counts().sort_index().items()}
    if "has_code" in df.columns:
        stats["has_code_yes"] = int(df["has_code"].str.lower().str.startswith("yes").sum())
    if "venue" in df.columns:
        stats["peer_reviewed"] = int((df["venue"].str.strip().str.lower() != "arxiv").sum())

    if have_axes:
        hm = df[~df.get("category", pd.Series("", index=df.index)).isin(args.exclude_categories)]
        stats["heatmap_n_papers"] = int(len(hm))
        stats["coverage"] = {}
        for pair in args.pairs:
            a1, _, a2 = pair.upper().partition(":")
            m = coverage_matrix(hm, a1, a2)
            plot_heatmap(m, a1, a2, outdir / f"heatmap_{a1}_x_{a2}", note)
            stats["coverage"][f"{a1}x{a2}"] = m.astype(int).to_dict(orient="index")
            stats.setdefault("empty_cells", {})[f"{a1}x{a2}"] = [
                f"{r}x{c}" for r in m.index for c in m.columns if m.loc[r, c] == 0]
        for a in "ABCD":
            counts = {}
            for v in hm[f"axis_{a}"]:
                for code in split_multi(v):
                    counts[code] = counts.get(code, 0) + 1
            stats[f"axis_{a}_counts"] = dict(sorted(counts.items()))
        if note:
            stats["axes_note"] = note

    with open(outdir / "corpus_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_year_category", "coverage")}, indent=2))
    print(f"figures + corpus_stats.json written to {outdir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
