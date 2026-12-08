#!/usr/bin/env python3
"""Generate a README-style "awesome list" (Markdown) grouped by the taxonomy.

Grouping:
  * method papers are grouped by Axis A (A1 whether, A2 when, A3 how much / stop,
    A4 which-or-none); a paper with several A codes appears under its first code
    and lists the others in the "Also" column;
  * T5 (knowledge boundary & abstention), T6 (benchmarks & analyses) and T7
    (surveys) get their own sections;
  * without axis columns, groups fall back to the seed categories T1..T7.

Each entry: linked title, venue, year, signal (B), learning (C), objective (D),
code / checkpoint badges and the one-line note.

Examples
--------
    python tools/make_awesome_list.py corpus/corpus_extracted.csv -o AWESOME.md --only-included
    python tools/make_awesome_list.py corpus/corpus_seed.csv -o /tmp/awesome.md   # category fallback
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import AXIS_A, CATEGORIES, split_multi  # noqa: E402

SECTION_INTRO = {
    "A1": "Query-level gates that decide *whether* to retrieve before generation starts.",
    "A2": "Step-level triggers that decide *when* to retrieve during generation or multi-step reasoning.",
    "A3": "Episode-level control of *how much* to search and *when to stop* (budgets, termination, RL agents).",
    "A4": "Tool-call necessity: choosing *which tool or none*, mitigating tool overuse.",
    "T5": "Knowledge boundaries and abstention in retrieval-augmented LLMs.",
    "T6": "Benchmarks, datasets and empirical analyses of retrieval/tool necessity.",
    "T7": "Related surveys (background).",
}


def _url(row) -> str:
    u = str(row.get("url", "")).strip()
    if u:
        return u
    rid = str(row.get("id", ""))
    return f"https://arxiv.org/abs/{rid}" if re.match(r"\d{4}\.\d{4,5}$", rid) else ""


def _link_badge(val: str, label: str) -> str:
    val = str(val or "").strip()
    if not val.lower().startswith("yes"):
        return ""
    m = re.search(r"\(([^)]+)\)", val)
    if m:
        target = m.group(1).split(";")[0].strip()
        if not target.startswith("http"):
            target = "https://" + target
        return f"[{label}]({target})"
    return label


def _md_escape(s: str) -> str:
    return str(s or "").replace("|", "\\|").replace("\n", " ").strip()


def entry_row(r, also: str) -> str:
    title = _md_escape(r.get("title", ""))
    url = _url(r)
    t = f"[{title}]({url})" if url else title
    venue = _md_escape(r.get("venue", "")) or "arXiv"
    arts = " ".join(x for x in (_link_badge(r.get("has_code"), "code"),
                                _link_badge(r.get("open_checkpoint"), "ckpt")) if x)
    cols = [t, venue, str(r.get("year", "")),
            _md_escape(r.get("axis_B", "")).replace(";", ", "),
            _md_escape(r.get("axis_C", "")).replace(";", ", "),
            _md_escape(r.get("axis_D", "")).replace(";", ", "),
            also, arts, _md_escape(r.get("one_line_note", "") or r.get("headline_claim", ""))]
    return "| " + " | ".join(cols) + " |"


HEADER = ("| Paper | Venue | Year | Signal (B) | Learning (C) | Objective (D) | Also | Artifacts | Note |\n"
          "|---|---|---|---|---|---|---|---|---|")


def build(df: pd.DataFrame, title: str) -> str:
    use_axes = "axis_A" in df.columns and df["axis_A"].str.strip().ne("").any()
    groups: dict[str, list[str]] = {}
    for _, r in df.sort_values(["year", "title"], ascending=[False, True]).iterrows():
        cat = str(r.get("category", ""))
        a = split_multi(r.get("axis_A")) if use_axes else []
        if cat in ("T5", "T6", "T7") or not a:
            key, also = (cat if cat in CATEGORIES else "other"), ", ".join(a)
        else:
            key, also = a[0], ", ".join(a[1:])
        groups.setdefault(key, []).append(entry_row(r, also))

    order = (["A1", "A2", "A3", "A4"] if use_axes else ["T1", "T2", "T3", "T4"]) + ["T5", "T6", "T7", "other"]
    names = {**{k: f"{k}: {v}" for k, v in AXIS_A.items()}, **{k: f"{k}: {v}" for k, v in CATEGORIES.items()},
             "other": "Other"}
    lines = [f"# {title}", "",
             "Companion paper list for *To Search or Not to Search: A Survey and Unified Benchmark of Retrieval "
             "and Tool-Call Calibration, from Adaptive RAG to Agentic Search Agents*.", "",
             f"_{len(df)} papers; generated {dt.date.today().isoformat()} by `survey/tools/make_awesome_list.py` "
             "-- do not edit by hand, edit the corpus CSV instead._", "",
             "**Taxonomy codes.** Axis A granularity: A1 whether, A2 when, A3 how much/stop, A4 which-or-none. "
             "Axis B signal: B1 classifier, B2 internal uncertainty, B3 verbalized self-knowledge, B4 hidden-state "
             "probe, B5 evidence sufficiency, B6 learned RL policy. Axis C learning: C1 training-free, C2 SFT, "
             "C3 preference optimization, C4 RL. Axis D objective: D1 accuracy, D2 +cost, D3 +abstention, "
             "D4 budget-conditioned.", "", "## Contents", ""]
    present = [k for k in order if k in groups]
    for k in present:
        anchor = re.sub(r"[^a-z0-9 -]", "", names[k].lower()).replace(" ", "-")
        lines.append(f"- [{names[k]}](#{anchor}) ({len(groups[k])})")
    for k in present:
        lines += ["", f"## {names[k]}", ""]
        if k in SECTION_INTRO:
            lines += [SECTION_INTRO[k], ""]
        lines += [HEADER] + groups[k]
    lines += ["", "## Contributing", "",
              "Open an issue or PR adding a row to `survey/corpus/corpus_extracted.csv` "
              "(fields: `survey/corpus/extraction_schema.yaml`). Inclusion criteria: `survey/protocol/PROTOCOL.md`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="corpus CSV (extracted preferred; seed works with category fallback)")
    ap.add_argument("-o", "--output", required=True, help="output Markdown file")
    ap.add_argument("--only-included", action="store_true", help="keep decision in {include, background}")
    ap.add_argument("--title", default="Awesome To-Search-or-Not-to-Search")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.input, dtype=str).fillna("")
    if args.only_included and "decision" in df.columns:
        df = df[df["decision"].str.lower().isin(["include", "background"])]
    md = build(df, args.title)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(md, encoding="utf-8")
    print(f"wrote {args.output} ({len(df)} papers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
