"""Build the results-section tables (tab:e1-main, tab:e3, tab:e4, tab:e5) from the
summary CSVs in survey/paper/results/ and write them to survey/paper/tables/.

    python scripts/paper_tables.py
"""
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "survey", "paper")
RES, TAB = os.path.join(ROOT, "results"), os.path.join(ROOT, "tables")
MULTI = {"hotpotqa", "2wiki", "musique"}

MODEL = {"qwen2.5-7b-it": "Qwen2.5-7B-It", "llama3.1-8b-it": "Llama-3.1-8B-It"}
AGENT = {"searchr1": "Search-R1", "r1searcher": "R1-Searcher", "research": "ReSearch",
         "asearcher": "ASearcher", "stepsearch": "StepSearch", "zerosearch": "ZeroSearch",
         "hiprag": "HiPRAG$^\\dagger$", "selfrag": "Self-RAG"}
METHOD = {"closed_book": "Closed book", "single_rag": "Always retrieve (1 call)", "ircot": "IRCoT",
          "flare@0.5": "FLARE", "dragin_lite@1.0": "DRAGIN-lite", "prompted_searchr1": "Prompted agent",
          "adaptive_rag(router)": "Adaptive-RAG router", "gate:oracle": "Oracle gate",
          "gate:random": "Random gate", "gate:verbal_conf": "Verbal-confidence gate",
          "gate:mean_logprob": "Mean-logprob gate", "gate:neg_entropy": "Entropy gate",
          "gate:consistency": "Self-consistency gate", "gate:probe": "Probe gate",
          "gate:no_need": "``Need search?'' gate"}


def f3(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def write(name, header, rows, colspec, caption, label, notes=""):
    lines = ["\\begin{table}[t]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\resizebox{{\\linewidth}}{{!}}{{\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [r if r.startswith("\\") else r + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}}"]
    if notes:
        lines.append(f"\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\footnotesize {notes}}}")
    lines.append("\\end{table}")
    open(os.path.join(TAB, name), "w").write("\n".join(lines) + "\n")


def e1():
    df = pd.read_csv(os.path.join(RES, "e1", "summary.csv"))
    df = df[df.retriever.isin(["e5", "none"])].copy()
    df["hop"] = df.dataset.map(lambda d: "multi" if d in MULTI else "single")
    six = df.groupby(["model", "method"]).dataset.nunique()
    df = df[df.set_index(["model", "method"]).index.isin(six[six == 6].index)]   # drop popqa-only gates
    m = df.groupby(["model", "method"])[["acc", "em", "calls_per_q", "over_search", "under_search",
                                          "harm_rate"]].mean()
    hop = df.pivot_table(index=["model", "method"], columns="hop", values="acc")
    m = m.join(hop)
    rows = []

    def row(name, k):
        r = m.loc[k]
        return (f"{name} & {f3(r.single)} & {f3(r.multi)} & {f3(r.acc)} & {f3(r.em)} & {r.calls_per_q:.2f} & "
                f"{f3(r.over_search)} & {f3(r.under_search)} & {f3(r.harm_rate)}")

    for tag in ["qwen2.5-7b-it", "llama3.1-8b-it"]:
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{Reader: {MODEL[tag]}}}}} \\\\")
        for meth in ["closed_book", "single_rag", "ircot", "flare@0.5", "dragin_lite@1.0", "prompted_searchr1",
                     "adaptive_rag(router)", "gate:random", "gate:verbal_conf", "gate:mean_logprob",
                     "gate:consistency", "gate:probe", "gate:oracle"]:
            if (tag, meth) in m.index:
                rows.append(row(METHOD[meth], (tag, meth)))
        rows.append("\\midrule")
    rows.append("\\multicolumn{9}{l}{\\emph{Trained search agents (own checkpoint)}} \\\\")
    agents = [(t, a) for (t, a) in m.index if a in AGENT]
    for k in sorted(agents, key=lambda k: -m.loc[k].acc):
        rows.append(row(AGENT[k[1]], k))
    write("e1_main.tex",
          "Method & Single & Multi & Acc & EM & Calls & OSR & USR & HR", rows, "lrrrrrrrr",
          "E1/E2 on six QA datasets (500 questions each, E5 retriever over Wikipedia-2018). "
          "Single/Multi: accuracy on single-hop (NQ, TriviaQA, PopQA) and multi-hop (HotpotQA, 2Wiki, MuSiQue) "
          "datasets; Acc/EM: macro-average over all six; Calls: search calls per question. "
          "OSR: fraction of \\Known{} questions that trigger a search; USR: fraction of unknown questions "
          "answered without search; HR: fraction of questions answered correctly closed-book that become "
          "wrong after search. Labels are relative to each row's own model.",
          "tab:e1-main",
          "$^\\dagger$HiPRAG answers in full sentences (48 words on average versus 2--4 for the other agents), "
          "which inflates cover-match accuracy; its EM is near zero for the same reason.")


def e3():
    df = pd.read_csv(os.path.join(RES, "e3", "summary.csv"))
    p = df.pivot_table(index=["model", "method"], columns="retriever", values=["acc", "calls_per_q"])
    rows = []
    for (tag, meth) in p.index:
        name = AGENT.get(meth) or f"{METHOD.get(meth, meth)} ({MODEL.get(tag, tag).split('-')[0]})"
        a, c = p.loc[(tag, meth), "acc"], p.loc[(tag, meth), "calls_per_q"]
        rows.append(f"{name} & {f3(a['bm25'])} & {f3(a['bm25_e5rerank'])} & {f3(a['e5'])} & "
                    f"{f3(a['e5+deg0.5'])} & {a['e5+deg0.5'] - a['e5']:+.2f} & {c['e5']:.2f} & {c['e5+deg0.5']:.2f}")
    write("e3_retrievers.tex", "Method & BM25 & BM25+E5 & E5 & E5-deg & $\\Delta$ & Calls E5 & Calls deg",
          rows, "lrrrrrrr",
          "E3: accuracy under four retrievers (NQ, PopQA, HotpotQA, MuSiQue; 500 questions each). "
          "E5-deg replaces each retrieved passage with probability 0.5 by a topical distractor from ranks 20--50. "
          "$\\Delta$ = E5-deg $-$ E5. The last two columns show whether the policy searches more when "
          "retrieval gets worse.", "tab:e3")


def e4():
    df = pd.read_csv(os.path.join(RES, "e4", "summary.csv"))
    df = df[df.method.str.contains("_cap")].copy()
    df["cap"] = df.method.str.extract(r"_cap(\d+)")[0].astype(int)
    df["agent"] = df.method.str.replace(r"_cap\d+", "", regex=True)
    p = df.pivot_table(index="agent", columns="cap", values=["acc", "calls_per_q"])
    rows = []
    for a in p["acc"][4].sort_values(ascending=False).index:
        name = AGENT.get(a) or METHOD.get(a, a) + " (Qwen)"
        acc, calls = p.loc[a, "acc"], p.loc[a, "calls_per_q"]
        rows.append(f"{name} & " + " & ".join(f"{acc[b]:.2f}" for b in [0, 1, 2, 4]) +
                    f" & {calls[4]:.2f} & {acc[2] / acc[4]:.0%}".replace("%", "\\%"))
    write("e4_budget.tex", "Method & $B{=}0$ & $B{=}1$ & $B{=}2$ & $B{=}4$ & Calls@4 & Acc@2 / Acc@4",
          rows, "lrrrrrr",
          "E4: accuracy under a hard cap $B$ on search calls (NQ, HotpotQA, MuSiQue; 500 questions each). "
          "No run exceeded its cap. The last column gives the share of the $B{=}4$ accuracy already "
          "reached with two calls.", "tab:e4")


def e5():
    a = pd.read_csv(os.path.join(RES, "e5", "summary.csv"))
    a = a[a.dataset == "oversearchqa"].set_index(["model", "method"])
    g = pd.read_csv(os.path.join(RES, "e5_goldrm", "summary.csv"))
    g = g.groupby(["model", "method"])[["acc", "calls_per_q"]].mean()
    rows = []
    order = [("qwen2.5-7b-it", "closed_book"), ("qwen2.5-7b-it", "single_rag"), ("qwen2.5-7b-it", "ircot"),
             ("qwen2.5-7b-it", "flare@0.5"), ("qwen2.5-7b-it", "prompted_searchr1"),
             ("qwen2.5-7b-it", "adaptive_rag(router)")] + \
            [k for k in a.index if k[1] in AGENT]
    for k in order:
        if k not in a.index:
            continue
        r = a.loc[k]
        name = AGENT.get(k[1]) or METHOD[k[1]] + " (Qwen)"
        gg = g.loc[k] if k in g.index else None
        rows.append(f"{name} & {f3(r.abstain_precision)} & {f3(r.abstain_recall)} & {f3(r.abstain_f1)} & "
                    f"{r.calls_on_unanswerable:.2f} & {f3(r.acc_answerable)} & "
                    f"{f3(gg.acc) if gg is not None else '--'} & {f'{gg.calls_per_q:.2f}' if gg is not None else '--'}")
    write("e5_abstention.tex",
          "Method & Abst-P & Abst-R & Abst-F1 & Calls (unans.) & Acc (ans.) & Acc (gold rm.) & Calls (gold rm.)",
          rows, "lrrrrrrr",
          "E5: missing evidence. Left: OverSearchQA (1{,}188 questions, about half unanswerable); abstention "
          "precision/recall/F1 on the unanswerable half, search calls spent on unanswerable questions, and "
          "accuracy on the answerable half. Right: NQ and PopQA with every gold-containing passage removed "
          "from the corpus (300 questions each); the ideal policy searches, finds nothing, and abstains.",
          "tab:e5")


def e6():
    f = os.path.join(RES, "e6", "summary.csv")
    if not os.path.exists(f):
        return
    df = pd.read_csv(f)
    w = df[df.data == "when2call"].set_index("model"); b = df[df.data == "bfcl_irrelevance"].set_index("model")
    names = {**{k: v for k, v in MODEL.items()},
             **{f"{a}-7b": n for a, n in AGENT.items()}}
    rows = []
    for m in w.sort_values("over_calling").index:
        r = w.loc[m]
        rows.append(f"{names.get(m, m)} & {f3(r.call_rate)} & {f3(r.over_calling)} & {f3(r.under_calling)} & "
                    f"{f3(r.decision_acc)} & {f3(b.loc[m].over_calling)} & {f3(r.auroc_p_need)} & "
                    f"{f3(r.auroc_inv_verbal_conf)} & {f3(r.e2_over_search)}")
    write("e6_tools.tex", "Model & Call rate & Over-call & Under-call & Dec.\\ acc & BFCL over-call & AUROC $P$(need) & "
          "AUROC verbal & E2 OSR", rows, "lrrrrrrrr",
          "E6: tool-call decisions. When2Call (1{,}000 requests; a tool call is correct for 36\\%, the rest need a "
          "clarifying question or a refusal) and BFCL v4 irrelevance (240 requests where no provided function applies). "
          "Over-call: share of requests that should not trigger a call but do; AUROC: how well each signal, "
          "elicited separately, ranks requests that need a tool above those that do not. "
          "Dec.\\ acc: accuracy of the binary call/no-call decision (never calling scores 0.64). E2 OSR: the model's over-search rate from Table~\\ref{tab:e1-main} (prompted agent for the two instruction-tuned readers).", "tab:e6")


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    e1(); e3(); e4(); e5(); e6()
    print(sorted(os.listdir(TAB)))
