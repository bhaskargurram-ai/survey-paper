"""Tables and numbers for the v5 GPU runs (G1, G3, G4, G5; G6 is scored by gpu_bundle/g6_score_heldout.py).

usage: python make_tables_v5_gpu.py --g1 RUNS_G1 --e6 RUNS_E6 --g3 RUNS_G3 --g5 G5_SUMMARY_CSV
                                    --labels RUNS_E1/labels --e6-summary E6_SUMMARY_CSV --out OUT_DIR --tables TABLE_DIR

RUNS_G1  : folder holding e5_abst2x2/<model>/<retriever>/<dataset>/<method>{,_abst}.jsonl (g1_abstention_2x2.py)
RUNS_E6  : folder holding <model>/{when2call,bfcl_irrelevance}.jsonl (g4_e6_rerun.py)
RUNS_G3  : folder holding labels_m16_T{0.7,1.0}/<model>/<dataset>.jsonl (g3_label_stability.py)
G5_SUMMARY_CSV : output of gpu_bundle/g5_summarize.py
E6_SUMMARY_CSV : output of scripts/e6_summary.py (for the E2 OSR and E1 calls/question columns)
All intervals: 95% percentile bootstrap, 10,000 resamples, seed 0 (paired by question where two arms are compared).
"""
import argparse, glob, itertools, json, math, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

B, SEED = 10_000, 0
DS6 = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
NAME = {"closed_book": "Closed book", "single_rag": "Always retrieve (1 call)", "ircot": "IRCoT", "flare_at_0.5": "FLARE",
        "prompted_searchr1": "Prompted agent", "r1searcher": "R1-Searcher", "research": "ReSearch", "searchr1": "Search-R1",
        "stepsearch": "StepSearch"}
MODEL = {"qwen2.5-7b-it": "Qwen2.5-7B-It", "llama3.1-8b-it": "Llama-3.1-8B-It", "searchr1-7b": "Search-R1",
         "r1searcher-7b": "R1-Searcher", "research-7b": "ReSearch", "asearcher-7b": "ASearcher", "stepsearch-7b": "StepSearch",
         "zerosearch-7b": "ZeroSearch", "hiprag-7b": "HiPRAG$^\\dagger$"}
ORDER = ["closed_book", "single_rag", "ircot", "flare_at_0.5", "prompted_searchr1", "r1searcher", "research", "searchr1", "stepsearch"]


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def boot_idx(n, rng):
    return rng.integers(0, n, size=(B, n))


def ci(vals):
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def abst_f1(y, a):
    tp = (y & a).sum(-1); p = np.where(a.sum(-1) > 0, tp / np.maximum(a.sum(-1), 1), np.nan)
    r = tp / np.maximum(y.sum(-1), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((p > 0) & (r > 0), 2 * p * r / (p + r), 0.0)
    return f


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    r = rankdata(s)  # ties get average ranks (counted as one half)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def f(x, d=2):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fci(lo, hi, d=2):
    return "--" if math.isnan(lo) else f"[{lo:.{d}f}, {hi:.{d}f}]"


def write(path, s):
    open(path, "w").write(s)


# ----------------------------------------------------------------------------------------- G1
def g1(runs, out, tab):
    rng = np.random.default_rng(SEED)
    root = os.path.join(runs, "e5_abst2x2")
    pairs = {}
    for p in glob.glob(os.path.join(root, "*", "*", "*", "*.jsonl")):
        model, retr, ds, fn = p.split(os.sep)[-4:]
        meth = fn[:-6]; arm = "with" if meth.endswith("_abst") else "without"; pol = meth.replace("_abst", "")
        pairs.setdefault((model, retr, ds, pol), {})[arm] = p
    rows = []
    for (model, retr, ds, pol), arms in sorted(pairs.items()):
        d = {a: {r["id"]: r for r in jl(p)} for a, p in arms.items()}
        both = sorted(set.intersection(*[set(v) for v in d.values()])) if len(d) == 2 else None
        row = dict(model=model, retriever=retr, dataset=ds, policy=pol, arms="+".join(sorted(d)))
        for a, rs in d.items():
            ids = sorted(rs); n = len(ids)
            ab = np.array([bool(rs[i]["abstained"]) for i in ids]); acc = np.array([rs[i]["acc"] for i in ids], float)
            calls = np.array([rs[i]["n_calls"] for i in ids], float)
            row[f"n_{a}"] = n; row[f"acc_{a}"] = acc.mean(); row[f"abst_rate_{a}"] = ab.mean(); row[f"calls_{a}"] = calls.mean()
            if ds == "oversearchqa":
                y = np.array([bool(rs[i]["_meta"]["should_abstain"]) for i in ids])
                row[f"abst_f1_{a}"] = float(abst_f1(y[None], ab[None])[0])
                row[f"calls_unans_{a}"] = calls[y].mean(); row[f"acc_ans_{a}"] = acc[~y].mean()
                tp = (y & ab).sum(); row[f"abst_p_{a}"] = tp / ab.sum() if ab.sum() else np.nan; row[f"abst_r_{a}"] = tp / y.sum()
        if both:
            n = len(both); I = boot_idx(n, rng)
            A = {a: np.array([bool(d[a][i]["abstained"]) for i in both]) for a in d}
            if ds == "oversearchqa":
                y = np.array([bool(d["with"][i]["_meta"]["should_abstain"]) for i in both])
                diff = abst_f1(y[I], A["with"][I]) - abst_f1(y[I], A["without"][I])
                row["d_abst_f1"] = row["abst_f1_with"] - row["abst_f1_without"]; row["d_abst_f1_lo"], row["d_abst_f1_hi"] = ci(diff)
                acc = {a: np.array([d[a][i]["acc"] for i in both], float) for a in d}
                m = ~y; Ia = boot_idx(m.sum(), rng)
                dd = acc["with"][m][Ia].mean(1) - acc["without"][m][Ia].mean(1)
                row["d_acc_ans"] = acc["with"][m].mean() - acc["without"][m].mean(); row["d_acc_ans_lo"], row["d_acc_ans_hi"] = ci(dd)
            else:
                diff = A["with"][I].mean(1) - A["without"][I].mean(1)
                row["d_abst_rate"] = A["with"].mean() - A["without"].mean(); row["d_abst_rate_lo"], row["d_abst_rate_hi"] = ci(diff)
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "g1_abstention_2x2.csv"), index=False)

    def model_of(pol):
        return "qwen2.5-7b-it" if pol in ("closed_book", "single_rag", "ircot", "flare_at_0.5", "prompted_searchr1") else pol + "-7b"
    L = []
    for pol in ORDER:
        o = df[(df.dataset == "oversearchqa") & (df.policy == pol)]
        if o.empty:
            continue
        o = o.iloc[0]
        gr = {ds: df[(df.dataset == ds) & (df.policy == pol)] for ds in ("nq", "popqa")}
        gcell = []
        for ds in ("nq", "popqa"):
            g = gr[ds].iloc[0] if not gr[ds].empty else None
            gcell += [f(g.get("abst_rate_without", np.nan)) if g is not None else "--", f(g.get("abst_rate_with", np.nan)) if g is not None else "--"]
        tag = " (Qwen)" if model_of(pol) == "qwen2.5-7b-it" else ""
        L.append(f"{NAME[pol]}{tag} & {f(o.abst_f1_without)} & {f(o.abst_f1_with)} & {fci(o.d_abst_f1_lo, o.d_abst_f1_hi)} & "
                 f"{f(o.calls_unans_without)} & {f(o.calls_unans_with)} & {f(o.acc_ans_without)} & {f(o.acc_ans_with)} & " + " & ".join(gcell) + " \\\\")
        if pol == "prompted_searchr1":
            L.append("\\midrule")
    t = ["\\begin{table}[tbp]", "\\centering\\small",
         "\\caption{E5 rerun as a balanced 2$\\times$2 (G1): every policy run with and without the instruction to answer ``I don't know'' "
         "(OverSearchQA, 1{,}188 questions, about half unanswerable; NQ and PopQA with every gold-containing passage removed, 300 each; "
         "E5 retriever, Wikipedia-2018, greedy decoding). w/o = without the instruction, w/ = with it. Abst-F1 is computed on the unanswerable half; "
         "$\\Delta$ is the paired 95\\% bootstrap interval (10{,}000 resamples) for w/ minus w/o. Calls are search calls per unanswerable question; "
         "Acc is accuracy on the answerable half. Abst, g.r.: share of answers that abstain on gold-removed questions. "
         "The readers' methods use Qwen2.5-7B-Instruct; the four RL agents use their own checkpoints.}",
         "\\label{tab:e5-2x2}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrrrrrrr}", "\\toprule",
         " & \\multicolumn{3}{c}{Abst-F1 (OverSearchQA)} & \\multicolumn{2}{c}{Calls (unans.)} & \\multicolumn{2}{c}{Acc (ans.)} & "
         "\\multicolumn{2}{c}{Abst, NQ g.r.} & \\multicolumn{2}{c}{Abst, PopQA g.r.} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}",
         "Method & w/o & w/ & $\\Delta$ 95\\% CI & w/o & w/ & w/o & w/ & w/o & w/ & w/o & w/ \\\\", "\\midrule"] + L + \
        ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    write(os.path.join(tab, "e5_abst2x2.tex"), "\n".join(t))
    return df


# ----------------------------------------------------------------------------------------- G4 / E6
def e6(runs, e6sum, out, tab):
    rng = np.random.default_rng(SEED)
    S = pd.read_csv(e6sum); osr = S.groupby("model").e2_over_search.first(); cpq = S.groupby("model").e1_calls_per_q.first()
    rows = []
    for d in sorted(glob.glob(os.path.join(runs, "*"))):
        m = os.path.basename(d); w = jl(os.path.join(d, "when2call.jsonl")); b = jl(os.path.join(d, "bfcl_irrelevance.jsonl"))
        if not w:
            continue
        y = np.array([r["should_call"] for r in w]); c = np.array([r["called"] for r in w])
        pn = np.array([r["p_need"] for r in w], float); vc = 1 - np.array([r["verbal_conf_no_tool"] for r in w], float)

        def mets(y, c):
            tpr = c[y].mean(); tnr = (~c[~y]).mean()
            f1p = 2 * (c & y).sum() / max(c.sum() + y.sum(), 1); f1n = 2 * (~c & ~y).sum() / max((~c).sum() + (~y).sum(), 1)
            return (tpr + tnr) / 2, (f1p + f1n) / 2, f1p
        bal, mf1, cf1 = mets(y, c)
        I = boot_idx(len(w), rng)
        bb = np.array([mets(y[i], c[i])[0] for i in I[:B]]); ap = np.array([auroc(pn[i], y[i]) for i in I[:2000]])
        rows.append(dict(model=m, n=len(w), call_rate=c.mean(), over_call=c[~y].mean(), under_call=(~c[y]).mean(), dec_acc=(c == y).mean(),
                         bal_acc=bal, bal_lo=ci(bb)[0], bal_hi=ci(bb)[1], macro_f1=mf1, call_f1=cf1,
                         bfcl_over_call=np.mean([r["called"] for r in b]) if b else np.nan, n_bfcl=len(b) if b else 0,
                         auroc_p_need=auroc(pn, y), auroc_lo=ci(ap)[0], auroc_hi=ci(ap)[1], auroc_inv_verbal=auroc(vc, y),
                         e2_osr=osr.get(m, np.nan), e1_calls_per_q=cpq.get(m, np.nan)))
    df = pd.DataFrame(rows).sort_values("call_rate"); df.to_csv(os.path.join(out, "e6_exact.csv"), index=False)

    def exact_perm(x, y):  # exact two-sided permutation p for Spearman rho, all n! orderings
        x, y = rankdata(x), rankdata(y); r0 = abs(np.corrcoef(x, y)[0, 1]); n = 0; k = 0
        for p in itertools.permutations(y):
            k += 1; n += abs(np.corrcoef(x, p)[0, 1]) >= r0 - 1e-12
        return n / k
    tests = {}
    for xn, yn in [("e2_osr", "over_call"), ("e1_calls_per_q", "over_call"), ("e1_calls_per_q", "bfcl_over_call")]:
        rho = spearmanr(df[xn], df[yn]).statistic; tests[f"{xn}~{yn}"] = dict(rho=float(rho), p_exact=exact_perm(df[xn].values, df[yn].values))
    json.dump(tests, open(os.path.join(out, "e6_spearman.json"), "w"), indent=1)
    L = [f"{MODEL[r.model]} & {f(r.call_rate)} & {f(r.over_call)} & {f(r.under_call)} & {f(r.dec_acc)} & {f(r.bal_acc)} {fci(r.bal_lo, r.bal_hi)} & "
         f"{f(r.macro_f1)} & {f(r.call_f1)} & {f(r.bfcl_over_call)} & {f(r.auroc_p_need)} {fci(r.auroc_lo, r.auroc_hi)} & {f(r.auroc_inv_verbal)} & {f(r.e2_osr, 3)} \\\\"
         for r in df.itertuples()]
    t1 = tests["e2_osr~over_call"]; t2 = tests["e1_calls_per_q~over_call"]
    t = ["\\begin{table}[tbp]", "\\centering\\scriptsize",
         "\\caption{E6 (exploratory, rerun with every per-request record kept, G4): transfer to tool calling. When2Call (1{,}000 requests; a call is correct for 36\\%) "
         "and BFCL v4 irrelevance (240). Trivial baselines: never calling has decision accuracy 0.64 and balanced accuracy 0.50; always calling 0.36 and 0.50. "
         "Brackets: 95\\% bootstrap intervals (10{,}000 resamples for balanced accuracy, 2{,}000 for AUROC). AUROC counts ties as one half. "
         f"E2 OSR as in Table~\\ref{{tab:e1-main}} (prompted agent for the two readers). Spearman $\\rho$ between E2 OSR and When2Call over-calling: {t1['rho']:.2f} "
         f"(exact permutation $p$ = {t1['p_exact']:.2f}); between E1 calls/question and over-calling: {t2['rho']:.2f} ($p$ = {t2['p_exact']:.2f}); $n = 9$.}}",
         "\\label{tab:e6}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lrrrrlrrrlrr}", "\\toprule",
         "Model & Call rate & Over-call & Under-call & Dec.\\ acc & Bal.\\ acc [95\\% CI] & Macro-F1 & Call F1 & BFCL over-call & AUROC $P$(need) [95\\% CI] & AUROC verbal & E2 OSR \\\\",
         "\\midrule"] + L + ["\\bottomrule", "\\end{tabular}", "}", "\\end{table}", ""]
    write(os.path.join(tab, "e6_tools.tex"), "\n".join(t))
    return df, tests


# ----------------------------------------------------------------------------------------- G3
def g3(runs, labels, out, tab):
    def cell(fr):
        return np.where(fr >= 0.75, "K", np.where(fr <= 0.25, "U", "A"))

    def kappa(a, b):
        po = np.mean(a == b); pe = sum(np.mean(a == c) * np.mean(b == c) for c in "KAU"); return (po - pe) / (1 - pe)
    rows = []
    for m in ("qwen2.5-7b-it", "llama3.1-8b-it"):
        for ds in DS6:
            o = {r["id"]: r for r in jl(os.path.join(labels, m, ds + ".jsonl"))}
            nw = {T: {r["id"]: r for r in (jl(os.path.join(runs, f"labels_m16_T{T}", m, ds + ".jsonl")) or [])} for T in ("0.7", "1.0")}
            ids = [i for i in o if all(i in nw[T] for T in nw)]
            c8 = cell(np.array([o[i]["n_correct"] / o[i]["n"] for i in ids]))
            r = dict(model=m, dataset=ds, n=len(ids), K8=(c8 == "K").sum(), A8=(c8 == "A").sum(), U8=(c8 == "U").sum())
            cT = {}
            for T in ("0.7", "1.0"):
                corr = np.array([nw[T][i]["correct"] for i in ids], float); assert corr.shape[1] == 16
                cT[T] = cell(corr.mean(1))
                r.update({f"K16_T{T}": (cT[T] == "K").sum(), f"A16_T{T}": (cT[T] == "A").sum(), f"U16_T{T}": (cT[T] == "U").sum(),
                          f"agree_T{T}": np.mean(cT[T] == c8), f"kappa_m8_vs_m16_T{T}": kappa(cT[T], c8),
                          f"kappa_splithalf_T{T}": kappa(cell(corr[:, :8].mean(1)), cell(corr[:, 8:].mean(1)))})
            r["kappa_T07_vs_T10"] = kappa(cT["0.7"], cT["1.0"])
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "g3_label_stability.csv"), index=False)
    s = df.groupby("model", sort=False).agg({**{k: "sum" for k in ["n", "K8", "A8", "U8", "K16_T1.0", "A16_T1.0", "U16_T1.0", "K16_T0.7", "A16_T0.7", "U16_T0.7"]},
                                            **{k: ["mean", "min", "max"] for k in ["kappa_m8_vs_m16_T1.0", "kappa_m8_vs_m16_T0.7", "kappa_splithalf_T1.0", "kappa_splithalf_T0.7", "kappa_T07_vs_T10", "agree_T1.0"]}})
    s.columns = ["_".join(c) if c[1] not in ("sum",) else c[0] for c in s.columns]
    s.to_csv(os.path.join(out, "g3_label_stability_pooled.csv"))
    L = []
    for m, r in s.iterrows():
        k = lambda c: int(r[c])
        L.append(f"{MODEL[m]} & {k('K8')}/{k('A8')}/{k('U8')} & {k('K16_T1.0')}/{k('A16_T1.0')}/{k('U16_T1.0')} & {k('K16_T0.7')}/{k('A16_T0.7')}/{k('U16_T0.7')} & "
                 f"{f(r['agree_T1.0_mean'])} & {f(r['kappa_m8_vs_m16_T1.0_mean'])} ({f(r['kappa_m8_vs_m16_T1.0_min'])}--{f(r['kappa_m8_vs_m16_T1.0_max'])}) & "
                 f"{f(r['kappa_m8_vs_m16_T0.7_mean'])} & {f(r['kappa_splithalf_T1.0_mean'])} & {f(r['kappa_T07_vs_T10_mean'])} \\\\")
    t = ["\\begin{table}[tbp]", "\\centering\\small",
         "\\caption{Label stability (G3). The paper's labels use $m{=}8$ closed-book samples at $T{=}1$; the same 6$\\times$500 questions were relabelled with "
         "$m{=}16$ samples at $T{=}1.0$ and $T{=}0.7$, using the same cut-offs as shares (\\Known{} $\\geq 0.75$, unknown $\\leq 0.25$). "
         "$|K|/|A|/|U|$ are summed over the six datasets; agreement and Cohen's $\\kappa$ (three classes) are averaged over datasets (range in brackets). "
         "Split-half: $\\kappa$ between the first and last 8 of the 16 samples at $T{=}1$, i.e.\\ two independent $m{=}8$ labellings.}",
         "\\label{tab:label-stability}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         "Reader & $m{=}8$, $T{=}1$ & $m{=}16$, $T{=}1$ & $m{=}16$, $T{=}0.7$ & Agree ($T{=}1$) & $\\kappa$ $m8$ vs $m16$, $T{=}1$ & $\\kappa$, $T{=}0.7$ & $\\kappa$ split-half & $\\kappa$ $T0.7$ vs $T1$ \\\\",
         "\\midrule"] + L + ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    write(os.path.join(tab, "label_stability.tex"), "\n".join(t))
    return df, s


# ----------------------------------------------------------------------------------------- G5
def g5(summary, out, tab):
    d = pd.read_csv(summary); d["searched_K"] = d.OSR * d.K; d["searched_none_U"] = d.USR * d.U
    s = d.groupby(["agent", "labels"]).agg(K=("K", "sum"), A=("A", "sum"), U=("U", "sum"), sK=("searched_K", "sum"),
                                           sU=("searched_none_U", "sum"), cb=("cb_greedy_acc", "mean")).reset_index()
    s["OSR_pooled"] = s.sK / s.K; s["USR_pooled"] = s.sU / s.U   # pooled over the six datasets (some have |K| < 15)
    s.to_csv(os.path.join(out, "g5_agent_relabel_pooled.csv"), index=False)
    L = []
    for a in ["searchr1-7b", "r1searcher-7b", "research-7b", "asearcher-7b", "stepsearch-7b", "zerosearch-7b", "hiprag-7b"]:
        g = s[(s.agent == a) & (s.labels == "generic")].iloc[0]; n = s[(s.agent == a) & (s.labels == "native")].iloc[0]
        L.append(f"{MODEL[a]} & {g.K}/{g.A}/{g.U} & {n.K}/{n.A}/{n.U} & {f(g.cb)} & {f(n.cb)} & {f(g.OSR_pooled, 3)} & {f(n.OSR_pooled, 3)} \\\\")
    t = ["\\begin{table}[tbp]", "\\centering\\small",
         "\\caption{Agent labels in each agent's own trained format (G5). Original: closed-book labels from each checkpoint with the generic reader prompt. "
         "Native: the same checkpoint prompted with its own agent template, a short thought that it will answer from its own knowledge and an opening "
         "\\texttt{<answer>} tag (8 samples at $T{=}1$, cover match, \\Known{} if $\\geq$6/8, unknown if $\\leq$2/8). $|K|/|A|/|U|$ summed over six datasets "
         "(3{,}000 questions); Greedy acc is the closed-book greedy accuracy (mean over datasets); OSR is the share of \\Known{} questions on which the agent "
         "searched in its E1 run, pooled over the six datasets.}",
         "\\label{tab:agent-relabel}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{$|K|/|A|/|U|$} & \\multicolumn{2}{c}{Greedy acc} & \\multicolumn{2}{c}{OSR} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Agent & Original & Native & Original & Native & Original & Native \\\\", "\\midrule"] + L + \
        ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    write(os.path.join(tab, "agent_relabel.tex"), "\n".join(t))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("g1", "e6", "g3", "g5", "labels", "e6-summary", "out", "tables"):
        ap.add_argument("--" + k, required=k in ("out", "tables"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.tables, exist_ok=True)
    if a.g1:
        g1(a.g1, a.out, a.tables)
    if a.e6:
        e6(a.e6, a.e6_summary, a.out, a.tables)
    if a.g3:
        g3(a.g3, a.labels, a.out, a.tables)
    if a.g5:
        g5(a.g5, a.out, a.tables)
