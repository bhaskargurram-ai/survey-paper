"""Write every data table of the v4 manuscript from revision_outputs/ (no hand-typed numbers).
Usage: python make_tables_v4.py OUTPUTS_DIR TABLE_DIR"""
import json
import os
import sys

import numpy as np
import pandas as pd

OUT, TAB = sys.argv[1:3]
os.makedirs(TAB, exist_ok=True)
M = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
RM = pd.read_csv(os.path.join(OUT, "s3_random_matched_10seeds.csv"))
T = pd.read_csv(os.path.join(OUT, "s3_tost_accuracy_vs_matched_random.csv"))
AU = pd.read_csv(os.path.join(OUT, "s3_frontier_auc.csv"))
C = pd.read_csv(os.path.join(OUT, "s4_calibration_metrics.csv"))
P = pd.read_csv(os.path.join(OUT, "s1_partition_kfh.csv"))
S = pd.read_csv(os.path.join(OUT, "s1_label_sensitivity.csv"))
D = pd.read_csv(os.path.join(OUT, "s1_remark1_decomposition.csv"))
SW = pd.read_csv(os.path.join(OUT, "s5_lambda_mu_sweep.csv"))
L = pd.read_csv(os.path.join(OUT, "s6_answer_length_match.csv"))
PD = pd.read_csv(os.path.join(OUT, "s6_per_dataset.csv"))
ST = pd.read_csv(os.path.join(OUT, "s6_subsample_stability.csv"))
E3 = pd.read_csv(os.path.join(OUT, "s7_e3_stratified_kfh.csv"))
E6 = pd.read_csv(os.path.join(OUT, "s8_e6_derived_metrics.csv"))
E6S = json.load(open(os.path.join(OUT, "s8_e6_exact_stats.json")))["spearman"]
E4 = pd.read_csv(os.path.join(OUT, "e4_budget_with_ci.csv"))
H = json.load(open(os.path.join(OUT, "headline_numbers.json")))
LGS = pd.read_csv(os.path.join(OUT, "s2_learned_gates_summary.csv"))
LGL = pd.read_csv(os.path.join(OUT, "s2_learned_gates_lodo.csv"))
FT = pd.read_csv(os.path.join(OUT, "s2_learned_gates_fold_thresholds.csv"))
LH = pd.read_csv(os.path.join(OUT, "s3_learned_superiority_holm.csv"))

f2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
f3 = lambda x: "--" if pd.isna(x) else f"{x:.3f}"


def pfmt(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table(name, colspec, header, rows, caption, label, notes="", size="\\small", resize=True, star=False, pos="tbp"):
    env = "table*" if star else "table"
    s = [f"\\begin{{{env}}}[{pos}]", "\\centering" + size, f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    body = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    body += [r if r.startswith("\\") else r + " \\\\" for r in rows]
    body += ["\\bottomrule", "\\end{tabular}"]
    s += (["\\resizebox{\\linewidth}{!}{%"] + body + ["}"]) if resize else body
    if notes:
        s.append(f"\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\footnotesize {notes}}}")
    s.append(f"\\end{{{env}}}")
    open(os.path.join(TAB, name), "w").write("\n".join(s) + "\n")


NAMES = {"closed_book": "Closed book", "single_rag": "Always retrieve (1 call)", "ircot": "IRCoT", "flare@0.5": "FLARE",
         "dragin_lite@1.0": "DRAGIN-lite", "prompted_searchr1": "Prompted agent", "adaptive_rag(router)": "Adaptive-RAG router",
         "gate:random": "Random gate (cross-fitted constant rate)", "gate:verbal_conf": "Verbal-confidence gate",
         "gate:mean_logprob": "Mean-logprob gate", "gate:consistency": "Self-consistency gate", "gate:probe": "Probe gate",
         "learned:g:hgb:D": "Learned gate: gain, GBT, D$^{\\ddagger}$", "learned:n:lr:D": "Learned gate: necessity, LR, D",
         "gate:oracle": "Oracle gate [privileged ceiling]", "gate:min_prob": "Min-prob gate", "gate:neg_entropy": "Entropy gate",
         "gate:no_need": "``Need search?'' gate"}
AGENT = {"searchr1": "Search-R1", "r1searcher": "R1-Searcher", "research": "ReSearch", "asearcher": "ASearcher",
         "stepsearch": "StepSearch", "zerosearch": "ZeroSearch", "hiprag": "HiPRAG$^\\dagger$", "selfrag": "Self-RAG$^\\dagger$"}
BACK = {"searchr1": "Q2.5-7B base", "r1searcher": "Q2.5-7B base", "research": "Q2.5-7B-It", "asearcher": "7B (not stated)",
        "stepsearch": "Q2.5-7B base", "zerosearch": "Q2.5-7B", "hiprag": "Q2.5-7B-It", "selfrag": "Llama-2-7B"}


def main_row(model, pol, name=None, back=""):
    r = M[(M.model == model) & (M.policy == pol)].iloc[0]
    return (f"{name or NAMES[pol]} & {back} & {f2(r.single)} & {f2(r.multi)} & {f3(r.acc)} [{f2(r.acc_lo)}, {f2(r.acc_hi)}] & "
            f"{f3(r.em)} [{f2(r.em_lo)}, {f2(r.em_hi)}] & {r.words_mean:.1f} & {r.calls:.2f} & {r.tokens_per_correct / 1000:.1f} & "
            f"{f2(r.osr)} & {f2(r.usr)} & {f2(r.rh)}")


def rnd_row(model, target, back):
    r = RM[(RM.model == model) & (RM.matched_to == target)].iloc[0]
    return (f"Random gate, 10 seeds (rate of {NAMES[target].split(':')[0].replace('$^{\\ddagger}$', '')}) & {back} & "
            f"{r.single_mean:.2f} & {r.multi_mean:.2f} & {r.acc_mean:.3f} $\\pm$ {r.acc_sd:.3f} (SD) & {r.em_mean:.3f} $\\pm$ {r.em_sd:.3f} & -- & "
            f"{r.rate:.2f} & -- & -- & -- & --")


# ------------------------------------------------------------------ tab:e1-main
rows = []
for model, nm, back, key in [("qwen2.5-7b-it", "Qwen2.5-7B-It", "Q2.5-7B-It", "qwen"), ("llama3.1-8b-it", "Llama-3.1-8B-It", "L3.1-8B-It", "llama")]:
    h = H[key]
    rows.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{Reader: {nm}}} \\quad HR($\\theta$) = {h['HR_theta_macro']:.2f} "
                f"[{h['HR_theta_macro_ci'][0]:.2f}, {h['HR_theta_macro_ci'][1]:.2f}]; $P[\\Known]$ = {h['p_K']:.2f}, $P[\\Fixable]$ = {h['p_F']:.2f}, "
                f"$P[\\Hopeless]$ = {h['p_H']:.2f}, ambiguous = {h['p_A']:.2f}}} \\\\")
    for pol in ["closed_book", "single_rag", "ircot", "flare@0.5", "dragin_lite@1.0", "prompted_searchr1", "adaptive_rag(router)"]:
        rows.append(main_row(model, pol, back=back))
    rows.append(rnd_row(model, "gate:mean_logprob", back))
    for pol in ["gate:verbal_conf", "gate:mean_logprob", "gate:consistency", "gate:probe", "learned:g:hgb:D", "learned:n:lr:D", "gate:oracle"]:
        rows.append(main_row(model, pol, back=back))
    if key == "qwen":
        rows.append("\\midrule")
        rows.append("\\multicolumn{12}{l}{\\emph{Released RL search agents, Qwen2.5-7B family (same backbone family as the reader above; own checkpoint and labels)}} \\\\")
        AG = H["agents"]
        order = sorted([m for m in AG if m not in ("selfrag-7b",)], key=lambda m: -AG[m]["acc"])
        for m in order:
            meth = m.replace("-7b", "")
            rows.append(main_row(m, meth, AGENT[meth], BACK[meth]) if ((M.model == m) & (M.policy == meth)).any() else None)
        rows.append("\\midrule")
F2 = pd.read_pickle(os.path.join(OUT, "frames", "e1_policy_frames.pkl"))
sys.path.insert(0, os.path.dirname(__file__))
from searchcal_lib import point_metrics, ci, macro_rate_boot, strat_weights  # noqa


def agent_row(m, meth):
    g = F2[(F2.model == m) & (F2.policy == meth)].sort_values(["dataset", "id"])
    r = point_metrics(g)
    W = strat_weights(g.dataset.values, 10000, seed=3).astype(np.float32)
    one = np.ones(len(g))
    a = ci(macro_rate_boot(W, g.dataset.values, g.acc.values.astype(float), one))
    e = ci(macro_rate_boot(W, g.dataset.values, g.em.values.astype(float), one))
    return (f"{AGENT[meth]} & {BACK[meth]} & {f2(r['single'])} & {f2(r['multi'])} & {f3(r['acc'])} [{f2(a[0])}, {f2(a[1])}] & "
            f"{f3(r['em'])} [{f2(e[0])}, {f2(e[1])}] & {r['words_mean']:.1f} & {r['calls']:.2f} & {r['tokens_per_correct'] / 1000:.1f} & "
            f"{f2(r['osr'])} & {f2(r['usr'])} & {f2(r['rh'])}")


rows2 = []
for r in rows:
    if r is None:
        continue
    rows2.append(r)
# agent rows were None above (agents are not in s3 main metrics); rebuild them here
AG = H["agents"]
i = rows2.index("\\multicolumn{12}{l}{\\emph{Released RL search agents, Qwen2.5-7B family (same backbone family as the reader above; own checkpoint and labels)}} \\\\")
order = sorted([m for m in AG if m != "selfrag-7b"], key=lambda m: -AG[m]["acc"])
rows2[i + 1:i + 1] = [agent_row(m, m.replace("-7b", "")) for m in order]
rows2.append("\\midrule")
rows2.append("\\multicolumn{12}{l}{\\emph{Different backbone (not comparable to either reader block)}} \\\\")
rows2.append(agent_row("selfrag-7b", "selfrag"))
table("e1_main.tex", "llrrrrrrrrrr",
      "Method & Backbone & Single & Multi & Acc [95\\% CI] & EM [95\\% CI] & Len & Calls & Tok/Corr & OSR & USR & RH($\\pi$)",
      rows2,
      "E1/E2 on six QA datasets (500 questions each; E5-base-v2 over Wikipedia-2018; greedy decoding). Single/Multi: cover-match accuracy on "
      "NQ, TriviaQA, PopQA and on HotpotQA, 2Wiki, MuSiQue; Acc/EM: macro-average over the six datasets with 95\\% stratified bootstrap "
      "intervals (10{,}000 resamples); Len: mean answer length in words; Calls: search calls per question; Tok/Corr: prompt plus generated tokens "
      "per correct answer, in thousands. OSR, USR and RH($\\pi$) follow Definition~\\ref{def:failures} with each row's own labels (ambiguous "
      "questions excluded from OSR and USR denominators). HR($\\theta$) is a property of the reader and is printed in the reader header. The "
      "oracle gate uses the privileged greedy closed-book correctness and is an upper-bound reference, not an attainable method.",
      "tab:e1-main",
      "$^\\ddagger$Pre-specified realisable gate (decision-time draft features D, gain target $g$, gradient-boosted trees, nested 5$\\times$5 "
      "cross-validation, \\S\\ref{sec:learned}). The 10-seed random gate retrieves on uniformly chosen questions at the mean-logprob gate's "
      "per-dataset call rate. Backbone: Q2.5 = Qwen2.5, L3.1 = Llama-3.1; agents keep their released initialisation. "
      "$^\\dagger$HiPRAG and Self-RAG answer in long sentences (44.5 and 11.2 words), so their EM (0.00 and 0.12) understates them; in the LLM-judge audit "
      "(\\S\\ref{sec:audit}) 26 of 29 and 25 of 27 of their decided cover-match-only answers are correct.",
      size="\\scriptsize", pos="p")

# ------------------------------------------------------------------ tab:kfh
rows = []
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    for ds in ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique", "ALL"]:
        r = P[(P.model == model) & (P.dataset == ds)].iloc[0]
        rows.append(f"{nm if ds == 'nq' else ''} & {'all six' if ds == 'ALL' else ds} & {r.p_K:.3f} & {r.p_A:.3f} & {r.F / r.n:.3f} & {r.H / r.n:.3f} & "
                    f"{int(r.K_minus)} / {int(r.K)} & {r.HR_theta:.2f}")
    rows.append("\\midrule")
for m in ["searchr1-7b", "r1searcher-7b", "research-7b", "asearcher-7b", "stepsearch-7b", "zerosearch-7b", "hiprag-7b", "selfrag-7b"]:
    r = P[(P.model == m) & (P.dataset == "ALL")].iloc[0]
    rows.append(f"{AGENT[m.replace('-7b', '')]} & all six & {r.p_K:.3f} & {r.p_A:.3f} & \\multicolumn{{2}}{{c}}{{U = {r.p_U:.3f}}} & -- & --")
sens = []
for v in ["K>=3, A as known", "K>=4 (majority), rest unknown", "K>=5, rest unknown", "K>=6, A excluded (protocol)", "K>=6, A as unknown", "K>=7, rest unknown", "K>=8 (unanimous), rest unknown"]:
    line = [v.replace(">=", "$\\geq$")]
    for model in ["qwen2.5-7b-it", "llama3.1-8b-it"]:
        c = S[(S.variant == v) & (S.model == model) & (S.policy == "__config__")].iloc[0]
        osr = S[(S.variant == v) & (S.model == model) & (S.policy == "gate:mean_logprob")].iloc[0]
        rh = S[(S.variant == v) & (S.model == model) & (S.policy == "single_rag")].iloc[0]
        line += [f"{c.p_K:.3f}", f"{c.HR_theta:.2f}", f"{rh.RH:.2f}", f"{osr.OSR:.2f}", f"{osr.USR:.2f}", f"{c.oracle_label_acc:.3f}"]
    sens.append(" & ".join(line))
table("kfh.tex", "llrrrrrr", "Reader & Dataset & $P[\\Known]$ & ambiguous & $P[\\Fixable]$ & $P[\\Hopeless]$ & $|\\Known^-|/|\\Known|$ & HR($\\theta$)", rows,
      "Necessity partition under the executed protocol (8 closed-book samples at $T{=}1$; \\Known{} if $\\geq$6/8 correct, unknown if $\\leq$2/8, "
      "ambiguous if 3--5/8; $a_1$ = greedy single-call RAG correctness). Agents have no single-call run on their own checkpoint, so only "
      "\\Known, ambiguous and unknown (U) are defined for them. The last row of each reader pools the six datasets (HR($\\theta$) pooled); "
      "Table~\\ref{tab:e1-main} reports the macro average over datasets.", "tab:kfh", size="\\small")
table("kfh_sensitivity.tex", "lrrrrrrrrrrrr",
      "& \\multicolumn{6}{c}{Qwen2.5-7B-It} & \\multicolumn{6}{c}{Llama-3.1-8B-It} \\\\ \\cmidrule(lr){2-7}\\cmidrule(lr){8-13} "
      "Labelling variant & $P[\\Known]$ & HR($\\theta$) & RH$_\\text{always}$ & OSR$_\\text{gate}$ & USR$_\\text{gate}$ & Oracle & "
      "$P[\\Known]$ & HR($\\theta$) & RH$_\\text{always}$ & OSR$_\\text{gate}$ & USR$_\\text{gate}$ & Oracle", sens,
      "Label-threshold sensitivity (macro over six datasets). Variants change the number of correct samples (of 8) required for \\Known{} and "
      "how ambiguous questions are treated. RH$_\\text{always}$: realised harm of always-retrieve; OSR/USR$_\\text{gate}$: the mean-logprob gate; "
      "Oracle: accuracy of the privileged gate that skips retrieval exactly on \\Known{}.", "tab:kfh-sens", size="\\scriptsize")

# ------------------------------------------------------------------ tab:calibration
rows = []
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    rows.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{{nm}}} (base rate of $n(x)$ = {C[(C.model == model) & (C.target == 'n(x)=1[not K]')].base_rate.iloc[0]:.3f}; "
                f"of $g^{{+}}(x)$ = {C[(C.model == model) & C.target.str.startswith('gain')].base_rate.iloc[0]:.3f})}} \\\\")
    for sname, gname, nice in [("verbal_conf", "gate:verbal_conf", "Verbal confidence"), ("p_need", "gate:no_need", "``Need search?'' P(yes)"),
                               ("mean_logprob", "gate:mean_logprob", "Mean log-prob"), ("min_prob", "gate:min_prob", "Min token prob"),
                               ("neg_entropy", "gate:neg_entropy", "Entropy"), ("consistency", "gate:consistency", "Self-consistency"),
                               ("probe", "gate:probe", "Hidden-state probe"), ("learned:g:hgb:D", "learned:g:hgb:D", "Learned (gain, GBT, D)$^\\ddagger$"),
                               ("learned:n:lr:D", "learned:n:lr:D", "Learned (necessity, LR, D)")]:
        cn = C[(C.model == model) & (C.target == "n(x)=1[not K]") & (C.score == sname)].iloc[0]
        cg = C[(C.model == model) & C.target.str.startswith("gain") & (C.score == sname)].iloc[0]
        t = T[(T.model == model) & (T.gate == gname) & (T.delta == 0.02)].iloc[0]
        a3 = AU[(AU.model == model) & (AU.policy == gname) & (AU.cmax == 3.0)].iloc[0]
        a1 = AU[(AU.model == model) & (AU.policy == gname) & (AU.cmax == 1.0)].iloc[0]
        padj = t.p_tost_holm_primary if gname.startswith("gate:") else np.nan
        raw = f"{cn.ece_uniform10_raw:.2f}" if not pd.isna(cn.ece_uniform10_raw) else "--"
        rows.append(f"{nice} & {cn.auroc:.2f} & {cn.auprc:.2f} & {raw} & {cn.brier_isotonic:.3f} & {cn.ece_uniform10_isotonic:.3f} & {cg.auroc:.2f} & "
                    f"{100 * t['diff']:+.1f} [{100 * t.ci90_lo:+.1f}, {100 * t.ci90_hi:+.1f}] & {pfmt(t.p_tost)} & {pfmt(padj)} & {a3.diff_vs_random:+.3f} / {a1.diff_vs_random:+.3f}")
table("calibration.tex", "lrrrrrrrrrr",
      "Signal & \\multicolumn{2}{c}{$n(x)$: AUROC / AUPRC} & ECE raw & Brier iso & ECE iso & $g^{+}$ AUROC & $\\Delta$Acc vs random [90\\% CI] & $p_\\text{TOST}$ & Holm & $\\Delta$AUC ($c_{\\max}$ 3 / 1)",
      rows,
      "Calibration and equivalence of decision signals (pooled 3{,}000 questions per reader). $n(x)=\\1[x\\notin\\Known]$; $g^{+}(x)=\\1[a_1>a_0]$ "
      "(retrieval turns a wrong greedy closed-book answer into a correct one). ECE uses 10 uniform bins; raw ECE only for signals that are "
      "probabilities (--: entropy and gain scores are not); `iso' = isotonic recalibration fitted inside 5-fold cross-validation (Platt and "
      "equal-mass ECE in the released CSV). $\\Delta$Acc: accuracy minus the expected accuracy of a random gate with the same per-dataset "
      "call rate, in points; $p_\\text{TOST}$ tests equivalence within $\\pm$2 points; Holm adjusts across the 14 uncertainty-gate comparisons. "
      "$\\Delta$AUC: frontier AUC minus the random gate's expected line.", "tab:calibration",
      "$^\\ddagger$Pre-specified. Learned gates are not in the Holm family for equivalence; their superiority tests are Holm-adjusted across "
      "all 24 learned configurations in \\S\\ref{sec:learned}.", size="\\scriptsize")

# ------------------------------------------------------------------ tab:decomposition
rows = []
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    rows.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for pol in ["closed_book", "single_rag", "ircot", "prompted_searchr1", "gate:random", "gate:mean_logprob", "learned:g:hgb:D", "gate:oracle"]:
        if pol.startswith("learned"):
            continue
        r = D[(D.model == model) & (D.policy == pol)].iloc[0]
        eps = r.T_K_unsearched_wrong + r.T_F_lucky_no_search + r.T_H + r.T_A
        rows.append(f"{NAMES[pol]} & {r.acc:.4f} & {r.T_K:.4f} & {r.T_F:.4f} & {r.T_K_unsearched_wrong:+.4f} & {r.T_F_lucky_no_search:.4f} & "
                    f"{r.T_H:.4f} & {r.T_A:.4f} & {eps:+.4f} & {r.max_abs_identity_error_per_dataset:.0e}")
rows.append("\\midrule")
rows.append("\\multicolumn{10}{l}{\\emph{Agents (own checkpoint; no single-call run, so $\\Fixable$ and $\\Hopeless$ merge into U; column $T_\\Fixable$ shows $T_U$)}} \\\\")
for m in ["searchr1-7b", "research-7b", "stepsearch-7b", "hiprag-7b"]:
    meth = m.replace("-7b", "")
    r = D[(D.model == m) & (D.policy == meth)].iloc[0]
    eps = r.T_K_unsearched_wrong + r.T_A
    rows.append(f"{AGENT[meth]} & {r.acc:.4f} & {r.T_K:.4f} & {r.T_U:.4f} & {r.T_K_unsearched_wrong:+.4f} & -- & -- & {r.T_A:.4f} & {eps:+.4f} & {r.max_abs_identity_error_per_dataset:.0e}")
table("decomposition.tex", "lrrrrrrrrr",
      "Policy & Acc & $P[\\Known](1{-}\\mathrm{RH})$ & $P[\\Fixable]P[S|\\Fixable]\\bar p_1^{\\Fixable}$ & $-P[\\Known,S{=}0,\\text{wrong}]$ & $P[\\Fixable,S{=}0,\\text{corr.}]$ & $P[\\Hopeless,\\text{corr.}]$ & $P[A,\\text{corr.}]$ & $\\epsilon$ & max err.",
      rows,
      "Exact accuracy decomposition of Remark~\\ref{rem:decomp} (macro over six datasets). The terms sum to Acc on every dataset; `max err.' is "
      "the largest absolute difference between the sum and Acc over the six datasets (floating-point). $\\epsilon$ is the sum of the four "
      "remainder columns.", "tab:decomposition", size="\\scriptsize")

# ------------------------------------------------------------------ tab:lambda_mu
LAMS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
rows = []
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    rows.append(f"\\multicolumn{{{len(LAMS) + 2}}}{{l}}{{\\emph{{{nm}}}, $\\mu = 0$: mean $U_{{\\lambda,0}}$ (call rate)}} \\\\")
    for pol, nice in [("closed_book", "Closed book"), ("single_rag", "Always retrieve"), ("random (expected, cross-fitted rate)", "Random gate (cross-fitted rate)"),
                      ("gate:mean_logprob", "Mean-logprob gate"), ("gate:verbal_conf", "Verbal-confidence gate"), ("gate:consistency", "Self-consistency gate"),
                      ("learned:g:hgb:D", "Learned gate$^\\ddagger$"), ("oracle (privileged)", "Prop.~1 oracle [privileged]")]:
        x = SW[(SW.model == model) & (SW.policy == pol) & (SW.mu == 0)].set_index("lam")
        cells = [f"{x.loc[l, 'U']:.3f} ({x.loc[l, 'call_rate']:.2f})" for l in LAMS]
        sd = x.loc[0.1, "tau_sd"]
        rows.append(f"{nice} & " + " & ".join(cells) + f" & {'--' if pd.isna(sd) else f'{sd:.3f}'}")
    rows.append(f"\\multicolumn{{{len(LAMS) + 2}}}{{l}}{{$\\lambda = 0.1$, varying $\\mu$ (confident-error penalty): mean $U_{{0.1,\\mu}}$}} \\\\")
    for pol, nice in [("single_rag", "Always retrieve"), ("random (expected, cross-fitted rate)", "Random gate"), ("gate:mean_logprob", "Mean-logprob gate"),
                      ("learned:g:hgb:D", "Learned gate$^\\ddagger$"), ("oracle (privileged)", "Prop.~1 oracle")]:
        x = SW[(SW.model == model) & (SW.policy == pol) & (SW.lam == 0.1)].set_index("mu")
        cells = [f"{x.loc[mu, 'U']:.3f}" for mu in [0, 0.5, 1.0, 2.0, 5.0]] + [""] * (len(LAMS) - 5)
        rows.append(f"\\quad {nice} & " + " & ".join(cells) + " & \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
table("lambda_mu.tex", "l" + "r" * (len(LAMS) + 1),
      "Policy & " + " & ".join([f"$\\lambda{{=}}{l}$" for l in LAMS]) + " & SD$_\\tau$", rows,
      "Utility sweeps. Thresholds of every gate are re-selected for each $(\\lambda,\\mu)$ by 5-fold cross-fitting on the evaluation questions "
      "(the repository's fixed folds); the learned gate re-thresholds its out-of-fold scores. SD$_\\tau$: fold-to-fold standard deviation of "
      "the implied training call rate at $\\lambda=0.1$, averaged over datasets. In the $\\mu$ rows the columns are $\\mu = 0, 0.5, 1, 2, 5$. "
      "The Prop.~1 oracle retrieves iff $(1+\\mu)(a_1-a_0)>\\lambda$ using privileged labels.", "tab:lambda-mu", size="\\scriptsize")

# ------------------------------------------------------------------ tab:per_dataset
rows = []
pols = [("qwen2.5-7b-it", "closed_book", "Qwen CB"), ("qwen2.5-7b-it", "single_rag", "Qwen always"), ("qwen2.5-7b-it", "gate:mean_logprob", "Qwen logprob gate"),
        ("qwen2.5-7b-it", "learned:g:hgb:D", "Qwen learned$^\\ddagger$"), ("qwen2.5-7b-it", "gate:oracle", "Qwen oracle"),
        ("llama3.1-8b-it", "closed_book", "Llama CB"), ("llama3.1-8b-it", "single_rag", "Llama always"), ("llama3.1-8b-it", "gate:mean_logprob", "Llama logprob gate"),
        ("llama3.1-8b-it", "learned:g:hgb:D", "Llama learned$^\\ddagger$"), ("llama3.1-8b-it", "gate:oracle", "Llama oracle")] + \
       [(m + "-7b", m, AGENT[m]) for m in ["searchr1", "r1searcher", "research", "asearcher", "stepsearch", "zerosearch", "hiprag", "selfrag"]]
DS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique"]
for model, pol, nice in pols:
    g = PD[(PD.model == model) & (PD.policy == pol)].set_index("dataset")
    cells = []
    for d in DS:
        r = g.loc[d]
        cells.append(f"{r.acc:.2f}/{r.em:.2f}/{r.calls:.1f}/{f2(r.osr)}/{f2(r.usr)}/{f2(r.rh)}")
    rows.append(f"{nice} & " + " & ".join(cells))
table("per_dataset.tex", "l" + "c" * 6, "Policy & " + " & ".join(["NQ", "TriviaQA", "PopQA", "HotpotQA", "2Wiki", "MuSiQue"]), rows,
      "Per-dataset results (500 questions each). Each cell: Acc / EM / Calls / OSR / USR / RH($\\pi$). The full per-dataset table for every "
      "method is \\texttt{revision\\_outputs/s6\\_per\\_dataset.csv}.", "tab:per-dataset", size="\\scriptsize", pos="p")

# ------------------------------------------------------------------ tab:e3_stratified
rows = []
for (model, meth), g in E3.groupby(["model", "method"], sort=False):
    nm = AGENT.get(meth) or (NAMES.get(meth, meth) + " (Qwen)")
    for rt in ["bm25", "bm25_e5rerank", "e5+deg0.5"]:
        x = g[g.retriever == rt].set_index("cell")
        order = ["K", "A", "F", "H", "ALL"] if model == "qwen2.5-7b-it" else ["K", "A", "U", None, "ALL"]
        cells = []
        for cell in order:
            if cell is None:
                cells.append("--")
                continue
            r = x.loc[cell]
            cells.append(f"{100 * r.d_acc:+.1f} [{100 * r.d_acc_lo:+.0f}, {100 * r.d_acc_hi:+.0f}]")
        dc = x.loc["ALL"]
        rows.append(f"{nm if rt == 'bm25' else ''} & {dict(bm25='BM25', bm25_e5rerank='BM25+E5', **{'e5+deg0.5': 'E5-deg'})[rt]} & " + " & ".join(cells) + f" & {dc.d_calls:+.2f}")
table("e3_stratified.tex", "llrrrrrr", "Method & Retriever & $\\Delta$Acc on \\Known & ambiguous & \\Fixable{} (agents: U) & \\Hopeless & all & $\\Delta$Calls", rows,
      "E3 stratified by necessity cell: change against the E5 run on the same questions, in accuracy points with 95\\% stratified bootstrap "
      "intervals (NQ, PopQA, HotpotQA, MuSiQue; 2{,}000 questions). Cells use each policy's own labels; \\Fixable/\\Hopeless{} use the Qwen "
      "reader's E5 single-call outcome, so by construction they favour E5 (any other retriever can only lose on \\Fixable{} and gain on "
      "\\Hopeless{}: selection, not robustness). Only the \\Known{} and ambiguous columns are free of this selection.", "tab:e3-strat", size="\\scriptsize")

# ------------------------------------------------------------------ tab:e4 with CIs
rows = []
nm4 = {"searchr1": "Search-R1", "r1searcher": "R1-Searcher", "research": "ReSearch", "stepsearch": "StepSearch", "hiprag": "HiPRAG$^\\dagger$",
       "prompted_searchr1": "Prompted agent (Qwen)", "ircot": "IRCoT (Qwen)"}
p = E4.pivot_table(index=["model", "method"], columns="cap", values=["acc", "acc_lo", "acc_hi", "calls"])
for (model, meth) in sorted(p.index, key=lambda k: -p.loc[k, ("acc", 4)]):
    r = p.loc[(model, meth)]
    cells = [f"{r[('acc', b)]:.2f} [{r[('acc_lo', b)]:.2f}, {r[('acc_hi', b)]:.2f}]" for b in [0, 1, 2, 4]]
    rows.append(f"{nm4[meth]} & " + " & ".join(cells) + f" & {r[('calls', 4)]:.2f} & {100 * r[('acc', 2)] / r[('acc', 4)]:.0f}\\%")
table("e4_budget.tex", "lrrrrrr", "Method & $B{=}0$ & $B{=}1$ & $B{=}2$ & $B{=}4$ & Calls@4 & Acc@2 / Acc@4", rows,
      "E4: accuracy under a hard cap $B$ on search calls (NQ, HotpotQA, MuSiQue; 500 questions each; greedy decoding, one run, so intervals "
      "reflect question sampling only: 95\\% stratified bootstrap, 10{,}000 resamples). No run exceeded its cap. The last column is computed "
      "from unrounded means.", "tab:e4", size="\\scriptsize")

# ------------------------------------------------------------------ tab:e6 exploratory
rows = []
nm6 = {"qwen2.5-7b-it": "Qwen2.5-7B-It", "llama3.1-8b-it": "Llama-3.1-8B-It", **{m + "-7b": AGENT[m] for m in AGENT}}
for r in E6.sort_values("over_call").itertuples():
    rows.append(f"{nm6[r.model]} & {r.call_rate:.2f} & {r.over_call:.2f} & {r.under_call:.2f} & {r.dec_acc:.2f} & {r.balanced_acc:.2f} & "
                f"{r.macro_f1:.2f} & {r.call_f1:.2f} & {r.bfcl_over_call:.2f} & {r.auroc_pneed:.2f} & {r.auroc_verbal:.2f} & {r.osr_exact:.3f}")
so, sc = E6S["osr_exact"], E6S["calls_exact"]
# v6: tab:e6 is now written by make_tables_gpu.py from the E6 rerun with per-request records;
# the v3 derived-rate version is kept here only as an unused tuple for reference.
_e6_v3_derived_unused = dict(name="e6_tools.tex", cols="lrrrrrrrrrrr", args=(
      "Model & Call rate & Over-call & Under-call & Dec.\\ acc & Bal.\\ acc & Macro-F1 & Call F1 & BFCL over-call & AUROC $P$(need) & AUROC verbal & E2 OSR",
      rows,
      "E6 (exploratory): transfer to tool calling. When2Call (1{,}000 requests; a call is correct for 36\\%) and BFCL v4 irrelevance (240). "
      "Trivial baselines: never calling has decision accuracy 0.64 and balanced accuracy 0.50; always calling 0.36 and 0.50. Balanced "
      "accuracy, macro-F1 and call F1 are derived from the reported rounded rates (per-request outputs are not in the release; "
      "\\S\\ref{sec:e6}). E2 OSR is recomputed exactly (prompted agent for the two readers). Spearman $\\rho$ between E2 OSR and When2Call "
      f"over-calling: {so['rho']:.2f} (exact permutation $p$ = {so['p_exact_perm_two_sided']:.2f}; $t$ approx.\\ {so['p_t_approx']:.2f}); between "
      f"calls/question and over-calling: {sc['rho']:.2f} ($p_\\text{{exact}}$ = {sc['p_exact_perm_two_sided']:.2f}); $n = 9$.", "tab:e6"), size="\\scriptsize")

# ------------------------------------------------------------------ appendix: leaderboard with tokens_per_correct and lengths
rows = []
order = [("qwen2.5-7b-it", p_) for p_ in ["closed_book", "single_rag", "ircot", "flare@0.5", "dragin_lite@1.0", "prompted_searchr1", "adaptive_rag(router)",
                                          "gate:random", "gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need",
                                          "gate:consistency", "gate:probe", "learned:g:hgb:D", "learned:n:lr:D", "gate:oracle"]]
order += [("llama3.1-8b-it", p_) for _, p_ in order]
order += [(m + "-7b", m) for m in ["searchr1", "r1searcher", "research", "asearcher", "stepsearch", "zerosearch", "hiprag", "selfrag"]]
for model, pol in order:
    r = L[(L.model == model) & (L.policy == pol)].iloc[0]
    st = ST[(ST.model == model) & (ST.policy == pol)].iloc[0]
    nm = AGENT.get(pol) or (("Qwen " if model.startswith("qwen") else "Llama ") + NAMES[pol].replace(" [privileged ceiling]", ""))
    rows.append(f"{nm} & {r.cover:.3f} & {r.em:.3f} & {r.cover_minus_em:+.3f} & {r.frac_cover1_em0:.3f} & {r.f1:.3f} & {r.words_mean:.1f} & {r.words_median:.0f} & "
                f"{r.words_p95:.0f} & {r.chars_mean:.0f} & {r.tokens_per_correct:,.0f} & {st.fold_acc_sd:.3f}")
table("e1_leaderboard.tex", "lrrrrrrrrrrr",
      "Method & Cover & EM & Cover$-$EM & cov.\\,1/EM\\,0 & Token F1 & Words mean & median & p95 & Chars & Tok/Corr & SD$_{5\\times100}$",
      rows,
      "Answer format and cost for every E1 method (macro over six datasets). cov.\\,1/EM\\,0: share of answers that cover-match but do not "
      "exactly match; Tok/Corr: prompt plus generated tokens per correct (cover-match) answer; SD$_{5\\times100}$: standard deviation of "
      "macro accuracy over five disjoint 100-question subsamples per dataset (subsample stability).", "tab:leaderboard", size="\\scriptsize", pos="p")

# ------------------------------------------------------------------ appendix: frontier AUC
rows = []
pols = ["gate:verbal_conf", "gate:mean_logprob", "gate:min_prob", "gate:neg_entropy", "gate:no_need", "gate:consistency", "gate:probe",
        "learned:g:hgb:D", "learned:n:lr:D", "learned:n:hgb:D", "gate:oracle"]
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for pol in ["random (expected line)"] + pols:
        x3 = AU[(AU.model == model) & (AU.policy == pol) & (AU.cmax == 3.0)].iloc[0]
        x1 = AU[(AU.model == model) & (AU.policy == pol) & (AU.cmax == 1.0)].iloc[0]
        nme = "Random gate (expected line)" if pol.startswith("random") else NAMES.get(pol, pol.replace("learned:n:hgb:D", "Learned gate: necessity, GBT, D"))
        rows.append(f"{nme} & {x3.auc:.3f} [{x3.lo:.3f}, {x3.hi:.3f}] & {f3(x3.get('diff_vs_random'))} & {pfmt(x3.get('tost_p_tost'))} & "
                    f"{x1.auc:.3f} [{x1.lo:.3f}, {x1.hi:.3f}] & {f3(x1.get('diff_vs_random'))} & {pfmt(x1.get('tost_p_tost'))}")
table("e1_frontier_auc.tex", "lrrrrrr",
      "Signal & AUC$_{c_{\\max}=3}$ [95\\% CI] & $\\Delta$ vs random & $p_\\text{TOST}$ & AUC$_{c_{\\max}=1}$ [95\\% CI] & $\\Delta$ vs random & $p_\\text{TOST}$",
      rows,
      "Area under the accuracy--calls frontier (macro over six datasets; 21 quantile thresholds per dataset; 10{,}000 bootstrap resamples). "
      "With $c_{\\max}=3$ two thirds of the area lies beyond one call, where single-call gates are flat, so differences shrink; "
      "$c_{\\max}=1$ isolates the region where gates act. TOST margin $\\pm$0.02 (normal approximation with bootstrap SE). The oracle has a "
      "binary score and therefore only two frontier points, which the step-function area understates: frontier AUC is not meaningful for "
      "binary-score policies.", "tab:auc", size="\\scriptsize", pos="p")

# ------------------------------------------------------------------ appendix: learned gates all configs
rows = []
for model, nm in [("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]:
    rows.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for tgt in ["g", "n"]:
        for kind in ["lr", "hgb"]:
            for fs in ["Q", "D", "DSC"]:
                pol = f"learned:{tgt}:{kind}:{fs}"
                r = M[(M.model == model) & (M.policy == pol)].iloc[0]
                lo = LGL[(LGL.model == model) & (LGL.policy == pol)].iloc[0]
                lh = LH[(LH.model == model) & (LH.gate == pol)].iloc[0]
                ft = FT[(FT.model == model) & (FT.policy == pol)]
                star = "$^\\ddagger$" if pol == "learned:g:hgb:D" else ""
                rows.append(f"{'gain $g$' if tgt == 'g' else 'necessity $n$'} & {kind.upper().replace('HGB', 'GBT')} & {fs}{star} & {r.acc:.3f} [{r.acc_lo:.2f}, {r.acc_hi:.2f}] & "
                            f"{r.calls:.2f} & {100 * lh['diff']:+.1f} & {pfmt(lh.p_superiority_two_sided)} & {pfmt(lh.p_sup_holm_learned24)} & "
                            f"{lo.lodo_acc:.3f} ({lo.lodo_calls:.2f}) & {ft.test_call_rate.std(ddof=1):.3f}")
table("learned_gates.tex", "lllrrrrrrr",
      "Target & Model & Features & Acc [95\\% CI] & Calls & $\\Delta$ vs matched random & $p$ & $p_\\text{Holm,24}$ & LODO Acc (calls) & SD$_\\text{fold}$",
      rows,
      "All 24 realisable learned gates (nested 5$\\times$5 cross-validation, stratified by dataset $\\times$ label, $\\lambda = 0.1$; thresholds "
      "chosen on inner out-of-fold predictions only). Features: Q = query text only; D = Q + greedy closed-book draft (mean log-prob, min token "
      "prob, entropy, length), verbal confidence, ``need search?'' $P$(yes) and the out-of-fold hidden-state probe; DSC = D + self-consistency "
      "of 8 samples. $\\Delta$: accuracy minus the expected accuracy of a random gate with the same per-dataset call rate (points); $p$: "
      "two-sided paired $t$; Holm across the 24 configurations. LODO: train on five datasets, test on the sixth. SD$_\\text{fold}$: SD of the "
      "outer-test call rate across the five folds.", "tab:learned", "$^\\ddagger$Pre-specified headline configuration.", size="\\scriptsize", pos="p")
print(sorted(os.listdir(TAB)))
