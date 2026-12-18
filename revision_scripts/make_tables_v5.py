"""LaTeX tables added in the v5 revision: claims-to-evidence, learned gates vs rate-matched random,
per-dataset gate-vs-random, and the LLM-judge correctness audit.

usage: python make_tables_v5.py OUT_DIR TABLE_DIR
"""
import json, os, sys
import numpy as np, pandas as pd

OUT, TAB = sys.argv[1:3]
H = json.load(open(os.path.join(OUT, "headline_numbers.json")))
AR = json.load(open(os.path.join(OUT, "audit_robustness.json")))
L = pd.read_csv(os.path.join(OUT, "s10_learned_vs_matched_random.csv"))
P = pd.read_csv(os.path.join(OUT, "s10_per_dataset_gate_vs_random.csv"))
PW = pd.read_csv(os.path.join(OUT, "s10_tost_power.csv"))
RH = pd.read_csv(os.path.join(OUT, "audit_rates_hr.csv"))
RM = pd.read_csv(os.path.join(OUT, "audit_rates_match.csv"))
HA = pd.read_csv(os.path.join(OUT, "audit_hr_adjusted.csv"))
GP = os.path.join(OUT, "gpu_v5")
G1 = pd.read_csv(os.path.join(GP, "g1.csv")); G3 = pd.read_csv(os.path.join(GP, "g3.csv"))
G5 = pd.read_csv(os.path.join(GP, "g5.csv")); G6 = pd.read_csv(os.path.join(GP, "g6.csv"))
q, l = H["qwen"], H["llama"]
pt = lambda x: f"{100 * x:+.1f}"
ci = lambda a, b: f"[{100 * a:+.1f}, {100 * b:+.1f}]"
SHORT = {"qwen2.5-7b-it": "Qwen", "llama3.1-8b-it": "Llama"}
TARGET = {"n": "necessity", "g": "gain"}
LEARN = {"lr": "LR", "hgb": "GBT"}


def table(name, cols, header, rows, caption, label, size="\\small", pos="t", star=False, note=None, colsep=None):
    env = "table*" if star else "table"
    s = [f"\\begin{{{env}}}[{pos}]", "\\centering", size] + ([f"\\setlength{{\\tabcolsep}}{{{colsep}}}"] if colsep else []) + [ f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
    s += [r if r.startswith(("\\midrule", "\\toprule", "\\bottomrule", "\\cmidrule", "\\multicolumn")) and r.rstrip().endswith(("rule", "\\\\")) else r + " \\\\" for r in rows]
    s += ["\\bottomrule", "\\end{tabular}"]
    if note:
        s += [f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}"]
    s += [f"\\end{{{env}}}", ""]
    open(os.path.join(TAB, name), "w").write("\n".join(s))


# ------------------------------------------------------------------ learned gates vs matched random
def lrow(r, with_reader=True):
    name = f"{TARGET[r.target]}, {LEARN[r.learner]}, {r.features}" + ("$^\\ddagger$" if r.pre_specified else "")
    rd = (SHORT[r.model] + " & ") if with_reader else ""
    return (f"{rd}{name} & {r.acc:.3f} & {r.calls:.2f} & {r.random_matched_exact:.3f} & {r.random_matched_10seed_mean:.3f}$\\pm${r.random_matched_10seed_sd:.3f} & "
            f"{pt(r.diff_vs_random)} {ci(r.diff_vs_random_lo, r.diff_vs_random_hi)} & {r.p_vs_random_holm24:.3f} & {r.oracle_acc:.3f} & {r.gap_closure_pct:.0f}\\% & "
            f"{pt(r.diff_vs_always)} {ci(r.diff_vs_always_lo, r.diff_vs_always_hi)} & {r.p_tost_vs_always_2pt:.3f}")


hdr = ("Reader & Gate (target, learner, features) & Acc & Calls & Rand.\\ exact & Rand.\\ 10 seeds & $\\Delta$ vs rand.\\ [95\\% CI] & $p_\\text{Holm,24}$ & "
       "Oracle & Gap & $\\Delta$ vs always [95\\% CI] & $p_\\text{TOST}^{\\pm2}$")
cap = ("Realisable learned gates against a random gate at the same per-dataset call rate (macro over six datasets, 500 questions each; E5-base-v2 "
       "over Wikipedia-2018; greedy decoding). Rand.\\ exact: $\\frac16\\sum_d[(1-r_d)\\,\\mathrm{Acc}_d(\\text{closed book}) + r_d\\,\\mathrm{Acc}_d(\\text{always})]$ "
       "with $r_d$ the gate's call rate on dataset $d$; Rand.\\ 10 seeds: mean $\\pm$ SD of ten simulated random gates at the same rates. "
       "$\\Delta$ in accuracy points with 10{,}000-resample stratified bootstrap intervals; $p_\\text{Holm,24}$: paired test against the exact "
       "random expectation, Holm-corrected over all 24 configurations. Gap $=(\\text{Acc}-\\text{Rand.\\ exact})/(\\text{Oracle}-\\text{Rand.\\ exact})$, "
       "where Oracle is the privileged oracle gate. $p_\\text{TOST}^{\\pm2}$: paired equivalence test against always-retrieve with margin "
       "$\\pm$2 points (unadjusted).")
note = "$^\\ddagger$Pre-specified configuration (fixed before results were seen; not registered with a time stamp)."
D = L[L.features == "D"].copy()
D["o"] = D.target.map({"n": 0, "g": 1}) * 2 + D.learner.map({"lr": 0, "hgb": 1})
D = D.sort_values(["model", "o"], ascending=[False, True])
table("learned_vs_random.tex", "llrrrrrrrrrr", hdr, [lrow(r) for r in D.itertuples()],
      cap + " Draft-feature (D) gates; all 24 configurations are in Table~\\ref{tab:learned-random-full}.", "tab:learned-random",
      size="\\scriptsize", pos="t", star=True, note=note, colsep="2.5pt")
A = L.copy(); A["o"] = A.features.map({"Q": 0, "D": 1, "DSC": 2}) + 3 * A.target.map({"n": 0, "g": 1}) + 6 * A.learner.map({"lr": 0, "hgb": 1})
A = A.sort_values(["model", "o"], ascending=[False, True])
table("learned_vs_random_full.tex", "llrrrrrrrrrr", hdr, [lrow(r) for r in A.itertuples()],
      cap + " All 24 configurations: features Q (question only), D (Q plus greedy-draft statistics and probe), DSC (D plus self-consistency).",
      "tab:learned-random-full", size="\\scriptsize", pos="p", star=True, note=note, colsep="2.5pt")

# ------------------------------------------------------------------ per-dataset gate vs random
G = [("qwen2.5-7b-it", "learned:g:hgb:D", "Qwen, gain GBT D$^\\ddagger$"), ("qwen2.5-7b-it", "learned:n:hgb:D", "Qwen, necessity GBT D"),
     ("llama3.1-8b-it", "learned:g:hgb:D", "Llama, gain GBT D$^\\ddagger$"), ("llama3.1-8b-it", "learned:n:lr:D", "Llama, necessity LR D")]
DSN = {"nq": "NQ", "triviaqa": "TriviaQA", "popqa": "PopQA", "hotpotqa": "HotpotQA", "2wiki": "2Wiki", "musique": "MuSiQue"}
rows = []
for ds, nm in DSN.items():
    cells = []
    for m, g, _ in G:
        x = P[(P.model == m) & (P.gate == g) & (P.dataset == ds)].iloc[0]
        cells.append(f"{pt(x['diff'])} {ci(x.diff_lo, x.diff_hi)} ({x.call_rate:.2f})")
    rows.append(f"{nm} & " + " & ".join(cells))
table("per_dataset_random.tex", "lrrrr", "Dataset & " + " & ".join(n for _, _, n in G), rows,
      "Learned gates against a random gate at the same call rate, per dataset ($n=500$ each; E5-base-v2, Wikipedia-2018, greedy). Cells: "
      "accuracy difference in points [95\\% bootstrap CI, 10{,}000 resamples] and, in parentheses, the gate's call rate on that dataset. "
      "$^\\ddagger$Pre-specified configuration.", "tab:per-dataset-random", size="\\scriptsize")

# ------------------------------------------------------------------ audit
rows = []
GN = {"reader_single_call": "Readers, one call", "reader_prompted_agent": "Qwen prompted agent", "rl_agent": "RL agents", "all": "All"}
for g in ["reader_single_call", "reader_prompted_agent", "rl_agent", "all"]:
    x = RH[RH.group == g].iloc[0]
    rows.append(f"{GN[g]} & {int(x.n)} & {int(x['T'])} & {int(x.S)} & {int(x.C)} & {int(x.G)} & {int(x.U)} & "
                f"{x.true_harm_strict:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}] & {x.true_harm_lenient:.2f}")
table("audit_hr.tex", "lrrrrrrrr", "Rows & $n$ & T & S & C & G & U & True harm [95\\% CI] & Lenient", rows,
      "LLM-judge audit of harmful flips: questions labelled \\Known{} whose greedy closed-book answer cover-matches but whose answer after "
      "searching does not (stratified sample, $n=180$). Judge: one LLM (Claude Opus 5.5); no human annotator. T: true harm (closed-book "
      "correct, searched answer wrong); S: searched answer also correct (alias, format or synonym the string match missed); C: closed-book "
      "answer not actually correct; G: gold or question problem; U: unsure. True harm $=$ T$/n$ with Wilson interval; lenient $=$ (T+U+G)$/n$.",
      "tab:audit-hr", size="\\small")
rows = []
SN = {"cover1_em1": "Cover 1, EM 1", "cover1_em0": "Cover 1, EM 0", "cover0_em0": "Cover 0, EM 0"}
for s in ["cover1_em1", "cover1_em0", "cover0_em0"]:
    x = RM[(RM.stratum == s) & (RM.group == "all")].iloc[0]
    rows.append(f"{SN[s]} (all methods) & {int(x.n)} & {int(x.YES)} & {int(x.NO)} & {int(x.UNSURE)} & {x.p_yes:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]")
    if s == "cover1_em0":
        for g, nm in [("hiprag-7b", "\\quad HiPRAG"), ("selfrag-7b", "\\quad Self-RAG"), ("other", "\\quad other methods")]:
            y = RM[(RM.stratum == "cover1_em0") & (RM.group == g)].iloc[0]
            rows.append(f"{nm} & {int(y.n)} & {int(y.YES)} & {int(y.NO)} & {int(y.UNSURE)} & {y.p_yes:.2f}")
table("audit_match.tex", "lrrrrr", "Stratum & $n$ & Correct & Wrong & Unsure & Share correct (decided) [95\\% CI]", rows,
      "LLM-judge audit of the string-match metric on a stratified sample of 200 answers (one LLM judge; no human annotator). The 20 "
      "wrong cover-match-only answers are all substring false positives (gold aliases such as `in' or `Han' inside unrelated words, or "
      "answers that repeat the question's entities); the three correct answers missed by both metrics are an alias, a spelling variant and "
      "a date format.", "tab:audit-match", size="\\small")

# ------------------------------------------------------------------ claims-to-evidence
ha = HA.set_index("model")
qa, la = (ha.loc[k][["adjusted_strict", "adjusted_lenient"]].astype(float) for k in ["qwen2.5-7b-it", "llama3.1-8b-it"])
rh = ha.loc["7 RL agents"]
uq, ul = q["unc_gates_diff_vs_matched_random_pts_range"], l["unc_gates_diff_vs_matched_random_pts_range"]
pw = PW[PW.gate.str.startswith("gate:")]
eq = L[L.p_tost_vs_always_2pt < 0.05]; eqD = eq[eq.features != "Q"]
cn = lambda a, b: f"{min(a[0], b[0]):.2f}--{max(a[1], b[1]):.2f}"
sr1s, sr1m = AR["searchr1_minus_qwen_always_single"], AR["searchr1_minus_qwen_always_multi"]
ln = L[(L.model == "llama3.1-8b-it") & (L.gate == "learned:n:lr:D")].iloc[0]
pre = L[L.gate == "learned:g:hgb:D"].set_index("model")
PS = G6[G6.pre_specified].set_index("reader"); NG = G6[G6.gate.str.startswith("Need")]
QG = G1[G1.group == "multi-step"]; BG = G1[G1.group == "baseline"]; RG = G1[G1.group == "rl-agent"]
rows = [
    ("RL agents improve multi-hop but not single-hop accuracy (same backbone family)", "Tab.~\\ref{tab:e1-main}, \\ref{tab:per-dataset}",
     f"Search-R1 $-$ always: multi-hop $+13.6$ [$+11.3$, $+15.9$]; single-hop $-0.7$ [$-2.6$, $+1.1$] pts; LLM-judge adjusted {pt(sr1m['adjusted'])} and {pt(sr1s['adjusted'])}",
     "Released checkpoints under this harness; only Search-R1 uses its native retriever"),
    ("Trained agents search on almost every question they already know", "Tab.~\\ref{tab:e1-main}, Fig.~\\ref{fig:overunder}",
     f"OSR {H['agents_summary']['osr_range_rl'][0]:.2f}--{H['agents_summary']['osr_range_rl'][1]:.2f} for the seven RL agents",
     f"Unchanged with labels in each agent's own prompt format (OSR {G5.osr_native.min():.2f}--{G5.osr_native.max():.2f}; Tab.~\\ref{{tab:native-relabel}})"),
    ("One retrieval call turns some known answers into errors", "Tab.~\\ref{tab:e1-main}, \\ref{tab:audit-hr}",
     f"HR($\\theta$) {q['HR_theta_macro']:.2f} [{q['HR_theta_macro_ci'][0]:.2f}, {q['HR_theta_macro_ci'][1]:.2f}] (Qwen), "
     f"{l['HR_theta_macro']:.2f} [{l['HR_theta_macro_ci'][0]:.2f}, {l['HR_theta_macro_ci'][1]:.2f}] (Llama); LLM-judge adjusted "
     f"{qa.adjusted_strict:.2f}--{qa.adjusted_lenient:.2f} and {la.adjusted_strict:.2f}--{la.adjusted_lenient:.2f}",
     f"About 90--100 known questions per dataset; one LLM judge; 8-sample labels agree with 16-sample labels on {100 * G3.agreement_m8_m16_T1.min():.0f}--{100 * G3.agreement_m8_m16_T1.max():.0f}\\% ($\\kappa$ {G3.kappa_m8_m16_T1.min():.2f}--{G3.kappa_m8_m16_T1.max():.2f})"),
    ("Uncertainty gates versus a random gate at the same call rate: inconclusive", "Tab.~\\ref{tab:calibration}",
     f"{uq[0]:+.1f} to {max(uq[1], ul[1]):+.1f} pts; 0/14 equivalent ($\\pm$2), 0/14 superior after Holm",
     f"SE {pw.se_pts.min():.1f}--{pw.se_pts.max():.1f} pts: TOST power at $\\pm$2 is {pw.power_tost_2pt_if_true_diff_0.max():.2f}; detectable effect {pw.mde_superiority_80pct_pts.min():.1f}--{pw.mde_superiority_80pct_pts.max():.1f} pts"),
    ("Signals predict necessity, not the gain from retrieval", "Tab.~\\ref{tab:calibration}, Fig.~\\ref{fig:calibration}",
     f"AUROC for $n(x)$ 0.85--0.90 (learned 0.91--0.93); for $g^{{+}}$ {cn(q['calib_gain_auroc_unc_range'], l['calib_gain_auroc_unc_range'])} (learned {cn(q['calib_gain_auroc_learned_g_range'], l['calib_gain_auroc_learned_g_range'])})",
     "Two 7--8B readers; recalibration fitted out of fold"),
    ("Realisable learned gates beat a random gate on fresh questions but not always-retrieve", "Tab.~\\ref{tab:heldout}, \\ref{tab:learned-random}",
     f"3{{,}}000 fresh questions per reader: every gate {100 * G6.diff_vs_random.min():+.1f} to {100 * G6.diff_vs_random.max():+.1f} pts over rate-matched random; "
     f"pre-specified gate {pt(PS.loc['Qwen2.5-7B-It'].diff_vs_always)} {ci(PS.loc['Qwen2.5-7B-It'].diff_vs_always_lo, PS.loc['Qwen2.5-7B-It'].diff_vs_always_hi)} (Qwen) and "
     f"{pt(PS.loc['Llama-3.1-8B-It'].diff_vs_always)} {ci(PS.loc['Llama-3.1-8B-It'].diff_vs_always_lo, PS.loc['Llama-3.1-8B-It'].diff_vs_always_hi)} (Llama) vs always",
     f"Necessity gates come within {abs(100 * NG.diff_vs_always.min()):.1f} pts of always with {100 * (1 - NG.calls.max()):.0f}--{100 * (1 - NG.calls.min()):.0f}\\% fewer calls; none is above always"),
    ("Better gating has bounded headroom", "Tab.~\\ref{tab:e1-main}",
     f"Oracle $+{q['oracle_gain_over_always_pts']:.1f}$ (Qwen), $+{l['oracle_gain_over_always_pts']:.1f}$ (Llama) pts over always with "
     f"{100 * q['oracle_call_saving_vs_always']:.0f}--{100 * l['oracle_call_saving_vs_always']:.0f}\\% fewer calls",
     "Privileged upper bound, scored on the same greedy outputs that define it"),
    ("Multi-step search does not suppress abstention; RL agents rarely abstain", "Tab.~\\ref{tab:e5}",
     f"With the same instruction: Abst-F1 {QG.abst_f1_with.min():.2f}--{QG.abst_f1_with.max():.2f} (multi-step, Qwen) vs {BG.abst_f1_with.min():.2f}--{BG.abst_f1_with.max():.2f} (one call or none); "
     f"RL agents {RG.abst_f1_with.min():.2f}--{RG.abst_f1_with.max():.2f} (recall {RG.abst_recall_with.min():.2f}--{RG.abst_recall_with.max():.2f}); without it {G1.abst_f1_without.min():.2f}--{G1.abst_f1_without.max():.2f} for all",
     "One reader; the instruction is appended to the agents' question text, which their training may not support"),
    ("Two calls keep most of four-call accuracy", "Tab.~\\ref{tab:e4}, Fig.~\\ref{fig:budget}",
     f"Acc@2/Acc@4 {H['e4_acc2_over_acc4_range_pct'][0]:.0f}--{H['e4_acc2_over_acc4_range_pct'][1]:.0f}\\%", "HotpotQA and MuSiQue; one run per cap"),
    ("Policies do not adapt their number of calls to retriever quality", "Tab.~\\ref{tab:e3}, \\ref{tab:e3-strat}",
     "$\\le$0.2 extra calls under BM25 or distractors while losing 3--7 pts", "One synthetic degradation; no adversarial corpus"),
    ("String-match leaderboard is robust in rank", "Tab.~\\ref{tab:audit-match}",
     f"Spearman {AR['spearman_cover_vs_adjusted_all_methods']:.2f} between cover-match and LLM-judge-adjusted accuracy over {AR['n_methods']} methods; largest rank change {AR['max_abs_rank_change']:.0f}",
     "One LLM judge; audit rates applied per stratum"),
]
table("claims.tex", "p{3.6cm}p{2.0cm}p{5.6cm}p{3.6cm}", "Claim & Evidence & Estimate [95\\% CI] & Caveat",
      [" & ".join(r) for r in rows],
      "Claims and the evidence behind them (English short-answer QA, Wikipedia-2018, E5-base-v2, 7--8B readers and released agent "
      "checkpoints, greedy decoding). Point differences are in accuracy points. The tool-calling study (E6) is exploratory, supports no "
      "claim and is reported only in the supplement (Appendix~\\ref{app:supplement}).", "tab:claims", size="\\scriptsize", pos="t", star=True)
print("tables written:", "claims, learned_vs_random, learned_vs_random_full, per_dataset_random, audit_hr, audit_match")
print("equivalent:", len(eq), "D/DSC savings", eqD.call_saving_vs_always.min(), eqD.call_saving_vs_always.max())
print(eq[["model", "gate", "calls", "diff_vs_always", "p_tost_vs_always_2pt"]].to_string())
