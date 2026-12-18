"""LaTeX tables for the GPU studies (G1 abstention 2x2, G3 label stability, G4 tool calling, G5 native-format
agent labels, G6 held-out gate test), from OUT/gpu_v5/*.csv written by import_gpu_results.py.

usage: python make_tables_gpu.py OUT_DIR TABLE_DIR
"""
import json, os, sys
import pandas as pd

OUT, TAB = sys.argv[1:3]
G = os.path.join(OUT, "gpu_v5")
g1, g3, g4, g5, g6 = (pd.read_csv(os.path.join(G, f"{k}.csv")) for k in ["g1", "g3", "g4", "g5", "g6"])
sp = json.load(open(os.path.join(G, "g4_spearman.json")))
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
pts = lambda x: f"{100 * x:+.1f}"
ci3 = lambda a, b: f"[{a:.2f}, {b:.2f}]"
cip = lambda a, b: f"[{100 * a:+.1f}, {100 * b:+.1f}]"
pc = lambda x: f"{100 * x:.0f}"


def write(name, cols, header, rows, caption, label, size="\\small", pos="!t", star=False, colsep=None):
    env = "table*" if star else "table"
    s = [f"\\begin{{{env}}}[{pos}]", "\\centering", size] + ([f"\\setlength{{\\tabcolsep}}{{{colsep}}}"] if colsep else [])
    s += [f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
    s += [r if r in ("\\midrule",) else r + " \\\\" for r in rows]
    s += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    open(os.path.join(TAB, name), "w").write("\n".join(s))


# ---------------- G1: balanced 2x2 abstention (replaces the confounded E5 table)
rows, last = [], None
for r in g1.itertuples():
    if last is not None and r.group != last:
        rows.append("\\midrule")
    last = r.group
    rows.append(f"{r.method} & {f2(r.abst_f1_without)} & {f2(r.abst_f1_with)} & {r.delta:+.2f} {ci3(r.delta_lo, r.delta_hi)} & "
                f"{f2(r.abst_precision_with)} / {f2(r.abst_recall_with)} & {r.calls_unans_without:.2f} $\\to$ {r.calls_unans_with:.2f} & "
                f"{f2(r.acc_answerable_without)} $\\to$ {f2(r.acc_answerable_with)} & {pc(r.abst_rate_nq_gr_without)} $\\to$ {pc(r.abst_rate_nq_gr_with)} & "
                f"{pc(r.abst_rate_popqa_gr_without)} $\\to$ {pc(r.abst_rate_popqa_gr_with)}")
write("e5_abstention_2x2.tex", "lrrrcccrr",
      "Method & \\multicolumn{2}{c}{Abst-F1} & $\\Delta$ [95\\% CI] & P / R (w/) & Calls, unans. & Acc, answerable & NQ g.r.\\ \\% & PopQA g.r.\\ \\% \\\\\n"
      "& w/o & w/ & & & w/o $\\to$ w/ & w/o $\\to$ w/ & w/o $\\to$ w/ & w/o $\\to$ w/", rows,
      "E5, balanced 2$\\times$2: every policy run with (w/) and without (w/o) the same ``I don't know'' instruction. OverSearchQA (1{,}188 "
      "questions, about half unanswerable) and NQ and PopQA with every gold-containing passage removed (g.r., 300 each); E5-base-v2 over "
      "Wikipedia-2018, greedy decoding. Reader methods use Qwen2.5-7B-Instruct; the RL agents use their own checkpoints. Abst-F1, precision (P) "
      "and recall (R) are for abstaining on the unanswerable half; $\\Delta$ is w/ minus w/o with a 95\\% paired bootstrap interval (10{,}000 "
      "resamples). Calls: mean search calls on unanswerable questions. Acc: cover-match accuracy on the answerable half. g.r.: share of "
      "gold-removed questions on which the method abstains.", "tab:e5", size="\\scriptsize", star=True, colsep="3pt")

# ---------------- G6: held-out gate test
rows, last = [], None
nm = {"Qwen2.5-7B-It": "Qwen", "Llama-3.1-8B-It": "Llama"}
for r in g6.itertuples():
    if last is not None and r.reader != last:
        rows.append("\\midrule")
    last = r.reader
    gate = r.gate.replace(" (pre-specified)", "$^\\ddagger$").replace("Need target", "Necessity target")
    rows.append(f"{nm[r.reader]} & {gate} & {f3(r.acc)} [{f3(r.acc_lo)}, {f3(r.acc_hi)}] & {f2(r.calls)} & {pts(r.diff_vs_always)} {cip(r.diff_vs_always_lo, r.diff_vs_always_hi)} & "
                f"{f3(r.random_matched)} & {pts(r.diff_vs_random)} {cip(r.diff_vs_random_lo, r.diff_vs_random_hi)}")
cb = g6.groupby("reader")[["closed_book_acc", "always_acc"]].first()
write("heldout_gate.tex", "llrrrrr", "Reader & Gate (D features) & Acc [95\\% CI] & Calls & $\\Delta$ vs always [95\\% CI] & Rand.\\ matched & $\\Delta$ vs rand.\\ [95\\% CI]", rows,
      "One-time held-out test on fresh questions: 500 new questions from each of the six datasets per reader (3{,}000; none in E1, checked by "
      "identifier). Each gate was fitted on all 3{,}000 E1 questions of its reader, its threshold chosen on 5-fold out-of-fold predictions "
      "(maximising $U_{0.1}$), then frozen and applied once. Macro accuracy over datasets; $\\Delta$ in points with 95\\% dataset-stratified "
      f"bootstrap intervals (10{{,}}000 resamples). On these questions closed book reaches {f3(cb.loc['Qwen2.5-7B-It'].closed_book_acc)} (Qwen) and "
      f"{f3(cb.loc['Llama-3.1-8B-It'].closed_book_acc)} (Llama) and always-retrieve {f3(cb.loc['Qwen2.5-7B-It'].always_acc)} and {f3(cb.loc['Llama-3.1-8B-It'].always_acc)}. "
      "Rand.\\ matched: exact expectation of a random gate with the gate's per-dataset call rate. $^\\ddagger$Pre-specified primary test; the other rows are secondary.",
      "tab:heldout", size="\\scriptsize", star=True, colsep="4pt")

# ---------------- G3: label stability
rows = []
for r in g3.itertuples():
    rows.append(f"{nm[r.reader]} & {r.K_m8_T1}/{r.A_m8_T1}/{r.U_m8_T1} & {r.K_m16_T1}/{r.A_m16_T1}/{r.U_m16_T1} & {r.K_m16_T07}/{r.A_m16_T07}/{r.U_m16_T07} & "
                f"{100 * r.agreement_m8_m16_T1:.1f}\\% & {f2(r.kappa_m8_m16_T1)} ({r.kappa_m8_m16_T1_range.replace('–', '--')}) & {f2(r.kappa_m8_m16_T07)} & {f2(r.kappa_split_half)} & {f2(r.kappa_T07_vs_T1)}")
write("label_stability.tex", "lcccrcccc", "Reader & K/A/U $m{=}8$, $T{=}1$ & $m{=}16$, $T{=}1$ & $m{=}16$, $T{=}0.7$ & Agree & $\\kappa$ 8 vs 16, $T{=}1$ & $\\kappa$ 8 vs 16, $T{=}0.7$ & $\\kappa$ split-half & $\\kappa$ $T$ 0.7 vs 1",
      rows, "Stability of the necessity labels on the E1 questions ($6\\times500$ per reader). The paper's labels ($m=8$ closed-book samples at "
      "$T=1$) against 16 fresh samples at $T=1$ and $T=0.7$, with the same cut-offs as shares (\\Known{} $\\ge 0.75$, unknown $\\le 0.25$). "
      "Agree: share of questions with the same label ($m=8$ vs $m=16$, $T=1$). $\\kappa$: Cohen's kappa over the three labels, mean over datasets "
      "(range over datasets in brackets); split-half: two independent 8-sample labellings.", "tab:label-stability", size="\\scriptsize", star=True, colsep="4pt")

# ---------------- G5: native-format agent labels
rows = []
for r in g5.itertuples():
    rows.append(f"{r.agent} & {r.K_original}/{r.A_original}/{r.U_original} & {r.K_native}/{r.A_native}/{r.U_native} & {f2(r.greedy_acc_original)} & {f2(r.greedy_acc_native)} & {f3(r.osr_original)} & {f3(r.osr_native)}")
write("native_relabel.tex", "lccrrrr", "Agent & K/A/U generic & K/A/U native & Greedy acc generic & Greedy acc native & OSR generic & OSR native", rows,
      "Agent necessity labels with the generic closed-book reader prompt (as in Table~\\ref{tab:e1-main}) and with each agent's own trained "
      "template followed by a thought that it will answer from memory and an opening \\texttt{<answer>} tag (native). Eight samples at $T=1$, "
      "cover match, summed over the six datasets (3{,}000 questions). OSR: share of \\Known{} questions on which the agent searched in E1, pooled "
      "over datasets.", "tab:native-relabel", size="\\small")

# ---------------- G4: tool calling with per-request records (replaces the derived E6 table)
rows = []
for r in g4.itertuples():
    rows.append(f"{r.model} & {f2(r.call_rate)} & {f2(r.over_call)} & {f2(r.under_call)} & {f2(r.decision_acc)} & {f2(r.balanced_acc)} {ci3(r.balanced_acc_lo, r.balanced_acc_hi)} & "
                f"{f2(r.macro_f1)} & {f2(r.call_f1)} & {f2(r.bfcl_over_call)} & {f2(r.auroc_pneed)} {ci3(r.auroc_pneed_lo, r.auroc_pneed_hi)} & {f2(r.auroc_verbal)} & {r.e2_osr:.3f}")
write("e6_tools.tex", "lrrrrrrrrrrr",
      "Model & Calls & Over & Under & Dec.\\ acc & Bal.\\ acc [95\\% CI] & Macro-F1 & Call F1 & BFCL over & AUROC $P$(need) [95\\% CI] & AUROC verb. & E2 OSR",
      rows, "E6 (exploratory), tool calling with per-request records. When2Call (1{,}000 requests; a call is correct for 36\\%) and the 240 "
      "irrelevance items of BFCL v4. Calls: call rate; Over and Under: over- and under-calling rates; BFCL over: call rate on BFCL irrelevance items; "
      "verb.: verbal confidence. Never calling scores decision accuracy 0.64 and balanced accuracy 0.50. Intervals: 95\\% bootstrap "
      "(10{,}000 resamples); AUROC counts ties as one half. Across the nine models, Spearman $\\rho$ between E2 OSR and When2Call over-calling is "
      f"{sp['rho_osr']:.2f} (exact permutation $p$ = {sp['p_osr']:.2f}) and between E1 calls per question and over-calling ${sp['rho_calls']:.2f}$ ($p$ = {sp['p_calls']:.2f}).",
      "tab:e6", size="\\scriptsize", star=True, colsep="2pt", pos="!b")
print("wrote e5_abstention_2x2, heldout_gate, label_stability, native_relabel, e6_tools")
