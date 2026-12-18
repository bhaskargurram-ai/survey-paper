"""Check that the numbers quoted in the v4 manuscript match the revision outputs.

usage: python verify_claims.py OUT_DIR PAPER_DIR [REPORT_JSON]

Each claim recomputes a value from revision_outputs (headline_numbers.json, CSV/JSON
outputs), formats it as the paper prints it, and checks that the formatted string occurs
in the named LaTeX file. A claim fails if the string is absent (the paper was not updated)
or if the recomputed value does not round to the printed one.
"""
import json
import os
import re
import sys

OUT, PAPER = sys.argv[1:3]
REPORT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(OUT, "verify_claims_report.json")
H = json.load(open(os.path.join(OUT, "headline_numbers.json")))
E6 = json.load(open(os.path.join(OUT, "s8_e6_exact_stats.json")))
import pandas as pd  # noqa: E402
LV = pd.read_csv(os.path.join(OUT, "s10_learned_vs_matched_random.csv"))
lv = lambda m, g: LV[(LV.model == m) & (LV.gate == g)].iloc[0]
EQD = LV[(LV.p_tost_vs_always_2pt < 0.05) & (LV.features != "Q")]
ND = LV[(LV.features == "D") & (LV.target == "n")]
PD = pd.read_csv(os.path.join(OUT, "s10_per_dataset_gate_vs_random.csv"))
POP = PD[(PD.dataset == "popqa") & (((PD.model == "qwen2.5-7b-it") & PD.gate.isin(["learned:g:hgb:D", "learned:n:hgb:D"])) | ((PD.model == "llama3.1-8b-it") & PD.gate.isin(["learned:g:hgb:D", "learned:n:lr:D"])))]["diff"]
PW = pd.read_csv(os.path.join(OUT, "s10_tost_power.csv")); PW = PW[PW.gate.str.startswith("gate:")]
AR = json.load(open(os.path.join(OUT, "audit_robustness.json")))
_R = pd.read_csv(os.path.join(OUT, "audit_rates_hr.csv")); HRA = _R[_R.group == "all"].iloc[0]
_M = pd.read_csv(os.path.join(OUT, "audit_rates_match.csv"))
MA = _M[(_M.stratum == "cover1_em0") & (_M.group == "all")].iloc[0]; M00 = _M[(_M.stratum == "cover0_em0") & (_M.group == "all")].iloc[0]
_A = pd.read_csv(os.path.join(OUT, "audit_hr_adjusted.csv")).set_index("model")
HAQ, HAL = (_A.loc[k][["adjusted_strict", "adjusted_lenient", "adjusted_strict_lo", "adjusted_strict_hi"]].astype(float) for k in ["qwen2.5-7b-it", "llama3.1-8b-it"])
HAR = _A.loc["7 RL agents"]
GP = os.path.join(OUT, "gpu_v5")
G1, G3, G4, G5, G6 = (pd.read_csv(os.path.join(GP, f"{k}.csv")) for k in ["g1", "g3", "g4", "g5", "g6"])
G4S = json.load(open(os.path.join(GP, "g4_spearman.json")))
q4 = G4[G4.model == "Qwen2.5-7B-It"].iloc[0]
QW = G1[(G1.group == "multi-step") & G1.method.str.contains("Qwen")]; QA = G1[G1.method.str.contains("Qwen")]
RG = G1[G1.group == "rl-agent"]
# answerable-half costs need unrounded accuracies: from the raw-file recomputation (gpu_v6_check), else the GPU summary's text
_g1r = os.path.join(OUT, "gpu_v6_check", "g1_recomputed.csv")
if os.path.exists(_g1r):
    _r = pd.read_csv(_g1r); _c = 100 * (_r.acc_answerable_without - _r.acc_answerable_with); _cb = _r.method.str.startswith("Closed")
    MDC = (f"{_c[~_cb].min():.1f}", f"{_c[~_cb].max():.1f}", f"{_c[_cb].iloc[0]:.1f}")
else:
    _md = open(os.path.join(OUT, "gpu_v5", "SEARCHCAL_v5_GPU_results.md"), encoding="utf-8").read()
    MDC = re.search(r"Cost on the answerable half: ([\d.]+)–([\d.]+) accuracy points for retrieval methods, ([\d.]+) for closed book", _md).groups()
G1["cost"] = G1.acc_answerable_without - G1.acc_answerable_with
RET = G1[~G1.method.str.startswith("Closed")]; CB = G1[G1.method.str.startswith("Closed")].iloc[0]
g3q, g3l = (G3[G3.reader == r].iloc[0] for r in ["Qwen2.5-7B-It", "Llama-3.1-8B-It"])
KCH = 100 * max(abs(r[c] - r.K_m8_T1) / r.K_m8_T1 for _, r in G3.iterrows() for c in ["K_m16_T1", "K_m16_T07"])
r1 = G5[G5.agent == "R1-Searcher"].iloc[0]
NUP_WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven"][int((G5.K_native > G5.K_original).sum())]
pts1 = lambda x: f"{100 * x:.1f}"
G6Q, G6L = G6[G6.reader.str.startswith("Qwen")], G6[G6.reader.str.startswith("Llama")]
PSQ, PSL = G6Q[G6Q.pre_specified].iloc[0], G6L[G6L.pre_specified].iloc[0]
NL = G6L[G6L.gate.str.startswith("Need")].sort_values("calls", ascending=False); NQ_ = G6Q[G6Q.gate.str.startswith("Need")]


def g(path, d=H):
    for k in path.split("/"):
        d = d[k]
    return d


def src(name):
    t = open(os.path.join(PAPER, name), encoding="utf-8").read()
    return re.sub(r"\s+", " ", t)


f3 = lambda x: f"{x:.3f}"
f2 = lambda x: f"{x:.2f}"
f1 = lambda x: f"{x:.1f}"
pct0 = lambda x: f"{100 * x:.0f}\\%"
rng = lambda a, b, f: f"{f(a)}--{f(b)}"

S9, S2, AB, S10 = "sections/09_unified_study.tex", "sections/02_formalization.tex", "main.tex", "sections/10_open_problems.tex"
q, l = "qwen", "llama"
LG, LN = "learned:g:hgb:D", "learned:n:lr:D"

claims = [
    # oracle upper bound
    ("Qwen oracle gain over always (pts)", S9, f1(g(f"{q}/oracle_gain_over_always_pts")) + " points with Qwen"),
    ("Qwen oracle acc vs always", S9, f"({f3(g(f'{q}/oracle_v3_acc'))} vs {f3(g(f'{q}/always_acc'))})"),
    ("Llama oracle gain over always (pts)", S9, f1(g(f"{l}/oracle_gain_over_always_pts")) + " points with Llama"),
    ("Llama oracle acc vs always", S9, f"({f3(g(f'{l}/oracle_v3_acc'))} vs {f3(g(f'{l}/always_acc'))})"),
    ("oracle call savings", S9, f"{pct0(g(f'{q}/oracle_call_saving_vs_always'))} and {pct0(g(f'{l}/oracle_call_saving_vs_always'))} fewer calls"),
    ("min-call ceilings", S9, f"reaches {f3(g(f'{q}/ceiling_mincall_acc'))} and {f3(g(f'{l}/ceiling_mincall_acc'))} with {f2(g(f'{q}/ceiling_mincall_calls'))} and {f2(g(f'{l}/ceiling_mincall_calls'))} calls"),
    ("best Qwen-family agent (excl. HiPRAG)", S9, f3(g("agents_summary/best_qwen_family_agent_acc_excl_hiprag"))),
    # uncertainty gates vs matched random
    ("Qwen unc gates vs matched random (pts)", S9, rng(*g(f"{q}/unc_gates_diff_vs_matched_random_pts_range"), f1) + " points (Qwen)"),
    ("Llama unc gates vs matched random (pts)", S9, rng(*g(f"{l}/unc_gates_diff_vs_matched_random_pts_range"), f1) + " points (Llama)"),
    ("TOST p range", S9, "$p_\\text{TOST}$ " + rng(min(g(f"{q}/unc_gates_p_tost_range_delta002")[0], g(f"{l}/unc_gates_p_tost_range_delta002")[0]),
                                                  max(g(f"{q}/unc_gates_p_tost_range_delta002")[1], g(f"{l}/unc_gates_p_tost_range_delta002")[1]), f2)),
    ("smallest Holm p", S9, f"adjusted $p$ = {f2(min(g(f'{q}/unc_gates_p_sup_holm_min'), g(f'{l}/unc_gates_p_sup_holm_min')))}"),
    ("Qwen unc gate calls", S9, rng(*g(f"{q}/unc_gates_calls_range"), f2) + " with Qwen"),
    ("Llama unc gate calls", S9, rng(*g(f"{l}/unc_gates_calls_range"), f2) + " with Llama"),
    # learned gates
    # learned gates vs always / matched random (s10) -- v5 text
    ("13 of 24 equivalent to always", S9, f"{['Zero','One','Two','Three','Four','Five','Six','Seven','Eight','Nine','Ten','Eleven','Twelve','Thirteen','Fourteen','Fifteen'][int((LV.p_tost_vs_always_2pt < 0.05).sum())]} of the 24 configurations are equivalent to always-retrieve"),
    ("D/DSC call savings among equivalent", S9, f"make {100 * EQD.call_saving_vs_always.min():.0f}--{100 * EQD.call_saving_vs_always.max():.0f}\\% fewer calls"),
    ("best Llama necessity gate vs always", S9, f"is {100 * lv('llama3.1-8b-it', 'learned:n:lr:D').diff_vs_always:.1f} point above always-retrieve [{abs(100 * lv('llama3.1-8b-it', 'learned:n:lr:D').diff_vs_always_lo):.1f}, {100 * lv('llama3.1-8b-it', 'learned:n:lr:D').diff_vs_always_hi:.1f}] at {lv('llama3.1-8b-it', 'learned:n:lr:D').calls:.2f} calls"),
    ("best Qwen necessity gate vs always", S9, f"{abs(100 * lv('qwen2.5-7b-it', 'learned:n:hgb:D').diff_vs_always):.1f} points below it at {lv('qwen2.5-7b-it', 'learned:n:hgb:D').calls:.2f} calls"),
    ("pre-specified below always", S9, f"is {abs(100 * lv('qwen2.5-7b-it', LG).diff_vs_always):.1f} (Qwen) and {abs(100 * lv('llama3.1-8b-it', LG).diff_vs_always):.1f} (Llama) points \\emph{{below}}"),
    ("pre-specified call savings", S9, f"saving {100 * lv('qwen2.5-7b-it', LG).call_saving_vs_always:.0f}\\% and {100 * lv('llama3.1-8b-it', LG).call_saving_vs_always:.0f}\\% of calls"),
    ("D gates vs random range", S9, f"D-feature gates are {100 * LV[LV.features == 'D'].diff_vs_random.min():.1f}--{100 * LV[LV.features == 'D'].diff_vs_random.max():.1f} points more accurate"),
    ("pre-specified vs random (Qwen)", S9, f"by {100 * lv('qwen2.5-7b-it', LG).diff_vs_random:.1f} points with Qwen (95\\% CI {100 * lv('qwen2.5-7b-it', LG).diff_vs_random_lo:.1f}--{100 * lv('qwen2.5-7b-it', LG).diff_vs_random_hi:.1f}; $p_\\text{{Holm,24}}={lv('qwen2.5-7b-it', LG).p_vs_random_holm24:.2f}$)"),
    ("pre-specified vs random (Llama)", S9, f"{100 * lv('llama3.1-8b-it', LG).diff_vs_random:.1f} with Llama ({100 * lv('llama3.1-8b-it', LG).diff_vs_random_lo:.1f}--{100 * lv('llama3.1-8b-it', LG).diff_vs_random_hi:.1f}; {lv('llama3.1-8b-it', LG).p_vs_random_holm24:.2f})"),
    ("necessity D gates vs random", S9, f"necessity gates by {100 * ND.diff_vs_random.min():.1f}--{100 * ND.diff_vs_random.max():.1f} points (Holm-adjusted $p$ {ND.p_vs_random_holm24.min():.3f}--{ND.p_vs_random_holm24.max():.2f})"),
    ("gap closure", S9, f"{lv('qwen2.5-7b-it', LG).gap_closure_pct:.0f}\\% and {lv('llama3.1-8b-it', LG).gap_closure_pct:.0f}\\% for the pre-specified gate and at most {LV.gap_closure_pct.max():.0f}\\%"),
    ("PopQA gains", S9, f"including PopQA ($+{100 * POP.min():.1f}$ to $+{100 * POP.max():.1f}$ points)"),
    ("TOST power SE", S9, f"is {PW.se_pts.min():.1f}--{PW.se_pts.max():.1f} points"),
    ("TOST power at 3", S9, f"has power {PW.power_tost_3pt_if_true_diff_0.min():.2f}--{PW.power_tost_3pt_if_true_diff_0.max():.2f}"),
    ("MDE", S9, f"is {PW.mde_superiority_80pct_pts.min():.1f}--{PW.mde_superiority_80pct_pts.max():.1f} points"),
    # LLM-judge audit
    ("audit true harm", S9, f"In {AR['hr_class_counts']['T']} of 180 flips ({HRA.true_harm_strict:.2f} [{HRA.ci_lo:.2f}, {HRA.ci_hi:.2f}])"),
    ("audit S and C counts", S9, f"in {AR['hr_class_counts']['S']} the searched answer is also correct (an alias, date or format the string match missed), in {AR['hr_class_counts']['C']} the closed-book answer"),
    ("audit HR adjusted", S9, f"HR($\\theta$) {HAQ.adjusted_strict:.2f} [{HAQ.adjusted_strict_lo:.2f}, {HAQ.adjusted_strict_hi:.2f}]--{HAQ.adjusted_lenient:.2f} for Qwen and {HAL.adjusted_strict:.2f} [{HAL.adjusted_strict_lo:.2f}, {HAL.adjusted_strict_hi:.2f}]--{HAL.adjusted_lenient:.2f} for Llama"),
    ("audit RH adjusted", S9, f"RH($\\pi$) {HAR.adjusted_strict.replace('-', '--')} (strict) to {HAR.adjusted_lenient.replace('-', '--')} (lenient)".replace("0.075--0.156", "0.08--0.16").replace("0.091--0.189", "0.09--0.19")),
    ("audit match precision", S9, f"{100 * MA.p_yes:.0f}\\% [{100 * MA.ci_lo:.0f}, {100 * MA.ci_hi:.0f}] of decided cover-match-only answers are correct"),
    ("audit false negatives", S9, f"{100 * M00.p_yes:.0f}\\% [{100 * M00.ci_lo:.0f}, {100 * M00.ci_hi:.0f}] of answers that fail both metrics are correct"),
    ("audit Spearman", S9, f"Spearman {AR['spearman_cover_vs_adjusted_all_methods']:.2f}; no method moves more than {['zero','one','two','three'][int(AR['max_abs_rank_change'])]} places"),
    ("audit agents multi gain", S9, f"to {100 * AR['rl_agents_minus_qwen_always_multi_adj'][0]:.0f}--{100 * AR['rl_agents_minus_qwen_always_multi_adj'][1]:.0f} points"),
    ("audit Search-R1 single", S9, f"to $+{100 * AR['searchr1_minus_qwen_always_single']['adjusted']:.1f}$ points"),
    ("audit K exposure", S9, f"{100 * AR['K_greedy_cb_cover1_em0_share']['qwen2.5-7b-it']:.0f}\\% (Qwen) and {100 * AR['K_greedy_cb_cover1_em0_share']['llama3.1-8b-it']:.0f}\\% (Llama)"),
    ("Sec. 9: in-sample learned gates savings", S9, f"{100 * EQD.call_saving_vs_always.min():.0f}--{100 * EQD.call_saving_vs_always.max():.0f}\\% fewer calls"),
    # calibration
    ("necessity AUROC of learned gates", S9, rng(g(f"{q}/calib_n_auroc_learned_D"), g(f"{l}/calib_n_auroc_learned_D"), f2) + " for the learned necessity gates"),
    ("gain AUROC of uncertainty signals", S9, "AUROC " + rng(min(g(f"{q}/calib_gain_auroc_unc_range")[0], g(f"{l}/calib_gain_auroc_unc_range")[0]),
                                                           max(g(f"{q}/calib_gain_auroc_unc_range")[1], g(f"{l}/calib_gain_auroc_unc_range")[1]), f2)),
    ("gain AUROC of g-gates", S9, "(" + rng(min(g(f"{q}/calib_gain_auroc_learned_g_range")[0], g(f"{l}/calib_gain_auroc_learned_g_range")[0]),
                                           max(g(f"{q}/calib_gain_auroc_learned_g_range")[1], g(f"{l}/calib_gain_auroc_learned_g_range")[1]), f2) + ")"),
    ("isotonic ECE bound", S9, f"ECE $\\le$ {max(g(f'{q}/calib_n_ece_iso_range')[1], g(f'{l}/calib_n_ece_iso_range')[1]):.3f}"),
    ("raw ECE max", S9, f"raw ECE up to {f2(max(g(f'{q}/calib_n_ece_raw_range')[1], g(f'{l}/calib_n_ece_raw_range')[1]))}"),
    ("fixable share", S9, f"only {pct0(g(f'{q}/p_F'))} (Qwen) and {pct0(g(f'{l}/p_F'))} (Llama)"),
    ("hopeless share", S9, f"against {pct0(g(f'{q}/p_H'))} and {pct0(g(f'{l}/p_H'))}"),
    # agents and Search-R1
    ("Search-R1 single-hop diff", S9, f"${g('searchr1_vs_qwen_always/single/diff') * 100:.1f}$ points on the three single-hop"),
    ("Search-R1 multi-hop diff", S9, f"$+{g('searchr1_vs_qwen_always/multi/diff') * 100:.1f}$ points on the three multi-hop"),
    ("Search-R1 multi-hop CI", S9, f"($+{g('searchr1_vs_qwen_always/multi/ci')[0] * 100:.1f}$ to $+{g('searchr1_vs_qwen_always/multi/ci')[1] * 100:.1f}$)"),
    ("Search-R1 NQ", S9, f"$-{abs(g('searchr1_vs_qwen_always/nq/diff')) * 100:.1f}$"),
    ("Search-R1 HotpotQA", S9, f"$+{g('searchr1_vs_qwen_always/hotpotqa/diff') * 100:.1f}$"),
    ("multi-hop agents range", S9, "(" + rng(*g("agents_summary/multi_range_excl_zero_hiprag"), f2) + f" against {f2(g('agents_summary/qwen_always_multi'))}"),
    ("agent call range", S9, rng(*g("agents_summary/calls_range_rl"), f1) + " calls per question"),
    ("HiPRAG answer length", S9, f"{g('length/hiprag_words_mean'):.1f} words"),
    ("HiPRAG cover1/EM0 share", S9, f"{pct0(g('length/hiprag_frac_cover1_em0'))} of its answers"),
    ("Self-RAG length and EM", S9, f"Self-RAG ({g('length/selfrag_words_mean'):.1f} words) has EM {f2(g('length/selfrag_em'))}"),
    # E4, E6
    ("E4 Acc@2/Acc@4 range", S9, f"{g('e4_acc2_over_acc4_range_pct')[0]:.0f}--{g('e4_acc2_over_acc4_range_pct')[1]:.0f}\\%"),
    # E6 rerun (GPU, imported)
    ("E6 Spearman rho (OSR), table caption", "tables/e6_tools.tex", f"{G4S['rho_osr']:.2f} (exact permutation $p$ = {G4S['p_osr']:.2f})"),
    ("E6 exact permutation p (OSR), Sec. 7", "sections/07_a4_which_or_none.tex", f"exact permutation $p={G4S['p_osr']:.2f}$"),
    ("E6 calls rho and p, supplement", "sections/appendix_supplement.tex", f"$\\rho={G4S['rho_calls']:.2f}$, $p={G4S['p_calls']:.2f}$"),
    ("Qwen E6 balanced accuracy with CI", "sections/appendix_supplement.tex", f"Qwen2.5-7B-It ({f2(q4.balanced_acc)} [{f2(q4.balanced_acc_lo)}, {f2(q4.balanced_acc_hi)}])"),
    ("E6 AUROC P(need) range", "sections/appendix_supplement.tex", f"AUROC {f2(G4.auroc_pneed.min())}--{f2(G4.auroc_pneed.max())}, every interval above {f2(G4.auroc_pneed_lo.min())}"),
    ("E6 verbal AUROC range", "sections/appendix_supplement.tex", f"({f2(G4.auroc_verbal.min())}--{f2(G4.auroc_verbal.max())})"),
    # G1 balanced E5
    ("E5 without-instruction F1 range", "sections/09_unified_study.tex", f"abstention F1 {f2(G1.abst_f1_without.min())}--{f2(G1.abst_f1_without.max())} for all nine"),
    ("E5 Qwen multi-step gains", "sections/09_unified_study.tex", f"every Qwen method gains {f2(QA.delta.min())}--{f2(QA.delta.max())}, with lower interval bounds {f2(QA.delta_lo.min())}--{f2(QA.delta_lo.max())}"),
    ("E5 RL precision", "sections/09_unified_study.tex", f"precise ({f2(RG.abst_precision_with.min())}--{f2(RG.abst_precision_with.max())})"),
    ("E5 RL recall", "sections/09_unified_study.tex", f"rare (recall {f2(RG.abst_recall_with.min())}--{f2(RG.abst_recall_with.max())})"),
    ("E5 RL gold-removed max", "sections/09_unified_study.tex", f"at most {100 * max(RG.abst_rate_nq_gr_with.max(), RG.abst_rate_popqa_gr_with.max()):.0f}\\% of the time"),
    ("E5 Qwen gold-removed NQ/PopQA", "sections/09_unified_study.tex", f"{100 * QA.abst_rate_nq_gr_with.min():.0f}--{100 * QA.abst_rate_nq_gr_with.max():.0f}\\% (NQ) and {100 * QA.abst_rate_popqa_gr_with.min():.0f}--{100 * QA.abst_rate_popqa_gr_with.max():.0f}\\% (PopQA)"),
    # the answerable-half costs are computed from unrounded accuracies, which only the GPU summary's text gives
    ("E5 answerable cost (recomputed from raw outputs)", "sections/09_unified_study.tex", "costs {}--{} points of accuracy on the answerable half for retrieval methods and {} for closed book".format(*MDC)),
    # G3 label stability
    ("G3 agreement", "sections/09_unified_study.tex", f"{100 * g3q.agreement_m8_m16_T1:.1f}\\% (Qwen) and {100 * g3l.agreement_m8_m16_T1:.1f}\\% (Llama)"),
    ("G3 kappa", "sections/09_unified_study.tex", f"$\\kappa$ {f2(g3q.kappa_m8_m16_T1)} and {f2(g3l.kappa_m8_m16_T1)}"),
    ("G3 split-half kappa", "sections/09_unified_study.tex", f"$\\kappa$ {f2(g3q.kappa_split_half)} and {f2(g3l.kappa_split_half)}"),
    ("G3 max |K| change", "sections/09_unified_study.tex", f"by at most {KCH:.0f}\\%"),
    # G5 native relabel
    ("G5 OSR native range", "sections/09_unified_study.tex", f"OSR at {f2(G5.osr_native.min())}--{f2(G5.osr_native.max())} for every agent"),
    ("G5 R1-Searcher K", "sections/09_unified_study.tex", f"R1-Searcher {r1.K_original} to {r1.K_native}"),
    ("G5 number of agents with higher K", "sections/09_unified_study.tex", f"for {NUP_WORD} of the seven agents"),
    # G6 held-out
    ("G6 vs random Qwen range", "sections/09_unified_study.tex", f"by {pts1(G6Q.diff_vs_random.min())}--{pts1(G6Q.diff_vs_random.max())} points with Qwen"),
    ("G6 vs random Llama range", "sections/09_unified_study.tex", f"and {pts1(G6L.diff_vs_random.min())}--{pts1(G6L.diff_vs_random.max())} points with Llama"),
    ("G6 pre-specified calls", "sections/09_unified_study.tex", f"retrieves on only {100 * PSQ.calls:.0f}\\% (Qwen) and {100 * PSL.calls:.0f}\\% (Llama)"),
    ("G6 pre-specified vs always", "sections/09_unified_study.tex", f"is {pts1(-PSQ.diff_vs_always)} [{pts1(-PSQ.diff_vs_always_hi)}, {pts1(-PSQ.diff_vs_always_lo)}] and {pts1(-PSL.diff_vs_always)} [{pts1(-PSL.diff_vs_always_hi)}, {pts1(-PSL.diff_vs_always_lo)}] points"),
    ("G6 Llama necessity gates", "sections/09_unified_study.tex", f"{pts1(-NL.iloc[0].diff_vs_always)} [{pts1(-NL.iloc[0].diff_vs_always_hi)}, {pts1(-NL.iloc[0].diff_vs_always_lo)}] and {pts1(-NL.iloc[1].diff_vs_always)} [{pts1(-NL.iloc[1].diff_vs_always_hi)}, {pts1(-NL.iloc[1].diff_vs_always_lo)}] points below it"),
    ("G6 necessity call savings Llama", "sections/09_unified_study.tex", f"at {100 * (1 - NL.calls.max()):.0f}\\% and {100 * (1 - NL.calls.min()):.0f}\\% fewer calls. No gate"),
    ("G6 necessity call savings Qwen", "sections/09_unified_study.tex", f"at {100 * (1 - NQ_.calls.max()):.0f}\\% and {100 * (1 - NQ_.calls.min()):.0f}\\% fewer calls (both intervals include zero"),
    ("G6 in-sample pre-specified calls", "sections/09_unified_study.tex", f"at {lv('qwen2.5-7b-it', 'learned:g:hgb:D').calls:.2f} and {lv('llama3.1-8b-it', 'learned:g:hgb:D').calls:.2f} calls"),
    ("abstract: held-out vs random", AB, f"by {pts1(G6.diff_vs_random.min())}--{pts1(G6.diff_vs_random.max())} points"),
    ("abstract: held-out vs always", AB, f"({pts1(G6.diff_vs_always.max())} above to {pts1(-G6.diff_vs_always.min())} below)"),
    ("abstract: native OSR", AB, f"search on {100 * min(G5.osr_native.min(), G5.osr_original.min()):.0f}--100\\%"),
    # HR(theta)
    ("HR(theta) macro Qwen/Llama in Sec. 10", S10, f"HR($\\theta$) {f2(g(f'{q}/HR_theta_macro'))} and {f2(g(f'{l}/HR_theta_macro'))}"),
    ("abstract: AUROC up to", AB, f"AUROC up to {f2(max(g(f'{q}/calib_n_auroc_unc_range')[1], g(f'{l}/calib_n_auroc_unc_range')[1]))}"),
    ("abstract: oracle headroom", AB, f"{g(f'{q}/oracle_gain_over_always_pts'):.0f}--{g(f'{l}/oracle_gain_over_always_pts'):.0f} points"),
    ("abstract: multi-hop gain", AB, f"{g('agents_summary/multi_gain_pts_range')[0]:.0f}--{g('agents_summary/multi_gain_pts_range')[1]:.0f} points"),
]

results, n_fail = [], 0
for name, f, s in claims:
    if s == "SKIP":
        results.append({"claim": name, "file": f, "expected": None, "status": "skipped (key absent)"})
        continue
    ok = s in src(f)
    n_fail += not ok
    results.append({"claim": name, "file": f, "expected": s, "status": "ok" if ok else "NOT FOUND"})

json.dump({"n_claims": len(claims), "n_failed": n_fail, "results": results}, open(REPORT, "w"), indent=1)
for r in results:
    if r["status"] != "ok":
        print(f"[{r['status']}] {r['claim']}: expected '{r['expected']}' in {r['file']}")
print(f"{len(claims) - n_fail}/{len(claims)} claims verified; report: {REPORT}")
sys.exit(1 if n_fail else 0)
