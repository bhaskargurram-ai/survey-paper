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
    ("abstract: learned gates savings", AB, f"{100 * EQD.call_saving_vs_always.min():.0f}--{100 * EQD.call_saving_vs_always.max():.0f}\\% fewer calls"),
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
    ("E6 Spearman rho (OSR), table caption", "tables/e6_tools.tex", f"{E6['spearman']['osr_exact']['rho']:.2f} (exact permutation $p$ = {E6['spearman']['osr_exact']['p_exact_perm_two_sided']:.2f}"),
    ("E6 exact permutation p (OSR), Sec. 7", "sections/07_a4_which_or_none.tex",
     f"exact permutation $p={E6['spearman']['osr_exact']['p_exact_perm_two_sided']:.2f}$"),
    ("E6 calls rho and p, table caption", "tables/e6_tools.tex", f"{E6['spearman']['calls_exact']['rho']:.2f} ($p_\\text{{exact}}$ = {E6['spearman']['calls_exact']['p_exact_perm_two_sided']:.2f})"),
    ("Qwen E6 balanced accuracy", "tables/e6_tools.tex", f2(g("e6_derived/qwen2.5-7b-it/balanced_acc"))),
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
