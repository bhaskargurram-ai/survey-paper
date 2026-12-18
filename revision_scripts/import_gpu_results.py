"""Import the v5 GPU results (author-run on RunPod, 18 Dec 2026) from the results summary into CSV files,
and check them for internal consistency and against the E1 outputs.

The summary was produced by the author's make_tables_v5_gpu.py from the raw run files; those raw files
were not available to this script, so values are imported as reported and only checked, not recomputed.

usage: python import_gpu_results.py RESULTS_MD OUT_DIR
writes OUT_DIR/gpu_v5/{g1,g3,g4,g5,g6}.csv, g4_spearman.json and import_checks.json
"""
import json, os, re, sys
import pandas as pd

MD, OUT = sys.argv[1:3]
D = os.path.join(OUT, "gpu_v5"); os.makedirs(D, exist_ok=True)
text = open(MD, encoding="utf-8").read()


def section(title):
    i = text.index(title); j = text.find("\n## ", i + 1)
    return text[i: j if j > 0 else len(text)]


def table(sec):
    rows = [l for l in sec.splitlines() if l.startswith("|")]
    hdr = [c.strip() for c in rows[0].strip("|").split("|")]
    body = [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]]
    return pd.DataFrame(body, columns=hdr)


num = lambda s: float(re.sub(r"[^\d.\-+]", "", s.replace("−", "-")))
pair = lambda s: [num(x) for x in re.split(r"\s*(?:→|/)\s*", s)]
ci = lambda s: [num(x) for x in re.search(r"\[([^\]]+)\]", s).group(1).split(",")]
head = lambda s: num(s.split("[")[0])
pct = lambda s: [float(x) / 100 for x in re.findall(r"([\d.]+)%", s)]
checks = []

# ---------------- G1
t = table(section("## G1"))
g1 = pd.DataFrame({"method": t.Method, "abst_f1_without": t["Abst-F1 w/o"].map(num), "abst_f1_with": t["Abst-F1 w/"].map(num),
                   "delta": t["Δ [95% CI]"].map(head), "delta_lo": t["Δ [95% CI]"].map(lambda s: ci(s)[0]), "delta_hi": t["Δ [95% CI]"].map(lambda s: ci(s)[1]),
                   "abst_precision_with": t["Abst P / R (w/)"].map(lambda s: pair(s)[0]), "abst_recall_with": t["Abst P / R (w/)"].map(lambda s: pair(s)[1]),
                   "calls_unans_without": t["Calls on unans. w/o → w/"].map(lambda s: pair(s)[0]), "calls_unans_with": t["Calls on unans. w/o → w/"].map(lambda s: pair(s)[1]),
                   "acc_answerable_without": t["Acc answerable w/o → w/"].map(lambda s: pair(s)[0]), "acc_answerable_with": t["Acc answerable w/o → w/"].map(lambda s: pair(s)[1]),
                   "abst_rate_nq_gr_without": t["Abst rate NQ g.r. w/o → w/"].map(lambda s: pct(s)[0]), "abst_rate_nq_gr_with": t["Abst rate NQ g.r. w/o → w/"].map(lambda s: pct(s)[1]),
                   "abst_rate_popqa_gr_without": t["Abst rate PopQA g.r. w/o → w/"].map(lambda s: pct(s)[0]), "abst_rate_popqa_gr_with": t["Abst rate PopQA g.r. w/o → w/"].map(lambda s: pct(s)[1])})
g1["group"] = ["baseline", "baseline", "multi-step", "multi-step", "multi-step", "rl-agent", "rl-agent", "rl-agent", "rl-agent"]
g1.to_csv(os.path.join(D, "g1.csv"), index=False)
d = (g1.abst_f1_with - g1.abst_f1_without - g1.delta).abs()
checks.append(dict(check="G1: delta = F1(w/) - F1(w/o) within rounding (0.015)", max_abs_err=float(d.max()), ok=bool(d.max() <= 0.015)))
checks.append(dict(check="G1: F1(w/) = 2PR/(P+R) within rounding (0.015)", max_abs_err=float((2 * g1.abst_precision_with * g1.abst_recall_with / (g1.abst_precision_with + g1.abst_recall_with) - g1.abst_f1_with).abs().max()),
                   ok=bool((2 * g1.abst_precision_with * g1.abst_recall_with / (g1.abst_precision_with + g1.abst_recall_with) - g1.abst_f1_with).abs().max() <= 0.015)))
checks.append(dict(check="G1: point estimate inside its CI", ok=bool(((g1.delta >= g1.delta_lo - 1e-9) & (g1.delta <= g1.delta_hi + 1e-9)).all())))

# ---------------- G3
t = table(section("## G3"))
kau = lambda s: [int(x) for x in s.split("/")]
rows = []
for _, r in t.iterrows():
    k8, k16, k07 = kau(r["K/A/U m=8, T=1 (paper)"]), kau(r["K/A/U m=16, T=1"]), kau(r["K/A/U m=16, T=0.7"])
    rows.append(dict(reader=r.Reader, K_m8_T1=k8[0], A_m8_T1=k8[1], U_m8_T1=k8[2], K_m16_T1=k16[0], A_m16_T1=k16[1], U_m16_T1=k16[2],
                     K_m16_T07=k07[0], A_m16_T07=k07[1], U_m16_T07=k07[2], agreement_m8_m16_T1=num(r["Agreement m8 vs m16 (T=1)"]) / 100,
                     kappa_m8_m16_T1=head(r["κ m8 vs m16, T=1"].replace("(", "[").replace(")", "]")),
                     kappa_m8_m16_T1_range=r["κ m8 vs m16, T=1"].split("(")[1].rstrip(")") if "(" in r["κ m8 vs m16, T=1"] else "",
                     kappa_m8_m16_T07=num(r["κ m8 vs m16, T=0.7"]), kappa_split_half=num(r["κ split-half (two m=8 draws)"]), kappa_T07_vs_T1=num(r["κ T=0.7 vs T=1"])))
g3 = pd.DataFrame(rows); g3.to_csv(os.path.join(D, "g3.csv"), index=False)
checks.append(dict(check="G3: K+A+U = 3000 in every labelling", ok=bool(all(sum(r[[f"{c}_{s}" for c in 'KAU']]) == 3000 for _, r in g3.iterrows() for s in ['m8_T1', 'm16_T1', 'm16_T07']))))
H = json.load(open(os.path.join(OUT, "headline_numbers.json")))
for m, s in [("Qwen2.5-7B-It", "qwen"), ("Llama-3.1-8B-It", "llama")]:
    r = g3[g3.reader == m].iloc[0]
    checks.append(dict(check=f"G3: paper's m=8 K/A shares match E1 headline ({s})", K_share=r.K_m8_T1 / 3000, E1_p_K=H[s]["p_K"], A_share=r.A_m8_T1 / 3000, E1_p_A=H[s]["p_A"],
                       ok=bool(abs(r.K_m8_T1 / 3000 - H[s]["p_K"]) < 0.001 and abs(r.A_m8_T1 / 3000 - H[s]["p_A"]) < 0.001)))

# ---------------- G4
t = table(section("## G4"))
g4 = pd.DataFrame({"model": t.Model, "call_rate": t["Call rate"].map(num), "over_call": t["Over-call"].map(num), "under_call": t["Under-call"].map(num),
                   "decision_acc": t["Dec. acc"].map(num), "balanced_acc": t["Bal. acc [95% CI]"].map(head),
                   "balanced_acc_lo": t["Bal. acc [95% CI]"].map(lambda s: ci(s)[0]), "balanced_acc_hi": t["Bal. acc [95% CI]"].map(lambda s: ci(s)[1]),
                   "macro_f1": t["Macro-F1"].map(num), "call_f1": t["Call F1"].map(num), "bfcl_over_call": t["BFCL over-call"].map(num),
                   "auroc_pneed": t["AUROC P(need) [95% CI]"].map(head), "auroc_pneed_lo": t["AUROC P(need) [95% CI]"].map(lambda s: ci(s)[0]),
                   "auroc_pneed_hi": t["AUROC P(need) [95% CI]"].map(lambda s: ci(s)[1]), "auroc_verbal": t["AUROC verbal"].map(num), "e2_osr": t["E2 OSR"].map(num)})
g4.to_csv(os.path.join(D, "g4.csv"), index=False)
bal = 1 - (g4.over_call + g4.under_call) / 2
checks.append(dict(check="G4: balanced acc = 1 - (over-call + under-call)/2 within rounding (0.015)", max_abs_err=float((bal - g4.balanced_acc).abs().max()),
                   ok=bool((bal - g4.balanced_acc).abs().max() <= 0.015)))
sp = re.search(r"Spearman ρ, E2 OSR vs When2Call over-calling: ([\-\d.]+) \(exact permutation p = ([\d.]+)\); E1 calls/question vs over-calling: ([\-\d.]+) \(p = ([\d.]+)\); n = (\d+)", text)
g4s = dict(rho_osr=float(sp.group(1)), p_osr=float(sp.group(2)), rho_calls=float(sp.group(3)), p_calls=float(sp.group(4)), n=int(sp.group(5)))
json.dump(g4s, open(os.path.join(D, "g4_spearman.json"), "w"), indent=1)

# ---------------- G5
t = table(section("## G5"))
g5 = pd.DataFrame([dict(agent=r.Agent, **{f"{c}_original": v for c, v in zip("KAU", kau(r["K/A/U original"]))}, **{f"{c}_native": v for c, v in zip("KAU", kau(r["K/A/U native"]))},
                        greedy_acc_original=num(r["Greedy acc original"]), greedy_acc_native=num(r["Greedy acc native"]), osr_original=num(r["OSR original"]), osr_native=num(r["OSR native"]))
                   for _, r in t.iterrows()])
g5.to_csv(os.path.join(D, "g5.csv"), index=False)
checks.append(dict(check="G5: K+A+U = 3000 for every agent and labelling", ok=bool(((g5.K_original + g5.A_original + g5.U_original) == 3000).all() and ((g5.K_native + g5.A_native + g5.U_native) == 3000).all())))
checks.append(dict(check="G5: original OSR within E1 range of RL agents", osr_range=[float(g5.osr_original.min()), float(g5.osr_original.max())], E1_range=H["agents_summary"]["osr_range_rl"],
                   ok=bool(g5.osr_original.min() >= H["agents_summary"]["osr_range_rl"][0] - 0.005 and g5.osr_original.max() <= H["agents_summary"]["osr_range_rl"][1] + 0.005)))

# ---------------- G6
t = table(section("## G6"))
g6 = pd.DataFrame({"reader": t.Reader, "gate": t.Gate, "pre_specified": t.Gate.str.contains("pre-specified"),
                   "closed_book_acc": t["Closed-book acc"].map(num), "always_acc": t["Always-retrieve acc"].map(num),
                   "acc": t["Gate acc [95% CI]"].map(head), "acc_lo": t["Gate acc [95% CI]"].map(lambda s: ci(s)[0]), "acc_hi": t["Gate acc [95% CI]"].map(lambda s: ci(s)[1]),
                   "calls": t["Call rate"].map(num), "diff_vs_always": t["Δ vs always [95% CI]"].map(head), "diff_vs_always_lo": t["Δ vs always [95% CI]"].map(lambda s: ci(s)[0]),
                   "diff_vs_always_hi": t["Δ vs always [95% CI]"].map(lambda s: ci(s)[1]), "random_matched": t["Random, matched acc"].map(num),
                   "diff_vs_random": t["Δ vs random [95% CI]"].map(head), "diff_vs_random_lo": t["Δ vs random [95% CI]"].map(lambda s: ci(s)[0]),
                   "diff_vs_random_hi": t["Δ vs random [95% CI]"].map(lambda s: ci(s)[1])})
g6.to_csv(os.path.join(D, "g6.csv"), index=False)
e1 = (g6.acc - g6.always_acc - g6.diff_vs_always).abs(); e2 = (g6.acc - g6.random_matched - g6.diff_vs_random).abs()
checks.append(dict(check="G6: diff vs always and vs random = acc differences within rounding (0.0015)", max_abs_err=float(max(e1.max(), e2.max())), ok=bool(max(e1.max(), e2.max()) <= 0.0015)))
rm = g6.closed_book_acc + g6.calls * (g6.always_acc - g6.closed_book_acc)
checks.append(dict(check="G6 (information only): pooled-rate approximation of the matched random gate; not checkable exactly "
                         "because the gate's per-dataset call rates are not in the summary", max_abs_gap=float((rm - g6.random_matched).abs().max()),
                   ok=True, informational=True))
json.dump(checks, open(os.path.join(D, "import_checks.json"), "w"), indent=1, default=float)
for c in checks: print(("OK  " if c["ok"] else "FAIL") + "  " + c["check"], {k: v for k, v in c.items() if k not in ("check", "ok")})
