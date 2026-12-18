"""Propagate the LLM-judge audit rates into HR(theta), RH(pi) and the E1 leaderboard.

usage: python audit_robustness.py OUT_DIR
reads  OUT/audits_judged/*.csv, OUT/frames/e1_policy_frames.pkl, OUT/headline_numbers.json
writes OUT/audit_rates.csv, OUT/audit_hr_adjusted.csv, OUT/audit_leaderboard_adjusted.csv,
       OUT/audit_robustness.json

The judge is an LLM (see audit_labels_llm_judge.py); all adjusted numbers are LLM-judge adjusted.
Rates use UNSURE excluded (point) and UNSURE counted as the unfavourable / favourable class (bounds).
Uncertainty in audit rates: Jeffreys Beta(0.5,0.5) posterior draws (4,000), propagated by Monte Carlo.
Question-level sampling uncertainty is not added (it is reported in the main tables).
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats

OUT = sys.argv[1]
J = os.path.join(OUT, "audits_judged")
H = json.load(open(os.path.join(OUT, "headline_numbers.json")))
rng = np.random.default_rng(2026)
ND = 4000


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def beta_draw(k, n):
    return rng.beta(k + 0.5, n - k + 0.5, ND)


rates, res = [], {}
# ---------------------------------------------------------------- HR flips
hr = pd.read_csv(os.path.join(J, "audit_hr_flips_llm_judge.csv"))
hr["group"] = np.where(hr.method == "single_rag", "reader_single_call", np.where(hr.method == "prompted_searchr1", "reader_prompted_agent", "rl_agent"))
for g, x in list(hr.groupby("group")) + [("all", hr)]:
    n = len(x); c = x.llm_judge_class.value_counts()
    T, U, G, S, C = (int(c.get(k, 0)) for k in "TUGSC")
    lo, hi = wilson(T, n)
    rates.append(dict(audit="hr_flips", group=g, n=n, T=T, S=S, C=C, G=G, U=U, true_harm_strict=T / n, true_harm_lenient=(T + U + G) / n,
                      ci_lo=lo, ci_hi=hi, string_match_error=(S + C) / n))
R = pd.DataFrame(rates)

adj = []
for model, short in [("qwen2.5-7b-it", "qwen"), ("llama3.1-8b-it", "llama")]:
    x = hr[(hr.model == model) & (hr.method == "single_rag")]
    xr = hr[hr.method == "single_rag"]  # pooled reader rows (more stable)
    n, T = len(xr), int((xr.llm_judge_class == "T").sum())
    TUG = int(xr.llm_judge_class.isin(["T", "U", "G"]).sum())
    hrt = H[short]["HR_theta_macro"]
    d = hrt * beta_draw(T, n)
    adj.append(dict(quantity="HR(theta) macro", model=model, reported=hrt, n_audit_rows_pooled_readers=n, n_audit_rows_this_reader=len(x),
                    p_true_harm_strict=T / n, p_true_harm_lenient=TUG / n, adjusted_strict=hrt * T / n, adjusted_lenient=hrt * TUG / n,
                    adjusted_strict_lo=float(np.quantile(d, .025)), adjusted_strict_hi=float(np.quantile(d, .975))))
xa = hr[hr.group == "rl_agent"]; n, T = len(xa), int((xa.llm_judge_class == "T").sum()); TUG = int(xa.llm_judge_class.isin(["T", "U", "G"]).sum())
rh_lo, rh_hi = H["agents_summary"]["rh_range_rl"] if "rh_range_rl" in H.get("agents_summary", {}) else (0.107, 0.222)
adj.append(dict(quantity="RH(pi) range, RL agents", model="7 RL agents", reported=f"{rh_lo:.3f}-{rh_hi:.3f}", n_audit_rows_pooled_readers=n,
                p_true_harm_strict=T / n, p_true_harm_lenient=TUG / n, adjusted_strict=f"{rh_lo * T / n:.3f}-{rh_hi * T / n:.3f}",
                adjusted_lenient=f"{rh_lo * TUG / n:.3f}-{rh_hi * TUG / n:.3f}"))
A = pd.DataFrame(adj)

# ---------------------------------------------------------------- match disagreements
md = pd.read_csv(os.path.join(J, "audit_match_disagreements_llm_judge.csv"))
md["group"] = np.where(md.model.isin(["hiprag-7b", "selfrag-7b"]), md.model, "other")
mr = []
for (s, g), x in md.groupby(["stratum", "group"]):
    c = x.llm_judge_correct.value_counts(); Y, N_, Un = int(c.get("YES", 0)), int(c.get("NO", 0)), int(c.get("UNSURE", 0))
    mr.append(dict(audit="match", stratum=s, group=g, n=len(x), YES=Y, NO=N_, UNSURE=Un, p_yes=Y / max(Y + N_, 1),
                   p_yes_lo_bound=Y / len(x), p_yes_hi_bound=(Y + Un) / len(x)))
for s, x in md.groupby("stratum"):
    c = x.llm_judge_correct.value_counts(); Y, N_, Un = int(c.get("YES", 0)), int(c.get("NO", 0)), int(c.get("UNSURE", 0))
    lo, hi = wilson(Y, Y + N_)
    mr.append(dict(audit="match", stratum=s, group="all", n=len(x), YES=Y, NO=N_, UNSURE=Un, p_yes=Y / max(Y + N_, 1), ci_lo=lo, ci_hi=hi,
                   p_yes_lo_bound=Y / len(x), p_yes_hi_bound=(Y + Un) / len(x)))
fm = md[md.llm_judge_failure_mode.notna() & (md.llm_judge_failure_mode != "")].llm_judge_failure_mode.value_counts().to_dict()
M = pd.DataFrame(mr)


def cnt(stratum, group):
    x = md[(md.stratum == stratum) & ((md.group == group) if group != "all" else True)]
    c = x.llm_judge_correct.value_counts(); return int(c.get("YES", 0)), int(c.get("YES", 0)) + int(c.get("NO", 0)), int(c.get("UNSURE", 0)), len(x)


p10 = {g: cnt("cover1_em0", g) for g in ["hiprag-7b", "selfrag-7b", "other"]}
p00 = cnt("cover0_em0", "all")
p11 = cnt("cover1_em1", "all")
draw10 = {g: beta_draw(k, n) for g, (k, n, _, _) in p10.items()}
draw00 = beta_draw(p00[0], p00[1]); draw11 = beta_draw(p11[0], p11[1])

# ---------------------------------------------------------------- leaderboard adjustment
F = pd.read_pickle(os.path.join(OUT, "frames", "e1_policy_frames.pkl"))
F = F[F.kind.isin(["base", "agent"]) & (F.policy != "closed_book") | (F.policy == "closed_book") & (F.kind == "base")]
rows = []
for (model, pol), x in F.groupby(["model", "policy"]):
    g = model if model in ("hiprag-7b", "selfrag-7b") else "other"
    per = []
    for ds, y in x.groupby("dataset"):
        n = len(y); n11 = int(((y.acc == 1) & (y.em == 1)).sum()); n10 = int(((y.acc == 1) & (y.em == 0)).sum()); n0 = int((y.acc == 0).sum())
        per.append((ds, n, n11, n10, n0, y.acc.mean(), y.em.mean()))
    P = pd.DataFrame(per, columns=["ds", "n", "n11", "n10", "n0", "cover", "em"])
    k10, nn10, u10, _ = p10[g]
    pt = (P.n11 * (p11[0] / p11[1]) + P.n10 * (k10 / nn10) + P.n0 * (p00[0] / p00[1])) / P.n
    lo = (P.n11 * (p11[0] / p11[3]) + P.n10 * (k10 / p10[g][3]) + P.n0 * (p00[0] / p00[3])) / P.n            # UNSURE -> wrong
    hi = (P.n11 * ((p11[0] + p11[2]) / p11[3]) + P.n10 * ((k10 + u10) / p10[g][3]) + P.n0 * ((p00[0] + p00[2]) / p00[3])) / P.n
    mc = ((P.n11.values[:, None] * draw11 + P.n10.values[:, None] * draw10[g] + P.n0.values[:, None] * draw00) / P.n.values[:, None]).mean(0)
    single = P[P.ds.isin(["nq", "triviaqa", "popqa"])]; multi = P[~P.ds.isin(["nq", "triviaqa", "popqa"])]
    def adj_of(Q):
        return float(((Q.n11 * (p11[0] / p11[1]) + Q.n10 * (k10 / nn10) + Q.n0 * (p00[0] / p00[1])) / Q.n).mean())
    rows.append(dict(model=model, policy=pol, match_group=g, cover_acc=P.cover.mean(), em=P.em.mean(), judge_adj=pt.mean(),
                     judge_adj_lo_unsure=lo.mean(), judge_adj_hi_unsure=hi.mean(),
                     judge_adj_ci_lo=float(np.quantile(mc, .025)), judge_adj_ci_hi=float(np.quantile(mc, .975)),
                     cover_single=single.cover.mean(), cover_multi=multi.cover.mean(), adj_single=adj_of(single), adj_multi=adj_of(multi)))
L = pd.DataFrame(rows).sort_values("cover_acc", ascending=False)
L["rank_cover"] = L.cover_acc.rank(ascending=False); L["rank_adj"] = L.judge_adj.rank(ascending=False)
rho = stats.spearmanr(L.cover_acc, L.judge_adj).correlation
q_always = L[(L.model == "qwen2.5-7b-it") & (L.policy == "single_rag")].iloc[0]
sr1 = L[(L.model == "searchr1-7b")].iloc[0]
agents = L[L.model.isin(["searchr1-7b", "r1searcher-7b", "research-7b", "asearcher-7b", "stepsearch-7b"])]  # same set as the paper's 12-16 point range (excl. ZeroSearch, HiPRAG)
res.update(dict(
    judge="LLM-judge: Claude Opus 5.5 (single judge; 0 human annotators)",
    n_rows=dict(hr_flips=len(hr), match=len(md), gold_removed=60),
    hr_class_counts=hr.llm_judge_class.value_counts().to_dict(), hr_search_failure=hr[hr.llm_judge_class == "T"].llm_judge_search_failure.value_counts().to_dict(),
    match_failure_modes=fm,
    spearman_cover_vs_adjusted_all_methods=rho, n_methods=len(L),
    searchr1_minus_qwen_always_single=dict(cover=sr1.cover_single - q_always.cover_single, adjusted=sr1.adj_single - q_always.adj_single),
    searchr1_minus_qwen_always_multi=dict(cover=sr1.cover_multi - q_always.cover_multi, adjusted=sr1.adj_multi - q_always.adj_multi),
    rl_agents_minus_qwen_always_multi_adj=[float(agents.adj_multi.min() - q_always.adj_multi), float(agents.adj_multi.max() - q_always.adj_multi)],
    rl_agents_minus_qwen_always_single_adj=[float(agents.adj_single.min() - q_always.adj_single), float(agents.adj_single.max() - q_always.adj_single)],
    hiprag=dict(cover=float(L[L.model == "hiprag-7b"].cover_acc.iloc[0]), adjusted=float(L[L.model == "hiprag-7b"].judge_adj.iloc[0]),
                rank_cover=float(L[L.model == "hiprag-7b"].rank_cover.iloc[0]), rank_adj=float(L[L.model == "hiprag-7b"].rank_adj.iloc[0])),
    max_abs_rank_change=float((L.rank_cover - L.rank_adj).abs().max()),
))
# K-label exposure: share of known (K) questions whose greedy closed-book answer is cover=1 but EM=0 (readers)
K = pd.read_pickle(os.path.join(OUT, "frames", "e1_policy_frames.pkl"))
K = K[(K.policy == "closed_book") & (K.kind == "base") & (K.label == "K")]
res["K_greedy_cb_cover1_em0_share"] = {m: float(((x.acc == 1) & (x.em == 0)).mean()) for m, x in K.groupby("model")}
res["K_greedy_cb_cover1_em0_share_x_FP_rate"] = {m: v * (1 - p10["other"][0] / p10["other"][1]) for m, v in res["K_greedy_cb_cover1_em0_share"].items()}
R.to_csv(os.path.join(OUT, "audit_rates_hr.csv"), index=False)
M.to_csv(os.path.join(OUT, "audit_rates_match.csv"), index=False)
A.to_csv(os.path.join(OUT, "audit_hr_adjusted.csv"), index=False)
L.to_csv(os.path.join(OUT, "audit_leaderboard_adjusted.csv"), index=False)
json.dump(res, open(os.path.join(OUT, "audit_robustness.json"), "w"), indent=1, default=float)
print(R.to_string()); print(M[M.group == "all"].to_string()); print(M[M.stratum == "cover1_em0"].to_string()); print(A.to_string())
print(L[["model", "policy", "cover_acc", "em", "judge_adj", "judge_adj_ci_lo", "judge_adj_ci_hi", "rank_cover", "rank_adj"]].to_string())
print(json.dumps(res, indent=1, default=float))
