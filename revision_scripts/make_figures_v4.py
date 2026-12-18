"""Regenerate all v4 figures from revision_outputs/ and the released runs (vector PDF).
Usage: python make_figures_v4.py RUNS_DIR FRAMES_DIR OUTPUTS_DIR FIG_DIR"""
import glob as _glob, os, pathlib, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}

sys.path.insert(0, os.path.dirname(__file__))
from searchcal_lib import DATASETS, AGENTS, READERS, frontier_auc  # noqa
import an_stats  # noqa

RUNS, FR, OUT, FIG = sys.argv[1:5]
os.makedirs(FIG, exist_ok=True)
apply_figure_style(sizes=(8, 7, 7))
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Nimbus Roman", "Times", "DejaVu Serif"]
plt.rcParams["pdf.fonttype"] = 42
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, YEL, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#7F7F7F"
M = pd.read_csv(os.path.join(OUT, "s3_main_metrics_with_ci.csv"))
F = pd.read_pickle(os.path.join(FR, "e1_policy_frames.pkl"))
FE = pd.read_pickle(os.path.join(FR, "e1_reader_features.pkl")).sort_values(["model", "dataset", "id"]).reset_index(drop=True)
LG = pd.read_pickle(os.path.join(OUT, "s2_learned_gate_oof.pkl"))
RC = pd.read_csv(os.path.join(OUT, "s3_random_curve_10seeds.csv"))
AGN = {m: v[1] for m, v in AGENTS.items()}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mrow(model, pol):
    return M[(M.model == model) & (M.policy == pol)].iloc[0]


def save(fig, name, width):
    p = os.path.join(FIG, name)
    fig.savefig(p)
    r = check_figure(fig, p, final_width_in=width, min_pt=6.5)
    plt.close(fig)
    print("saved", p, r if r else "")


# ------------------------------------------------------------------ teaser
def teaser():
    model = "qwen2.5-7b-it"
    fig, ax = plt.subplots(figsize=(4.1, 2.75))
    rc = RC[RC.model == model]
    ax.fill_between(rc.rate, rc.acc_mean - 1.96 * rc.acc_sd, rc.acc_mean + 1.96 * rc.acc_sd, color=GREY, alpha=0.25, lw=0)
    ax.plot(rc.rate, rc.acc_mean, color=GREY, lw=0.9, label="random gate (10 seeds, mean $\\pm$1.96 SD)")
    pts = [("closed_book", "o", BLUE), ("single_rag", "o", BLUE), ("gate:mean_logprob", "D", SKY), ("gate:verbal_conf", "D", SKY),
           ("gate:consistency", "D", SKY), ("learned:g:hgb:D", "^", GREEN), ("learned:n:hgb:D", "v", GREEN)]
    for pol, mk, col in pts:
        r = mrow(model, pol)
        ax.errorbar(r.calls, r.acc, yerr=[[r.acc - r.acc_lo], [r.acc_hi - r.acc]], fmt=mk, ms=4.2, color=col, mec="white", mew=0.5, elinewidth=0.7, capsize=0, zorder=4)
    for pol, t_, dx, dy in [("closed_book", "closed book", 6, 0), ("single_rag", "always retrieve", 5, -8)]:
        r = mrow(model, pol)
        ax.annotate(t_, (r.calls, r.acc), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=7)
    r = mrow(model, "gate:oracle")
    ax.errorbar(r.calls, r.acc, yerr=[[r.acc - r.acc_lo], [r.acc_hi - r.acc]], fmt="*", ms=8, mfc="white", mec=BLUE, color=BLUE, elinewidth=0.7, zorder=5)
    ax.annotate("oracle gate\n(privileged upper bound)", (r.calls, r.acc), xytext=(4, 13), textcoords="offset points", ha="center", fontsize=7)
    for m, nm in AGN.items():
        if m == "selfrag-7b":
            continue
        g = F[(F.model == m) & (F.policy == AGENTS[m][0])]
        acc = g.groupby("dataset").acc.mean().mean()
        calls = g.groupby("dataset").calls.mean().mean()
        lo, hi = wilson(acc, len(g))
        hollow = m == "hiprag-7b"
        ax.errorbar(calls, acc, yerr=[[acc - lo], [hi - acc]], fmt="s", ms=4.2, mfc="white" if hollow else ORANGE, mec=ORANGE, color=ORANGE, elinewidth=0.7, zorder=4)
        if hollow:
            ax.annotate("HiPRAG: 45-word answers,\ncover match inflated (EM 0.00)", (calls, acc), xytext=(8, 0), textcoords="offset points", va="center", fontsize=6.5, color="#6B6B6B")
    h = [plt.Line2D([], [], color=GREY, lw=0.9), plt.Line2D([], [], marker="D", ls="", color=SKY, ms=4),
         plt.Line2D([], [], marker="^", ls="", color=GREEN, ms=4), plt.Line2D([], [], marker="s", ls="", color=ORANGE, ms=4)]
    ax.legend(h, ["random gate, 10 seeds (mean $\\pm$1.96 SD)", "uncertainty gates", "learned gates (realisable)", "RL search agents (Qwen2.5-7B family)"],
              loc="lower right", fontsize=6.5, handlelength=1.4)
    ax.set_xlabel("Search calls per question")
    ax.set_ylabel("Accuracy (cover match)")
    ax.set_xlim(-0.12, 3.35)
    ax.set_ylim(0.19, 0.58)
    save(fig, "teaser.pdf", 4.1)


# ------------------------------------------------------------------ pareto per dataset
def pareto(ds):
    model = "qwen2.5-7b-it"
    fm = FE[FE.model == model]
    g = fm[fm.dataset == ds]
    n = len(g)
    fig, ax = plt.subplots(figsize=(3.2, 3.3))
    # random band per dataset (10 seeds)
    rates = np.linspace(0, 1, 21)
    accs = []
    for s in range(10):
        rng = np.random.default_rng(1000 + s)
        row = []
        for rho in rates:
            r = np.zeros(n, bool)
            r[rng.choice(n, int(round(rho * n)), replace=False)] = True
            row.append(np.where(r, g.rag_acc, g.cb_acc).mean())
        accs.append(row)
    accs = np.array(accs)
    ax.fill_between(rates, accs.min(0), accs.max(0), color=GREY, alpha=0.3, lw=0, label="random gate (10 seeds, range)")
    curves = [("mean-logprob gate", g.mean_logprob.values, SKY, "-"), ("verbal-conf. gate", g.verbal_conf.values, SKY, ":")]
    for p, col, ls in [("learned:n:hgb:D", GREEN, "-")]:
        sc = LG["store"][(model, p)]["score"][fm.dataset.values == ds]
        curves.append(("learned gate (necessity)", -sc, col, ls))
    for name, s, col, ls in curves:
        mats = an_stats.gate_curve_matrix({ds: np.nan_to_num(s)})
        D = mats[ds]
        a = (D * g.rag_acc.values + (1 - D) * g.cb_acc.values).mean(1)
        c = D.mean(1)
        o = np.argsort(c)
        ax.plot(c[o], a[o], color=col, ls=ls, lw=1.1, label=name)
    gg = F[(F.model == model) & (F.dataset == ds)]
    for pol, mk, lab in [("ircot", "P", "IRCoT"), ("flare@0.5", "X", "FLARE"), ("dragin_lite@1.0", "h", "DRAGIN-lite"), ("prompted_searchr1", "p", "prompted agent")]:
        x = gg[gg.policy == pol]
        a, c = x.acc.mean(), x.calls.mean()
        lo, hi = wilson(a, n)
        ax.errorbar(c, a, yerr=[[a - lo], [hi - a]], fmt=mk, ms=4.5, color=PURPLE, mec="white", mew=0.4, elinewidth=0.6, label=lab + " (Qwen)")
    o = gg[gg.policy == "gate:oracle"]
    ax.plot(o.calls.mean(), o.acc.mean(), "*", ms=8, mfc="white", mec=BLUE, label="oracle gate (privileged bound)")
    for m, nm in AGN.items():
        if m in ("selfrag-7b",):
            continue
        x = F[(F.model == m) & (F.policy == AGENTS[m][0]) & (F.dataset == ds)]
        a, c = x.acc.mean(), x.calls.mean()
        lo, hi = wilson(a, n)
        hollow = m == "hiprag-7b"
        ax.errorbar(c, a, yerr=[[a - lo], [hi - a]], fmt="s", ms=3.6, mfc="white" if hollow else ORANGE, mec=ORANGE, color=ORANGE, elinewidth=0.6)
    ax.plot([], [], "s", color=ORANGE, ms=3.6, label="RL agents (open: HiPRAG)")
    ax.set_xlabel("Search calls per question")
    ax.set_ylabel("Accuracy (cover match)")
    ax.set_title({"nq": "NQ", "hotpotqa": "HotpotQA"}[ds] + f" (n = {n}, Qwen2.5-7B-It reader)", fontsize=8)
    ax.set_xlim(-0.1, max(4.2, ax.get_xlim()[1]))
    ax.margins(y=0.06)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6.5, handlelength=1.4, columnspacing=0.8)
    save(fig, f"pareto_{ds}.pdf", 3.2)


# ------------------------------------------------------------------ over/under
def over_under():
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    sty = {"qwen2.5-7b-it": ("o", BLUE, "Qwen2.5-7B-It reader"), "llama3.1-8b-it": ("D", VERM, "Llama-3.1-8B-It reader")}
    keep = ["single_rag", "ircot", "flare@0.5", "dragin_lite@1.0", "prompted_searchr1", "adaptive_rag(router)", "gate:random",
            "gate:verbal_conf", "gate:mean_logprob", "gate:consistency", "gate:probe", "learned:g:hgb:D", "learned:n:hgb:D"]
    for m, (mk, col, lab) in sty.items():
        x = M[(M.model == m) & M.policy.isin(keep)]
        ax.scatter(x.osr, x.usr, marker=mk, s=16, color=col, edgecolor="white", lw=0.4, label=lab, zorder=3)
        o = mrow(m, "gate:oracle")
        ax.scatter(o.osr, o.usr, marker="*", s=60, facecolor="white", edgecolor=col, lw=0.8, zorder=4)
        lg = M[(M.model == m) & M.policy.str.startswith("learned:n:hgb:D")]
        ax.scatter(lg.osr, lg.usr, marker=mk, s=28, facecolor="none", edgecolor=GREEN, lw=1.0, zorder=5)
    ax.annotate("oracle gates\n(upper-bound reference)", (0.016, 0.20), xytext=(0.03, 0.06), textcoords="data", fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#6B6B6B"))
    q = mrow("qwen2.5-7b-it", "learned:n:hgb:D")
    ax.annotate("learned gates (green ring)", (q.osr, q.usr), xytext=(0.47, 0.03), textcoords="data", fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#6B6B6B"))
    for m, nm in AGN.items():
        g = F[(F.model == m) & (F.policy == AGENTS[m][0])]
        K = g.n_correct >= 6
        U = g.n_correct <= 2
        osr = np.nanmean([x.searched[x.n_correct >= 6].mean() for _, x in g.groupby("dataset")])
        usr = np.nanmean([((x.searched == 0) & (x.abstained == 0))[x.n_correct <= 2].mean() for _, x in g.groupby("dataset")])
        ax.scatter(osr, usr, marker="s", s=16, facecolor="white" if m == "hiprag-7b" else ORANGE, edgecolor=ORANGE, lw=0.7, zorder=3)
    ax.scatter([], [], marker="s", s=16, color=ORANGE, label="RL agents + Self-RAG (open: HiPRAG)")
    ax.annotate("all trained agents:\nOSR 0.96-1.00, USR $\\leq$ 0.04", (0.99, 0.02), xytext=(-40, 52), textcoords="offset points", fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#6B6B6B"))
    ax.set_xlabel("Over-search rate (searched on K questions)")
    ax.set_ylabel("Under-search rate (no search on U)")
    ax.set_xlim(-0.04, 1.06)
    ax.set_ylim(-0.04, 0.72)
    ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "over_under.pdf", 4.0)


# ------------------------------------------------------------------ budget
def budget(ds):
    from searchcal_lib import Runs
    R = Runs(RUNS)
    fig, ax = plt.subplots(figsize=(3.2, 3.3))
    meths = [("searchr1-7b", "searchr1", "Search-R1", "o"), ("r1searcher-7b", "r1searcher", "R1-Searcher", "s"), ("research-7b", "research", "ReSearch", "D"),
             ("stepsearch-7b", "stepsearch", "StepSearch", "^"), ("hiprag-7b", "hiprag", "HiPRAG (cover inflated)", "v"),
             ("qwen2.5-7b-it", "prompted_searchr1", "prompted agent (Qwen)", "P"), ("qwen2.5-7b-it", "ircot", "IRCoT (Qwen)", "X")]
    cols = [ORANGE, VERM, PURPLE, GREEN, GREY, BLUE, SKY]
    caps = [0, 1, 2, 4]
    for (m, meth, lab, mk), col in zip(meths, cols):
        a, lo, hi = [], [], []
        for c in caps:
            run = R.run("e4", m, "e5", ds, f"{meth}_cap{c}")
            v = np.array([r["acc"] for r in run.values()])
            a.append(v.mean())
            l, h = wilson(v.mean(), len(v))
            lo.append(v.mean() - l); hi.append(h - v.mean())
        ax.errorbar(caps, a, yerr=[lo, hi], marker=mk, ms=3.5, lw=0.9, color=col, mfc="white" if "HiPRAG" in lab else col, elinewidth=0.6, capsize=1.5, label=lab, ls="--" if "HiPRAG" in lab else "-")
    ax.set_xticks(caps)
    ax.set_xlabel("Hard cap $B$ on search calls")
    ax.set_ylabel("Accuracy (cover match)")
    ax.set_title({"hotpotqa": "HotpotQA", "musique": "MuSiQue"}[ds] + " (n = 500; greedy, single run)", fontsize=8)
    ax.margins(0.05)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handlelength=1.6, columnspacing=0.8)
    save(fig, f"budget_{ds}.pdf", 3.2)


# ------------------------------------------------------------------ calibration
def calibration():
    C = pd.read_csv(os.path.join(OUT, "s4_calibration_metrics.csv"))
    REL = pd.read_csv(os.path.join(OUT, "s4_reliability_bins.csv"))
    names = [("verbal_conf", "verbal conf."), ("p_need", "need-search P(yes)"), ("mean_logprob", "mean log-prob"), ("min_prob", "min token prob"),
             ("neg_entropy", "entropy"), ("consistency", "self-consistency"), ("probe", "hidden-state probe"),
             ("learned:n:hgb:D", "learned (necessity, D)"), ("learned:g:hgb:D", "learned (gain, D)")]
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 3.1), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.42))
    ax = axs[0]
    y = np.arange(len(names))
    for j, (model, mk, col) in enumerate([("qwen2.5-7b-it", "o", BLUE), ("llama3.1-8b-it", "D", VERM)]):
        for tgt, fill in [("n(x)=1[not K]", True), ("gain g(x)=1[a1>a0]", False)]:
            v = [C[(C.model == model) & (C.target == tgt) & (C.score == s)].auroc.iloc[0] for s, _ in names]
            ax.scatter(v, y + (j - 0.5) * 0.3, marker=mk, s=14, facecolor=col if fill else "white", edgecolor=col, lw=0.8, zorder=3)
    ax.axvline(0.5, color=GREY, lw=0.6, ls=":")
    ax.set_yticks(y, [n for _, n in names])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC")
    ax.set_xlim(0.45, 1.0)
    ax.set_title("Necessity (filled), gain (open)", fontsize=8)
    ax.scatter([], [], marker="o", color=BLUE, s=14, label="Qwen2.5-7B-It")
    ax.scatter([], [], marker="D", color=VERM, s=14, label="Llama-3.1-8B-It")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.3, -0.18), ncol=2, handletextpad=0.2, columnspacing=0.6)
    panel_letter(ax, "a", dx=-0.62)
    for k, (model, title) in enumerate([("qwen2.5-7b-it", "Qwen2.5-7B-It"), ("llama3.1-8b-it", "Llama-3.1-8B-It")]):
        ax = axs[k + 1]
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls=":")
        for s, lab, col, ls in [("verbal_conf", "verbal conf. (raw)", ORANGE, "-"), ("mean_logprob", "mean log-prob (raw)", SKY, "-"),
                                ("probe", "probe (raw)", PURPLE, "-")]:
            r = REL[(REL.model == model) & (REL.score == s) & (REL.calib == "raw")]
            ax.plot(r.mean_p, r.frac_pos, marker="o", ms=2.5, lw=0.9, color=col, ls=ls, label=lab)
        r = REL[(REL.model == model) & (REL.score == "learned:n:hgb:D") & (REL.calib == "isotonic")]
        ax.plot(r.mean_p, r.frac_pos, marker="^", ms=3, lw=1.1, color=GREEN, label="learned (necessity), isotonic")
        e_raw = C[(C.model == model) & (C.target == "n(x)=1[not K]") & (C.score == "verbal_conf")].ece_uniform10_raw.iloc[0]
        e_iso = C[(C.model == model) & (C.target == "n(x)=1[not K]") & (C.score == "learned:n:hgb:D")].ece_uniform10_isotonic.iloc[0]
        ax.text(0.98, 0.03, f"ECE verbal {e_raw:.2f}\nECE learned {e_iso:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
        ax.set_xlabel("Predicted P(need)")
        if k == 0:
            ax.set_ylabel("Observed share not in K")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
        if k == 0:
            hh, ll = ax.get_legend_handles_labels()
            fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.69, 0.02), ncol=2, fontsize=6.5, handlelength=1.4, columnspacing=0.8)
        panel_letter(ax, "bc"[k])
    fig.subplots_adjust(bottom=0.28)
    save(fig, "calibration_reliability.pdf", 6.5)


# ------------------------------------------------------------------ K/F/H partition
def kfh():
    P = pd.read_csv(os.path.join(OUT, "s1_partition_kfh.csv"))
    S = pd.read_csv(os.path.join(OUT, "s1_label_sensitivity.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.5))
    ax = axs[0]
    labels, rows = [], []
    for model, short in [("qwen2.5-7b-it", "Qwen"), ("llama3.1-8b-it", "Llama")]:
        for ds in DATASETS:
            r = P[(P.model == model) & (P.dataset == ds)].iloc[0]
            rows.append([r.p_K, r.p_A, r.F / r.n, r.H / r.n, np.nan])
            labels.append(f"{short} {ds}")
    for model in ["searchr1-7b", "r1searcher-7b", "research-7b", "asearcher-7b", "stepsearch-7b", "zerosearch-7b", "hiprag-7b", "selfrag-7b"]:
        r = P[(P.model == model) & (P.dataset == "ALL")].iloc[0]
        rows.append([r.p_K, r.p_A, np.nan, np.nan, r.p_U])
        labels.append(AGN[model] + " (all 6)")
    R = np.nan_to_num(np.array(rows))
    y = np.arange(len(rows))
    parts = [("K (known, $\\geq$6/8)", BLUE, None), ("ambiguous (3-5/8)", YEL, None), ("F (fixable by 1 call)", GREEN, None),
             ("H (not fixed by 1 call)", GREY, None), ("U (unknown; F/H n/a)", "#BBBBBB", "///")]
    left = np.zeros(len(rows))
    for j, (lab, col, hatch) in enumerate(parts):
        ax.barh(y, R[:, j], left=left, color=col, edgecolor="white" if not hatch else "#7F7F7F", lw=0.3, hatch=hatch, label=lab, height=0.75)
        left += R[:, j]
    ax.set_yticks(y, labels, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of questions (n = 500 per dataset)")
    ax.legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), columnspacing=0.8)
    panel_letter(ax, "a", dx=-0.3, dy=1.16)
    ax = axs[1]
    cfg = S[S.policy == "__config__"]
    order = ["K>=3, A as known", "K>=4 (majority), rest unknown", "K>=5, rest unknown", "K>=6, A excluded (protocol)", "K>=7, rest unknown", "K>=8 (unanimous), rest unknown"]
    xl = ["$\\geq$3", "$\\geq$4", "$\\geq$5", "$\\geq$6*", "$\\geq$7", "8/8"]
    for model, mk, col in [("qwen2.5-7b-it", "o", BLUE), ("llama3.1-8b-it", "D", VERM)]:
        c = cfg[cfg.model == model].set_index("variant").loc[order]
        ax.plot(range(len(order)), c.HR_theta, marker=mk, ms=3.5, color=col, lw=1, label=("Qwen" if "qwen" in model else "Llama") + " HR($\\theta$)")
        ax.plot(range(len(order)), c.p_K, marker=mk, ms=3.5, color=col, lw=1, ls="--", mfc="white", label=("Qwen" if "qwen" in model else "Llama") + " P[K]")
    ax.set_xticks(range(len(order)), xl)
    ax.set_xlabel("K threshold (correct of 8 samples)")
    ax.set_ylabel("Rate")
    ax.set_title("Label-threshold sensitivity", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower left")
    ax.margins(0.05)
    panel_letter(ax, "b")
    save(fig, "label_partition_kfh.pdf", 6.5)


# ------------------------------------------------------------------ lambda sweep
def lambda_sweep():
    S = pd.read_csv(os.path.join(OUT, "s5_lambda_mu_sweep.csv"))
    S = S[S.mu == 0]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    lines = [("closed_book", "closed book", BLUE, ":", None), ("single_rag", "always retrieve", BLUE, "-", "o"),
             ("random (expected, cross-fitted rate)", "random gate", GREY, "-", None), ("gate:mean_logprob", "mean-logprob gate", SKY, "-", "D"),
             ("learned:g:hgb:D", "learned gate (pre-specified)", GREEN, "-", "^"), ("oracle (privileged)", "privileged oracle (ceiling)", "black", "--", None)]
    for k, (model, title) in enumerate([("qwen2.5-7b-it", "Qwen2.5-7B-It reader"), ("llama3.1-8b-it", "Llama-3.1-8B-It reader")]):
        ax = axs[k]
        x = S[S.model == model]
        for p, lab, col, ls, mk in lines:
            g = x[x.policy == p].sort_values("lam")
            ax.plot(g.lam, g.U, color=col, ls=ls, marker=mk, ms=3, lw=1.1, label=lab)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xticks([0, 0.01, 0.1, 1.0], ["0", "0.01", "0.1", "1"])
        ax.set_xlabel("Price per search call $\\lambda$ ($\\mu$ = 0)")
        ax.set_title(title + " (n = 3,000)", fontsize=8)
        ax.set_ylim(-0.15, 0.5)
        ax.axhline(0, color=GREY, lw=0.4)
        panel_letter(ax, "ab"[k])
    axs[0].set_ylabel("Mean utility $U_{\\lambda,\\mu}$")
    axs[1].legend(fontsize=6.5, loc="lower left")
    save(fig, "lambda_sweep.pdf", 6.5)


# ------------------------------------------------------------------ PRISMA flow
def search_flow():
    fig = plt.figure(figsize=(6.5, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 117); ax.axis("off")
    NAVY, LB, LR, LG2, LY = "#33415C", "#EEF2F9", "#FAE8E8", "#E6F2E8", "#FFF5DC"

    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=NAVY, lw=0.7))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.4, linespacing=1.25)

    def arr(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=NAVY, mutation_scale=7))

    for y0, h, t in [(98, 18, "Identification"), (70, 26, "Screening"), (22, 46, "Eligibility /\nfull text"), (1, 19, "Included")]:
        ax.add_patch(FancyBboxPatch((0.6, y0), 5.4, h, boxstyle="round,pad=0.1,rounding_size=0.5", fc=NAVY, ec=NAVY))
        ax.text(3.3, y0 + h / 2, t, rotation=90, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    L, W, R2, W2 = 8.5, 48, 60.5, 38.5
    box(L, 101, W, 14, "Records identified (n = 6,060)\nFirst stage: arXiv 1,558; Semantic Scholar 2,647;\nACL Anthology 335; OpenAlex 251; coded corpus 179;\nsnowball 3 (n = 4,973)\nUpdate search: SciSpace, Google Scholar, PubMed (n = 1,087)", LB)
    box(R2, 103, W2, 10, "Removed before screening\nDuplicates (automatic and audit): n = 2,141\nOutside 2022-01-01 to 2026-11-30: n = 46\n(38 first stage, 8 update)", LR)
    arr(L + W, 108, R2, 108)
    box(L, 86, W, 11, "Records screened on title and abstract (n = 3,873)\nScreener 1: Qwen2.5-32B-Instruct (LLM)\nScreener 2: the author (human)\nScreener 3: automated review tool (LLM)", LB)
    arr(L + W / 2, 101, L + W / 2, 96)
    box(R2, 86, W2, 11, "Excluded at title/abstract (n = 2,993)\nMajority tier: failed $\\geq$2-of-3 rule (n = 2,523)\nSingle-screener tier: Screener 3 exclude (n = 470)", LR)
    arr(L + W, 91.5, R2, 91.5)
    box(L, 72, W, 10, "Retained after screening (n = 880)\nMajority tier n = 575 (157 coded corpus + 418 others)\nSingle-screener tier n = 305", LB)
    arr(L + W / 2, 87, L + W / 2, 82)
    box(L, 57, W, 10, "Coded-corpus papers (n = 157): already full-text coded,\ncarried forward, not re-assessed\nNon-corpus candidates (n = 723)", LB)
    arr(L + W / 2, 72, L + W / 2, 67)
    box(R2, 57.5, W2, 9, "Full text not sought (n = 266)\nNo arXiv identifier, or single-screener tier\nbelow Screener 3 score 4.9", LR)
    arr(L + W, 62, R2, 62)
    box(L, 43, W, 9, "Full-text reports sought (n = 457 records; 454 unique)\nMajority tier n = 324; single-screener tier n = 133", LB)
    arr(L + W / 2, 57, L + W / 2, 52)
    box(R2, 43, W2, 9, "Not retrieved (n = 72 unique reports; 75 records)\nMalformed or unresolved identifiers (HTTP 404)", LR)
    arr(L + W, 47.5, R2, 47.5)
    box(L, 26, W, 10, "Reports assessed for eligibility by an LLM full-text\ncheck (n = 382; model/version not recorded)\nMajority tier n = 249; single-screener tier n = 133", LB)
    arr(L + W / 2, 43, L + W / 2, 36)
    box(R2, 25, W2, 12, "Excluded at full text (n = 76)\nE1 retrieval quality only 15; E2 tool choice\nwithout no-tool option 7; E3 reasoning length 2;\nE4 not language models 1; E5 other 51", LR)
    arr(L + W, 31, R2, 31)
    box(L, 3, W, 15, "Consensus-screened eligible (n = 463)\n157 coded-corpus papers + 306 newly included\n(majority tier 200; single-screener tier 106)\n+22 coded papers retained manually = 485 distinct\nTaxonomy statistics: 179 coded papers", LG2)
    arr(L + W / 2, 26, L + W / 2, 18)
    box(R2, 4, W2, 13, "Awaiting full-text assessment (n = 341)\n169 majority tier, 172 single-screener tier\n(= 266 not sought + 75 not retrieved)\nNot counted in the 463 or 485", LY)
    arr(L + W, 10.5, R2, 10.5)
    p = os.path.join(FIG, "search_flow.pdf")
    fig.savefig(p)
    r = check_figure(fig, p, final_width_in=6.1, min_pt=5.5)
    plt.close(fig)
    print("saved", p, r if r else "")


if __name__ == "__main__":
    which = sys.argv[5:] or ["teaser", "pareto", "over_under", "budget", "calibration", "kfh", "lambda_sweep", "search_flow"]
    for w in which:
        if w == "pareto":
            pareto("nq"); pareto("hotpotqa")
        elif w == "budget":
            budget("hotpotqa"); budget("musique")
        else:
            globals()[w]()
