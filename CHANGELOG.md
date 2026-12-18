# SEARCHCAL manuscript changelog

The article itself is written without version history; this file records what changed between versions.

## v5 (18 December 2026), response to the v4 review

**Validation added**
- **Correctness audit, LLM judge.** All 440 audit rows (180 harmful flips, 200 match disagreements, 60 gold-removed answers) were labelled by one LLM judge, Claude Opus 5.5, with 0 human annotators.
  - Harmful flips: 132/180 are true harm (0.73 [0.66, 0.79]).
  - Audit-adjusted HR(θ): 0.18–0.20 (Qwen) and 0.19–0.22 (Llama). The string-match values were 0.24 and 0.26.
  - Leaderboard rank changes little: Spearman 0.99, largest move two places.
  - HiPRAG's and Self-RAG's long answers are mostly correct.
  - New §9.6, Tables 18–19, `audits_judged/`, `audit_robustness.py`.
- **Learned gates vs. a rate-matched random gate.** Every learned gate is tabulated against the exact rate-matched random gate and the mean ± SD of 10 seeds. The gap-closure formula is stated explicitly. New: per-dataset gate-vs-random results, a TOST power analysis, and equivalence tests against always-retrieve (Tables 9–10, 28).
- **Claims-to-evidence table** at the start of §9 (Table 7).

**Framing changes**
- **Learned-gate headline:** now "match always-retrieve accuracy with 23–53% fewer calls, without beating it". 13/24 configurations are equivalent within ±2 points; the pre-specified gate is 1.5–1.6 points below always-retrieve.
- **E5 and E6** moved to a supplement (Appendix D). Their claims are removed from the abstract, the summary of findings and the conclusions.
- **Version-history language** removed from the article; this changelog holds it instead. Removed items:
  - "the v3 statement … is withdrawn"
  - "New in this version"
  - "v3 stated a different protocol in this place in error"
  - "Random gate (v3)"
  - "Commit of the v3 release"
  - "v4 revision"
- **Main results table:** the cross-fitted constant-rate random row is removed; only the 10-seed rate-matched random row remains.
- **Theory statements:** Proposition 1 and Remark 1 are marked as identities. The value-of-information and selective-prediction readings are marked as interpretation, not tested.
- **Oracle:** the optimism of the oracle gate is stated, since it is scored on the outputs that define it.
- **Statistics:** a held-out-split statement and a power note are added.

**Literature**
- Table 4 adds Qian et al. (2607.24010; checked against the full text), Kim (2607.05752; abstract only) and Chhikara (2608.26846; full text), with a source column (F/A).
- The "Dong & Wang" work named by the review could not be identified and is not added.
- Verified against the arXiv API on 18 December 2026: 2605.00737 (Wu et al., *To Call or Not to Call*), 2606.07074 (Xie et al., *SlimSearcher*), 2608.01358 (Xie et al., *HopRefusalBench*). All three titles match the bibliography.

**Other**
- **Generative-AI statement:** now names the LLM judge.
- **Taxonomy pre-fill:** the paper discloses that the pre-fill snapshot was not retained, so edit counts cannot be computed.
- **GPU bundle `gpu_bundle/`:** G1–G6 scripts, `run_all.sh` and a README. None of these has been run.

## v4 (18 December 2026), response to the first review

- **Labels:** Definition 3 was rewritten to the executed protocol: 8 samples at T = 1, K ≥ 6/8, U ≤ 2/8, ambiguous 3–5/8. v3 had stated m = 5 at T = 0.7.
- **Cross-fitting:** corrected to 5-fold (v3 said two-fold).
- **Harm:** the v3 "HR" column was neither configuration nor policy harm. It is now split into HR(θ) and RH(π), with an exact decomposition (Remark 1).
- **Oracle:** relabelled a privileged upper bound. The v3 claim that the oracle "matches the best agents" was withdrawn: it compared across backbones.
- **Uncertainty gates:** v3 said they were "not better than random", using a random gate at a different call rate. Against a rate-matched random gate the result is inconclusive.
- **E5:** the v3 statement that IRCoT and the prompted agent received the abstention instruction was wrong.
- **HiPRAG answer length:** 44.5 words (v3 said 48).
- **E6:** exact permutation p = 0.785 (v3 printed p = 0.80); marked exploratory.
- **Added:** realisable learned gates, calibration metrics, λ/μ sweeps, the K/F/H partition, label sensitivity, the PRISMA reconciliation table, licences and the reproduction map.
