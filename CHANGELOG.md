# SEARCHCAL manuscript changelog

The article itself is written without version history; this file records what changed between versions.

## v6 (18 December 2026), GPU results of the v4-review experiments

All GPU numbers below come from runs made by the author on RunPod (A100 SXM, L40S, RTX 6000 Ada). They were imported from the author's results summary (`SEARCHCAL_v5_GPU_results.md`) by `revision_scripts/import_gpu_results.py`, which checks each table for internal consistency.

**Raw-file check (added the same day).** The raw per-question outputs for G3–G6 (`raw_g6_heldout.tgz`, `raw_e6_labels.tgz`) are now in `revision_outputs/gpu_v5/raw/`. `revision_scripts/recompute_gpu_from_raw.py` recomputes G3, G4, G5 and G6 from them. 339 of the 341 imported values agree within rounding, and every point estimate agrees. The two exceptions are G4 bootstrap interval ends that differ by 0.01 because the resampling stream differs. The manuscript is unchanged apart from provenance wording in Limitations, the AI statement, the datasheet and the README. The raw G1 archive was not supplied, so Table 19 is still checked only for internal consistency.

**New results**
- **E5, balanced 2×2 (G1)** moves back into the main text as §9.6 with Table 19. The confounded E5 table is removed.
  - Without the "I don't know" instruction, no policy abstains: Abst-F1 0.00–0.12.
  - With it, the multi-step Qwen methods score 0.65–0.67, against 0.69–0.70 for the baselines.
  - With it, the RL agents score 0.19–0.54: precision 0.82–0.97, recall 0.11–0.40.
  - On gold-removed questions with the instruction, the RL agents abstain at most 18% of the time.
- **Held-out gate test (G6),** §9.2 and Table 11. Four frozen D-feature gates were run on 3,000 fresh questions per reader.
  - Every gate beats a rate-matched random gate by 1.9–3.5 points.
  - The pre-specified gate falls 5.0 points (Qwen) and 3.7 points (Llama) below always-retrieve.
  - The necessity gates land between 0.1 points above and 1.7 points below always-retrieve, with 18–37% fewer calls.
  - The learned-gate headline in the abstract, the claims table, the summary of findings and the conclusion now rests on this test.
- **Label stability (G3),** Table 29.
  - Labels from m = 8 and m = 16 samples agree on 97.0% (Qwen) and 95.4% (Llama) of questions, with κ 0.90 and 0.88.
  - Split-half κ is 0.82 and 0.74.
  - The "larger-sample relabelling pending" limitation is replaced.
- **Native-format agent labels (G5),** Table 30. |K| rises for 6 of 7 agents, and OSR stays 0.97–1.00. The "relabelling pending" sentence is replaced.
- **E6 rerun with per-request records (G4),** Table 36, which stays in the supplement as exploratory.
  - Exact balanced accuracy, F1 and intervals are reported.
  - The Spearman correlation is ρ = 0.10 (p = 0.79). The calls correlation is ρ = −0.02 (p = 0.98).
  - The p-value in §7 is updated.

**Other changes**
- Abstract rewritten: learned gates on held-out data, the abstention result, and OSR stated as 97–100%.
- Limitations now cover:
  - the E5 agent prompt;
  - a held-out test drawn from the same datasets;
  - GPU tables imported, not recomputed.
- Broader Impact: revision GPU hardware is listed and GPU-hours are stated as not recorded. Datasheet: new reproducibility paragraph and repro-table row.
- Claims table: the learned-gate row is updated, and an abstention row is added.
- `verify_claims.py` now checks 92 claims, 27 more than in v5. All pass.
- `phase6_checks.py`: the outdated "p = 0.79" forbidden string is retired.
- GPU bundle: the G6 question-draw bug is fixed. `exclude_ids` now passes raw dataset ids.
- Still not run: G2 (native retriever) and G7 (abstention-aware agent).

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
