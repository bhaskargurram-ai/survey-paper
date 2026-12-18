# Pending GPU and human tasks (SEARCHCAL, v6 revision, 18 December 2026)

Revision environment: 2 CPU cores, 15 GB RAM, **no GPU**. The CPU analyses are computed here from the released
per-question run files. The GPU tasks G1, G3, G4, G5 and G6 were **run by the author** on 18 December 2026 on RunPod
(A100 SXM, L40S, RTX 6000 Ada); their results were supplied as `revision_outputs/gpu_v5/SEARCHCAL_v5_GPU_results.md` and imported by
`revision_scripts/import_gpu_results.py`, which checks each table for internal consistency
(`revision_outputs/gpu_v5/import_checks.json`). The author then supplied `raw_g6_heldout.tgz` and `raw_e6_labels.tgz`
(now in `revision_outputs/gpu_v5/raw/`); `revision_scripts/recompute_gpu_from_raw.py` recomputes G3, G4, G5 and G6 from
them: 339 of 341 imported values agree within rounding, the other two being G4 bootstrap interval ends that differ by
0.01 (`revision_outputs/gpu_v6_check/recomputed_vs_imported.csv`). `raw_g1_e5_abst2x2.tgz` was not supplied, so **G1
(Table 19) is still not recomputed**. GPU-hours were not recorded.

**Correctness audit (done in v5, LLM judge only).** The 180 harmful-flip, 200 match-disagreement and 60
gold-removed rows were labelled by **one LLM judge: Claude Opus 5.5**, the AI assistant that also drafted the
revision analyses. **Zero human annotators.** No agreement statistic exists. Labels:
`revision_outputs/audits_judged/*_llm_judge.csv` (rubric in `revision_scripts/audit_labels_llm_judge.py`).
These are LLM-judge labels, not human judgements; the blank human templates remain in `revision_outputs/audits/`.

## GPU tasks — bundle `gpu_bundle/` (README, `run_all.sh`, Colab notebook)

| ID | Task | Status | Where in v6 |
|---|---|---|---|
| G1 | Balanced 2×2 abstention study (instruction × policy) | **Done** (54/54 runs) | §9.6, Table 19 |
| G2 | Native-retriever check for R1-Searcher and ReSearch | **Not run** (optional) | stated in §9 and Limitations |
| G3 | Label stability, m = 16 at T = 0.7 and 1.0 | **Done** | §9 Labels, Table 29 (App. C) |
| G4 | E6 rerun keeping per-request records | **Done** | App. D, Table 36 |
| G5 | Agent relabel in each agent's own trained format | **Done** | §9.3, Table 30 (App. C) |
| G6 | One-time held-out test of the pre-specified learned gate on 3,000 fresh questions per reader | **Done** (question-draw bug fixed before the run; fix now in the bundle) | §9.2, Table 11 |
| G7 | Efficiency- or abstention-aware agent (AdaSearch, Search-P1, GRACE, AWA-RL) if a checkpoint is released | **Not run** (optional) | — |
| G8 | Raw GPU outputs in the repository | **Partly done**: G3–G6 raw files added and recomputed; **`raw_g1_e5_abst2x2.tgz` still missing** (G1 not recomputable) | `revision_outputs/gpu_v5/raw/` |

## Human or author tasks

| ID | Task | Review item | Where |
|---|---|---|---|
| H1–H3 | Human validation of the 440 LLM-judge audit labels (at least a second, human annotator on a subsample, with agreement) | Major 1 | `revision_outputs/audits/` (blank templates), `audits_judged/` (LLM labels) |
| H3b | Gold-removed passage check: does a paraphrase or duplicate of the gold survive in the retrieved passages? Needs Wikipedia-2018 passage text | Major 2 | `audits/audit_e5_gold_removed_sample.csv` |
| H4 | Blind human labels for the 210-record screening audit sample | PRISMA | `survey/review_outputs/human_audit_sample.csv` |
| H5 | Full-text assessment of the 341 pending candidates | PRISMA | `survey/review_outputs/candidates_pending_fulltext.csv` |
| H6 | Second coder for taxonomy codes; risk-of-bias appraisal | PRISMA | — |
| H7 | Licensing decision for OverSearchQA-derived records (CC BY-NC-ND 4.0) | Minor 7 | `DATA_LICENSE.md` |
| H8 | Create the `v5.0` release from branch `v5-revision` (notes in `github_release_notes_v5.md`) after enabling Zenodo's GitHub integration for a DOI; then fill the release/DOI fields in App. B.5 | Minor 7 | GitHub → Releases; zenodo.org |
| H9 | Report how many LLM pre-filled taxonomy cells were changed — the pre-fill snapshot is not in the repository | Minor 6 | author's own records |
| H10 | Identify the "Dong & Wang" paper named by the review (not found on arXiv or the web) and add it to Table 4 | Major 6 | — |
| H11 | Check the Kim (2607.05752) row of Table 4 against the full text (fetch was rate-limited; row is abstract-only) | Major 6 | — |
| H12 | State the target venue's AI-use policy and which revision steps you re-ran yourself | Minor 8 | §11 statement |
