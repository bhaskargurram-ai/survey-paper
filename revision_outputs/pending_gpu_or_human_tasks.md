# Pending GPU and human tasks (SEARCHCAL, v5 revision, 18 December 2026)

Revision environment: 2 CPU cores, 15 GB RAM, **no GPU** (`nvidia-smi` not present). Every number in the v5
manuscript is computed on CPU from the released per-question run files. No GPU experiment was run.

**Correctness audit (done in v5, LLM judge only).** The 180 harmful-flip, 200 match-disagreement and 60
gold-removed rows were labelled by **one LLM judge: Claude Opus 5.5**, the AI assistant that also drafted the
revision analyses. **Zero human annotators.** No agreement statistic exists. Labels:
`revision_outputs/audits_judged/*_llm_judge.csv` (rubric in `revision_scripts/audit_labels_llm_judge.py`).
These are LLM-judge labels, not human judgements; the blank human templates remain in `revision_outputs/audits/`.

## GPU tasks — runnable bundle `gpu_bundle/` (README, `run_all.sh`)

Status (18 December 2026): G1, G3, G4 and G5 were run on RunPod (A100 SXM, L40S, RTX 6000 Ada) and are in the paper
(Tables `tab:e5-2x2`, `tab:label-stability`, `tab:e6`, `tab:agent-relabel`); outputs in `runs_v5_gpu/`, tables from
`revision_scripts/make_tables_v5_gpu.py`. G6 status is given in its row. G2 and G7 were not run.

| ID | Task | Review item | Script | Estimate |
|---|---|---|---|---|
| G1 | **Done.** Balanced 2×2 abstention study (instruction × policy) on OverSearchQA and gold-removed NQ/PopQA | Major 2 | `g1_abstention_2x2.py` | 3–4 GPU-h per arm |
| G2 | Native-retriever check for R1-Searcher and ReSearch (Search-R1 already native); BGE query prefix patched | Major 3 | `g2_native_retriever.py` | index build hours; 0.5–1.5 h per agent |
| G3 | **Done.** Label stability, m = 16 at T = 0.7 and 1.0 | Major 4 | `g3_label_stability.py` | 0.5–1 h |
| G4 | **Done.** E6 rerun keeping per-request records (exact balanced accuracy, F1, intervals) | Major 7 | `g4_e6_rerun.py` | ~1 h |
| G5 | **Done.** Relabel each RL agent with a closed-book prompt in its own trained format; report \|K\|,\|A\|,\|U\| and OSR | Major 3 | `g5_agent_relabel_native_format.py`, `g5_summarize.py` | 5–10 min per agent |
| G6 | **Running.** One-time held-out test of the pre-specified learned gate on 3,000 fresh questions (seed 1, disjoint from E1) | Majors 5, 8 | `g6_heldout_questions.py`, CPU `g6_score_heldout.py` (smoke-tested on CPU) | 1–2 h per reader |
| G7 | Evaluate an efficiency- or abstention-aware agent (AdaSearch, Search-P1, GRACE, AWA-RL) if a checkpoint is released | Major 3 | add an `AgentSpec` (paper App. B.7) | per agent ~1 h |

Estimates come from the repository timing table; none is measured.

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
