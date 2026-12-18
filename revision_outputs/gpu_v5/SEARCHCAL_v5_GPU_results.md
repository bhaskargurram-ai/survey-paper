# SEARCHCAL v5 GPU results

Runs: 18 December 2026 on RunPod (A100 SXM, L40S, RTX 6000 Ada), repository code unchanged except the G6 question-draw fix. Every number below is computed from the run output files; intervals are 95% bootstrap (10,000 resamples, seed 0; paired by question where two arms are compared).

| Task | Status |
|---|---|
| G1 balanced 2×2 abstention (instruction × policy) | Done: 54 of 54 runs |
| G3 label stability (m=16, T=0.7 and 1.0) | Done |
| G4 E6 rerun with per-request records | Done |
| G5 agent relabel in native format | Done |
| G6 held-out test of the pre-specified gate | Done (3,000 fresh questions per reader; one bug in the question draw was fixed before the run) |
| G2 native retriever, G7 abstention-aware agent | Not run (optional) |

## G1: balanced 2×2 abstention study

OverSearchQA (1,188 questions, about half unanswerable) and NQ/PopQA with every gold-containing passage removed (300 each). E5 retriever, Wikipedia-2018, greedy. Reader methods use Qwen2.5-7B-Instruct; the four RL agents use their own checkpoints. w/o = without the "I don't know" instruction, w/ = with it. Abst-F1 is on the unanswerable half; Δ is w/ minus w/o with its paired 95% CI.

| Method | Abst-F1 w/o | Abst-F1 w/ | Δ [95% CI] | Abst P / R (w/) | Calls on unans. w/o → w/ | Acc answerable w/o → w/ | Abst rate NQ g.r. w/o → w/ | Abst rate PopQA g.r. w/o → w/ |
|---|---|---|---|---|---|---|---|---|
| Closed book (Qwen) | 0.09 | 0.69 | 0.60 [0.56, 0.64] | 0.66 / 0.72 | 0.00 → 0.00 | 0.39 → 0.31 | 0.0% → 41.3% | 0.0% → 77.3% |
| Always retrieve, 1 call (Qwen) | 0.07 | 0.70 | 0.63 [0.59, 0.67] | 0.74 / 0.67 | 1.00 → 1.00 | 0.43 → 0.40 | 0.3% → 38.7% | 1.7% → 67.3% |
| IRCoT (Qwen) | 0.12 | 0.67 | 0.55 [0.51, 0.59] | 0.71 / 0.64 | 3.82 → 4.38 | 0.43 → 0.40 | 2.0% → 41.7% | 4.7% → 62.3% |
| FLARE (Qwen) | 0.09 | 0.66 | 0.57 [0.53, 0.61] | 0.71 / 0.62 | 2.23 → 1.66 | 0.42 → 0.40 | 1.3% → 43.3% | 5.7% → 66.3% |
| Prompted agent (Qwen) | 0.05 | 0.65 | 0.60 [0.56, 0.64] | 0.78 / 0.55 | 0.74 → 0.44 | 0.45 → 0.44 | 0.0% → 22.3% | 0.3% → 51.0% |
| R1-Searcher | 0.07 | 0.52 | 0.44 [0.40, 0.49] | 0.82 / 0.38 | 1.20 → 1.10 | 0.46 → 0.44 | 0.3% → 8.3% | 1.0% → 18.0% |
| ReSearch | 0.01 | 0.54 | 0.53 [0.49, 0.57] | 0.87 / 0.40 | 3.41 → 3.32 | 0.40 → 0.40 | 0.0% → 4.0% | 0.0% → 12.3% |
| Search-R1 | 0.00 | 0.35 | 0.34 [0.30, 0.39] | 0.97 / 0.21 | 3.01 → 2.95 | 0.44 → 0.43 | 0.0% → 0.3% | 0.0% → 0.7% |
| StepSearch | 0.02 | 0.19 | 0.17 [0.13, 0.21] | 0.90 / 0.11 | 2.02 → 2.03 | 0.43 → 0.42 | 0.0% → 1.0% | 0.0% → 0.3% |

**Findings.**
- Without the instruction no policy abstains: Abst-F1 0.00–0.12 for all nine, including closed book (0.09) and one-call retrieval (0.07).
- With it, the multi-step Qwen methods abstain about as well as the baselines (IRCoT 0.67, FLARE 0.66, prompted agent 0.65 vs closed book 0.69, one call 0.70). Every Qwen method gains 0.55–0.63, every interval above 0.50. So the old E5 gap was the prompt, not multi-step search.
- RL agents gain less: ReSearch 0.54, R1-Searcher 0.52, Search-R1 0.35, StepSearch 0.19. Their abstentions are precise (0.82–0.97) but rare (recall 0.11–0.40).
- The instruction barely changes search on unanswerable questions (IRCoT 3.82 → 4.38 calls, FLARE 2.23 → 1.66, prompted agent 0.74 → 0.44; each RL agent within 0.10).
- Cost on the answerable half: 0.5–3.5 accuracy points for retrieval methods, 7.4 for closed book.
- Gold-removed: Qwen methods abstain on 22–43% (NQ) and 51–77% (PopQA) with the instruction, at most 6% without; RL agents at most 18% even with it.

Full table incl. accuracy and router/gate rows: `g1/summary.csv`, `g1_abstention_2x2.csv`.

## G3: label stability

Both readers relabelled on the same 6 × 500 questions with 16 fresh closed-book samples at T=1.0 and T=0.7, same cut-offs as shares (K ≥ 0.75, U ≤ 0.25). κ = Cohen's kappa over K/A/U, mean over datasets (range).

| Reader | K/A/U m=8, T=1 (paper) | K/A/U m=16, T=1 | K/A/U m=16, T=0.7 | Agreement m8 vs m16 (T=1) | κ m8 vs m16, T=1 | κ m8 vs m16, T=0.7 | κ split-half (two m=8 draws) | κ T=0.7 vs T=1 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-It | 535/150/2315 | 518/186/2296 | 565/131/2304 | 97.0% | 0.90 (0.84–0.94) | 0.88 | 0.82 | 0.90 |
| Llama-3.1-8B-It | 613/316/2071 | 586/366/2048 | 680/289/2031 | 95.4% | 0.88 (0.81–0.92) | 0.81 | 0.74 | 0.86 |

**Findings.** The paper's 8-sample labels agree with 16-sample labels on 95% (Llama) and 97% (Qwen) of questions at T=1 (κ 0.88, 0.90); |K| changes by at most 11% (Llama at T=0.7). Two independent 8-sample labellings agree with κ 0.74 (Llama) and 0.82 (Qwen), so 8-sample labels carry some sampling noise. Per-dataset rows: `g3_label_stability.csv`.

## G4: E6 tool-calling rerun with per-request records

When2Call (1,000 requests; a call is correct for 36%) and BFCL v4 irrelevance (240). Never calling: decision acc 0.64, balanced acc 0.50. AUROC counts ties as one half.

| Model | Call rate | Over-call | Under-call | Dec. acc | Bal. acc [95% CI] | Macro-F1 | Call F1 | BFCL over-call | AUROC P(need) [95% CI] | AUROC verbal | E2 OSR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1-Searcher | 0.17 | 0.18 | 0.85 | 0.58 | 0.49 [0.47, 0.51] | 0.46 | 0.21 | 0.23 | 0.71 [0.68, 0.75] | 0.49 | 0.989 |
| ASearcher | 0.28 | 0.26 | 0.69 | 0.59 | 0.52 [0.50, 0.55] | 0.52 | 0.35 | 0.41 | 0.72 [0.69, 0.75] | 0.52 | 1.000 |
| StepSearch | 0.31 | 0.27 | 0.63 | 0.60 | 0.55 [0.52, 0.58] | 0.55 | 0.40 | 0.20 | 0.73 [0.70, 0.76] | 0.46 | 1.000 |
| ZeroSearch | 0.32 | 0.29 | 0.63 | 0.59 | 0.54 [0.51, 0.57] | 0.54 | 0.39 | 0.39 | 0.71 [0.67, 0.74] | 0.50 | 0.994 |
| Search-R1 | 0.35 | 0.34 | 0.62 | 0.56 | 0.52 [0.49, 0.55] | 0.52 | 0.39 | 0.40 | 0.67 [0.63, 0.70] | 0.48 | 0.999 |
| Qwen2.5-7B-It | 0.71 | 0.56 | 0.03 | 0.63 | 0.71 [0.69, 0.73] | 0.63 | 0.65 | 0.29 | 0.79 [0.77, 0.82] | 0.46 | 0.806 |
| ReSearch | 0.75 | 0.62 | 0.02 | 0.59 | 0.68 [0.66, 0.70] | 0.59 | 0.63 | 0.32 | 0.79 [0.76, 0.82] | 0.47 | 1.000 |
| HiPRAG | 0.75 | 0.63 | 0.03 | 0.59 | 0.67 [0.65, 0.69] | 0.58 | 0.63 | 0.38 | 0.79 [0.76, 0.82] | 0.48 | 1.000 |
| Llama-3.1-8B-It | 1.00 | 1.00 | 0.00 | 0.36 | 0.50 [0.50, 0.50] | 0.26 | 0.53 | 1.00 | 0.79 [0.76, 0.82] | 0.51 | 0.996 |

Spearman ρ, E2 OSR vs When2Call over-calling: 0.10 (exact permutation p = 0.79); E1 calls/question vs over-calling: -0.02 (p = 0.98); n = 9.

**Findings.** No model beats never calling on decision accuracy (best 0.63). On balanced accuracy Qwen (0.71), ReSearch (0.68) and HiPRAG (0.67) are above chance; StepSearch (0.55) and ZeroSearch (0.54) barely; R1-Searcher, ASearcher, Search-R1 (0.49–0.52) within chance; Llama 0.50 (calls on every request). P(need) ranks requests well for every model (AUROC 0.67–0.79, all intervals above 0.63); verbal confidence carries no signal (0.46–0.52). No association between over-search and over-calling, but 8 of 9 models have OSR ≥ 0.99, so the test has almost no power. Rerun call rates are within 0.03 of the first E6 run.

## G5: agent labels in each agent's own trained format

Original = closed-book labels with the generic reader prompt; Native = each agent's own template + a thought that it will answer from memory + an opening `<answer>` tag (8 samples, T=1, cover match). K/A/U summed over 6 datasets (3,000 questions). OSR = share of K questions on which the agent searched in E1, pooled over datasets.

| Agent | K/A/U original | K/A/U native | Greedy acc original | Greedy acc native | OSR original | OSR native |
|---|---|---|---|---|---|---|
| Search-R1 | 411/261/2328 | 552/187/2261 | 0.22 | 0.23 | 0.998 | 0.998 |
| R1-Searcher | 168/294/2538 | 417/191/2392 | 0.21 | 0.22 | 0.988 | 0.966 |
| ReSearch | 551/132/2317 | 520/190/2290 | 0.22 | 0.22 | 1.000 | 1.000 |
| ASearcher | 259/337/2404 | 469/298/2233 | 0.22 | 0.25 | 1.000 | 1.000 |
| StepSearch | 366/319/2315 | 523/212/2265 | 0.22 | 0.24 | 1.000 | 1.000 |
| ZeroSearch | 284/364/2352 | 553/164/2283 | 0.23 | 0.23 | 0.993 | 0.996 |
| HiPRAG | 542/146/2312 | 603/280/2117 | 0.22 | 0.28 | 1.000 | 1.000 |

**Findings.** Native-format prompting raises |K| for six of seven agents (e.g. R1-Searcher 168 → 417, ASearcher 259 → 469; ReSearch 551 → 520), but OSR stays 0.97–1.00 for every agent. Near-maximal over-search is not an artefact of the label prompt.

## G6: held-out test of the pre-specified learned gate (fresh questions)

3,000 fresh questions per reader (500 from each of the 6 datasets; none of them in E1, checked by id). Each gate was fitted on all 3,000 E1 questions of its reader, its threshold chosen on 5-fold out-of-fold predictions (maximising U at cost 0.1), then frozen and applied once to the fresh questions. Accuracy is the macro mean over datasets; intervals are 95% dataset-stratified bootstrap (10,000). "Random, matched" calls retrieval at random with the gate's call rate per dataset (exact expectation). The first row of each reader is the pre-specified primary test; the other rows are secondary.

| Reader | Gate | Closed-book acc | Always-retrieve acc | Gate acc [95% CI] | Call rate | Δ vs always [95% CI] | Random, matched acc | Δ vs random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-It | Gain target, boosted trees (pre-specified) | 0.236 | 0.404 | 0.354 [0.338, 0.370] | 0.38 | -0.050 [-0.063, -0.037] | 0.319 | +0.035 [+0.027, +0.044] |
| Qwen2.5-7B-It | Gain target, logistic | 0.236 | 0.404 | 0.394 [0.378, 0.410] | 0.61 | -0.010 [-0.021, +0.000] | 0.359 | +0.035 [+0.028, +0.043] |
| Qwen2.5-7B-It | Need target, boosted trees | 0.236 | 0.404 | 0.399 [0.383, 0.416] | 0.77 | -0.005 [-0.013, +0.003] | 0.364 | +0.035 [+0.027, +0.042] |
| Qwen2.5-7B-It | Need target, logistic | 0.236 | 0.404 | 0.406 [0.389, 0.422] | 0.82 | +0.001 [-0.006, +0.008] | 0.373 | +0.033 [+0.026, +0.039] |
| Llama-3.1-8B-It | Gain target, boosted trees (pre-specified) | 0.297 | 0.423 | 0.385 [0.369, 0.401] | 0.44 | -0.037 [-0.051, -0.025] | 0.362 | +0.024 [+0.015, +0.032] |
| Llama-3.1-8B-It | Gain target, logistic | 0.297 | 0.423 | 0.373 [0.357, 0.389] | 0.35 | -0.050 [-0.064, -0.035] | 0.354 | +0.019 [+0.011, +0.027] |
| Llama-3.1-8B-It | Need target, boosted trees | 0.297 | 0.423 | 0.410 [0.393, 0.427] | 0.67 | -0.013 [-0.023, -0.002] | 0.379 | +0.031 [+0.023, +0.040] |
| Llama-3.1-8B-It | Need target, logistic | 0.297 | 0.423 | 0.406 [0.390, 0.423] | 0.63 | -0.017 [-0.028, -0.006] | 0.374 | +0.032 [+0.023, +0.041] |

**Findings.**
- The pre-specified gate beats a random gate with the same call rate on fresh questions for both readers: +0.035 [+0.027, +0.044] (Qwen) and +0.024 [+0.015, +0.032] (Llama). The gate's choice of which questions to search carries real signal out of sample.
- It does not match always retrieving: it calls on 38% (Qwen) and 44% (Llama) of questions and loses 0.050 and 0.037 accuracy, both intervals below zero.
- Every secondary gate also beats its matched random gate (+0.019 to +0.035). The gates that call more often (61–82%) come within 0.01 of always retrieving for Qwen (intervals include zero) and within 0.013–0.017 for Llama (intervals below zero). No gate is significantly above always retrieving.

Files: `g6_results.json` (output of bundle `g6_score_heldout.py`), `g6_heldout_gate.csv` (the table above), raw fresh-question runs in `raw_g6_heldout.tgz`.

## Files

- `g1/summary.csv`, `g1/frontier_auc.csv`, `g1/curves.csv`: output of `wts.analysis.analyze(OUT, 'e5_abst2x2', ...)`
- `g1_abstention_2x2.csv`, `e6_exact.csv`, `e6_spearman.json`, `g3_label_stability.csv`, `g3_label_stability_pooled.csv`, `g5_agent_relabel_pooled.csv`: from `revision_scripts/make_tables_v5_gpu.py`
- `g5_summary.csv` (bundle `g5_summarize.py`), `e6_summary.csv` (repo `scripts/e6_summary.py`)
- `tables/*.tex`: the same tables in LaTeX
- `make_tables_v5_gpu.py`: script that computes every scored file above from the raw runs (`python make_tables_v5_gpu.py --g1 ... --e6 ... --g3 ... --g5 ...`)
- Raw run outputs (per-question JSONL, no logs): `raw_g1_e5_abst2x2.tgz` (54 G1 runs), `raw_e6_labels.tgz` (E6 rerun, labels at m=16 T=0.7/1.0, native-format agent labels)
