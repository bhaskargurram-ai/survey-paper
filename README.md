# To Search or Not to Search

**A survey and unified benchmark of retrieval and tool-call calibration, from adaptive RAG to agentic search agents.**

When should an LLM search, how often, and when should it stop? Today this is studied in three
separate places (adaptive RAG, RL-trained search agents, tool-calling agents) with incompatible
retrievers, prompts and metrics. This repository holds both halves of the paper:

* `survey/`: the systematic review (protocol, literature-search and screening tools, taxonomy figures, LaTeX).
* `src/wts/` + `notebooks/`: an inference-only benchmark that runs about 20 methods under one retriever,
  one corpus and one set of cost-aware metrics, on Google Colab.

> Status: E1-E6 were run (December 2026). The raw per-question outputs of E1, E3, E4 and the gold-removed part of E5
> are in `revision_outputs/raw_runs/` (one compressed archive); the raw outputs of the revision's GPU studies are in
> `revision_outputs/gpu_v5/raw/`. The first E5 run on OverSearchQA is not included (licence, see `DATA_LICENSE.md`).

## Reproduce the paper's numbers

```bash
pip install numpy pandas scipy scikit-learn matplotlib
./reproduce.sh            # full CPU chain from the raw per-question runs, about 10 minutes on 2 cores
./reproduce.sh --frames   # shorter chain from the tracked analysis frames only
```

The chain rebuilds the analysis frames, reruns every CPU analysis, recomputes the GPU-study tables from their raw
outputs, rewrites the LaTeX tables and ends with `verify_claims.py`, which checks the numbers quoted in the manuscript
against the outputs. It is deterministic: afterwards `git status --short revision_outputs survey/paper/tables` should
show only log files. The GPU experiments themselves are rerun with `gpu_bundle/` (see its README); to cite the code
and data, see `CITATION.cff`.

## Version 6 (18 December 2026)

The manuscript (`survey/paper/`, compiled `survey/paper/main.pdf`) was revised in response to two rounds of review;
`CHANGELOG.md` lists the changes.

| Folder | Contents |
|---|---|
| `revision_scripts/` | CPU analysis chain that regenerates every number in the paper from the per-question runs (about 9 minutes on 2 CPU cores); `verify_claims.py` checks the numbers quoted in the LaTeX against the outputs |
| `revision_outputs/` | All CSV/JSON outputs; `audits_judged/` holds the correctness-audit labels from **one LLM judge (Claude Opus 5.5), with no human annotator**; `audits/` holds blank templates for human annotation; `pending_gpu_or_human_tasks.md` lists what is still to do |
| `gpu_bundle/` | GPU experiments requested by the reviewers (G1-G7). G1, G3, G4, G5 and G6 were run by the author on 18 December 2026 (results in `revision_outputs/gpu_v5/`); G2 and G7 were not run. `gpu_bundle/SEARCHCAL_v5_all_GPU_tasks.ipynb` runs everything in one Colab notebook; see `gpu_bundle/README.md` |
| `survey/paper/` | LaTeX source of the v6 manuscript (standard `article` class) |

Data licences: see `DATA_LICENSE.md`. Records derived from OverSearchQA (CC BY-NC-ND 4.0) are not covered by the
repository's CC BY 4.0 data licence.

## The core idea: necessity labels

For every reader model and question we sample 8 closed-book answers. A question is *known* if at
least 6 are correct and *unknown* if at most 2 are. Questions with 3-5 correct samples are *ambiguous* (label `uncertain`) and are left out of the
over-search and under-search denominators. Samples use temperature 1.0 and cover match. That turns search behaviour into measurable errors:

| metric | definition |
|---|---|
| over-search | share of *known* questions on which the method searched |
| under-search | share of *unknown* questions answered without searching |
| harm rate (`harm_rate`) | among questions whose *greedy* closed-book answer is correct **and** on which the method searched, the share answered wrongly (v3 table column "HR"; renamed in the v4 paper, which reports HR(theta) and RH(pi) separately) |
| calls/q, tokens per correct | cost |
| frontier AUC | area under the accuracy-vs-calls Pareto frontier (gates contribute whole curves) |
| abstention P/R/F1 | on OverSearchQA questions that should be abstained on |

## Methods

| family (taxonomy) | methods | source |
|---|---|---|
| floors / ceilings | closed-book, single-shot RAG, IRCoT | prompted |
| query-level gates (A1, B1-B4) | mean log-prob, min-prob, entropy, verbalized confidence, SKR-style "need to search?", self-consistency, hidden-state probe, PopQA popularity, oracle, random | derived post hoc from cached runs, thresholds cross-fitted |
| router (A1, B1) | Adaptive-RAG-style complexity classifier (A: no retrieval, B: single, C: IRCoT) | cross-fitted |
| step-level triggers (A2) | FLARE, DRAGIN-lite | prompted |
| SFT (C2) | Self-RAG 7B (threshold swept post hoc) | `selfrag/selfrag_llama2_7b` |
| RL search agents (A3, C4) | Search-R1, ZeroSearch, StepSearch, HiPRAG, R1-Searcher, ReSearch, ASearcher | released 7B checkpoints, each with its own prompt/tags/top-k |
| untrained control | Search-R1 prompt on the base instruct model | isolates what RL changed |

Prompts, stop strings and doc formats for every agent were copied from the official repos
(file paths are listed at the top of `src/wts/methods/agents.py`). Deliberate deviations, the same for
every method: greedy decoding, one shared retriever (Search-R1's own e5-base-v2 vectors over Wikipedia-2018, served
by an IVF-PQ index whose candidates are re-scored with the exact vectors),
and ASearcher's URL-access tool returning no results. The ZeroSearch prompt is unverified; notebook 04
checks it before the full run.

## Experiments and notebooks

| notebook | experiment | GPU | rough cost |
|---|---|---|---|
| 00 | setup + smoke test (mock model, then a 0.5B model) | T4 | 10 min |
| 01 | e5 index built from Search-R1's released e5 vectors (no encoding) + exact re-ranking + BM25 | A100 / L4 (needs ~100 GB disk) | ~1 h once |
| 02 | necessity labels for every reader, probe scores | A100 / L4 | 5-10 min per model |
| 03 | E1: prompted and training-free methods, Self-RAG | A100 / L4 | 1-2 h per reader |
| 04 | E1: seven RL search agents | A100 / L4 | 0.5-1.5 h per agent |
| 05 | E1 leaderboard, Pareto frontiers, E2 over/under-search, PopQA buckets, bootstrap tests, judge validation | T4 / CPU | minutes |
| 06 | E3: retriever robustness (BM25, hybrid, e5, noisy e5) | A100 / L4 | ~6 h |
| 07 | E4: hard search budgets 0/1/2/4 | A100 / L4 | ~5 h |
| 08 | E5: OverSearchQA + evidence removal | A100 / L4 | ~3 h |
| 09 | E6: transfer to tool calling (When2Call, BFCL irrelevance) | L4 | ~1 h |
| 10 | E7 (optional): small GRPO run, EM reward vs efficiency reward | A100 | 3-6 h per run |
| 11 | LaTeX tables and figures, pushed back to the repo | T4 / CPU | minutes |

Total for E1-E6 is roughly 80-150 GPU-hours, mostly A100/L4. All runs write to Google Drive and resume after
a disconnect. On a T4, 7-8B models do not fit in fp16 with vLLM; use `configs/e1_small_t4.yaml` (3B checkpoints)
and report it as a separate table.

### Before the first run (Colab secrets)
* `GH_TOKEN`: a read-only fine-grained GitHub token for this private repo (write access only if you want notebook 11 to push results).
* `HF_TOKEN`: needed for `meta-llama/Llama-3.1-8B-Instruct` (accept its license on Hugging Face first).

## Layout
```
src/wts/            data.py retrieval.py llm.py labels.py metrics.py routers.py analysis.py runner.py
                    tools_eval.py judge.py methods/{baselines,active,selfrag,agents}.py rl/grpo_mini.py
configs/            e1_main, e1_small_t4, e3_retrievers, e4_budget, e5_missing, smoke
notebooks/          00-11 (generated by scripts/make_notebooks.py; edit the script, not the .ipynb)
tests/              mock-model tests for every method, the runner and the analysis
survey/             review protocol, search/screening tools, corpus (179 seed papers), LaTeX paper
```

## Local development
```
pip install -e ".[dev]"
pytest -q
python scripts/make_notebooks.py   # regenerate notebooks after editing the script
```

## Venue note
NeurIPS main track rarely accepts surveys. This paper is a survey plus a new benchmark and protocol, so the
natural NeurIPS fit is the **Datasets & Benchmarks track**; arXiv first, then D&B (or TMLR / ACM CSUR).
