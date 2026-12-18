# SEARCHCAL — GPU tasks for the v5 revision

These scripts run the experiments the v4 review asked for that need a GPU. None of them has been run yet: the revision environment had no GPU. The manuscript makes no claim that depends on them.

## Setup (one GPU, A100-40GB/80GB or L4-24GB)

```bash
git clone https://github.com/bhaskargurram-ai/survey-paper && cd survey-paper
pip install -e .                      # vLLM, transformers, faiss, sentence-transformers (see pyproject)
export HF_TOKEN=...                   # Llama-3.1-8B-Instruct is gated: accept its licence on Hugging Face first
# Build or download the E5 index and Wikipedia-2018 corpus exactly as notebook 01 does, and note the paths:
export IVF=/path/e5_ivfpq.index FLAT=/path/e5_Flat.index WIKI=/path/wiki-18.jsonl
export RUNS_E1=/path/runs             # the released per-question runs (labels/, probe/, e1/ ...)
export OUT=/path/runs_v5_gpu          # where the new runs go
cp -r /path/to/gpu_bundle ./gpu_bundle && cd gpu_bundle
```

Every script resumes where it stopped (finished files are skipped) and runs one model per process.

## Tasks, in order of value

| ID | What it answers | Script | GPU time (estimate) |
|---|---|---|---|
| G1 | Does multi-step search suppress abstention once every policy gets the same instruction? (balanced 2×2: instruction × policy) | `g1_abstention_2x2.py --arm with` and `--arm without` | about 3–4 h per arm (repository timing for E5) |
| G6 | Does the pre-specified learned gate hold up on questions it has never seen? (one-time held-out test) | `g6_heldout_questions.py`, then CPU `g6_score_heldout.py` | 1–2 h per reader |
| G5 | Is OSR ≈ 1 for the agents an artefact of labelling them with a generic prompt? (relabel in each agent's own format; reports \|K\|, \|A\|, \|U\| per agent) | `g5_agent_relabel_native_format.py`, then CPU `g5_summarize.py` | 5–10 min per agent |
| G2 | How much of each agent's result is retriever mismatch? (native retrieval stack for R1-Searcher and ReSearch) | `g2_native_retriever.py` | index build: hours; then 0.5–1.5 h per agent |
| G3 | How noisy are 8-sample labels? (16 samples at T = 0.7 and 1.0) | `g3_label_stability.py` | 0.5–1 h |
| G4 | E6 tool-calling rerun that keeps every per-request record (for exact balanced accuracy, F1 and intervals) | `g4_e6_rerun.py` | about 1 h |

All times are estimates from the repository's timing table, not measurements.

## Commands

```bash
# G1  (the "without" arm also removes the instruction from the closed-book and single-call baselines)
python g1_abstention_2x2.py --arm with    --index $IVF --corpus $WIKI --flat $FLAT --out $OUT
python g1_abstention_2x2.py --arm without --index $IVF --corpus $WIKI --flat $FLAT --out $OUT
python -c "from wts.analysis import analyze; print(analyze('$OUT', 'e5_abst2x2', '$OUT/results_g1')[0])"

# G6  (fresh 500 questions per dataset, seed 1, disjoint from the E1 questions; the probe is trained on the
#      E1 questions only).  Then the CPU scorer fits each gate on all 3,000 E1 questions, freezes it and
#      applies it ONCE to the fresh questions. The pre-specified gate (gain, GBT, D) is the primary result.
python g6_heldout_questions.py --config ../configs/e1_main.yaml --orig-runs $RUNS_E1 --out $OUT/heldout
python g6_score_heldout.py --frames ../revision_outputs/frames --heldout $OUT/heldout \
       --lib ../revision_scripts --out $OUT/g6_results.json      # --lib defaults to ../revision_scripts

# G5
python g5_agent_relabel_native_format.py --config ../configs/e1_main.yaml --out $OUT
python g5_summarize.py --runs $RUNS_E1 --new $OUT --out $OUT/g5_summary.csv

# G2  (build the agent's native index first; for a BGE encoder the query instruction is patched in)
python g2_native_retriever.py --agent r1searcher --native-index IDX --native-corpus CORPUS \
       --encoder BAAI/bge-large-en-v1.5 --out $OUT
python g2_native_retriever.py --agent research   --native-index IDX --native-corpus CORPUS --out $OUT

# G3, G4
python g3_label_stability.py --out $OUT
python g4_e6_rerun.py --out $OUT/e6 && python ../scripts/e6_summary.py $OUT/e6
```

**On Colab:** open `SEARCHCAL_v5_all_GPU_tasks.ipynb` (in this folder), which does the setup, the index and every task in one notebook.

Or `bash run_all.sh` after setting the variables above (runs G1, G6, G5, G3, G4; G2 needs a native index you build yourself).

## Notes and limits

* **Fresh questions (G6).** Edit the `configs/e1_main.yaml` paths (`out_dir`, `retriever.index`, `retriever.corpus`, `retriever.flat_index`) to your machine before running. The CPU scorer needs `revision_scripts/` (it imports `an_learned.py`) and the E1 feature frame `revision_outputs/frames/e1_reader_features.csv.gz`. Both are in the repository (branch `v5-revision`) and in `gpu_bundle_v5.zip`, next to `gpu_bundle/`. The frame is shipped as CSV because pandas pickles do not load across major versions; to rebuild it from the runs instead: `python ../revision_scripts/build_frames.py $RUNS_E1 ../src ../revision_outputs/frames` (about 15 s on CPU).
* **G5 prompt.** The agent is given its own trained prompt followed by a one-line thought and the opening `<answer>` tag, so it answers in its trained format without searching. This is an approximation of "the agent's own closed-book behaviour"; state it as such when reporting.
* **Efficiency- or abstention-aware agents** (the review mentions AdaSearch, Search-P1, GRACE, AWA-RL). Check whether a checkpoint is released, then add it as described in the paper's Appendix B.7 ("Adding a new method"): register an `AgentSpec` with its prompt and tags in `src/wts/methods/agents.py`, add it to `configs/e1_main.yaml` with `methods: [closed_book, <name>]`, and run `wts-run --config configs/e1_main.yaml --only-model <tag>` and `--labels --only-model <tag>`.
* **Bringing results back.** Copy `$OUT` (and `$OUT/g6_results.json`, `$OUT/g5_summary.csv`) next to the released runs; the CPU analysis scripts in `revision_scripts/` then produce the tables. Report every number from these files only.
* **OverSearchQA licence.** G1 writes per-question records derived from OverSearchQA (CC BY-NC-ND 4.0); see `DATA_LICENSE.md` before releasing them.
