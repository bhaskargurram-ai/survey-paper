#!/usr/bin/env bash
# Regenerate the numbers, tables and checks of "Know When to Search" (SEARCHCAL) from the files in this repository.
# CPU only: about 10 minutes on 2 cores. Needs Python >= 3.10 with numpy, pandas, scipy, scikit-learn, matplotlib.
#
#   ./reproduce.sh            full chain from the raw per-question runs (unpacked from revision_outputs/raw_runs/)
#   ./reproduce.sh --frames   shorter chain from the tracked analysis frames only (no raw runs needed)
#
# Outputs are written in place (revision_outputs/, survey/paper/tables/). The chain is deterministic, so afterwards
#   git status --short revision_outputs survey/paper/tables
# should list nothing but a log file with timings (fitted thresholds in gpu_v6_check/g6_recomputed.json can differ in
# the 13th decimal between machines; no reported number depends on that).
set -euo pipefail
cd "$(dirname "$0")"
RS=revision_scripts; OUT=revision_outputs; FR=$OUT/frames; TAB=survey/paper/tables; PAPER=survey/paper
WORK=${WORK:-.repro_work}; mkdir -p "$WORK"
MODE=${1:-full}
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" WTS_SRC="$PWD/src"   # the analysis reuses the benchmark package in src/wts

if [ "$MODE" = "--frames" ]; then
  python $RS/frames_from_csv.py $FR
  python $RS/run_cpu_analyses.py --runs none --frames $FR --out $OUT --only s1,s2,s3,s4,s5,s6,s8
else
  # raw runs: E1 (main study), E3 (retrievers), E4 (budgets), gold-removed E5, necessity labels, probe scores
  [ -d "$WORK/runs" ] || tar -xJf $OUT/raw_runs/raw_e1_e3_e4_runs.tar.xz -C "$WORK"
  RUNS=$WORK/runs
  python $RS/build_frames.py $RUNS src $FR
  python $RS/run_cpu_analyses.py --runs $RUNS --frames $FR --out $OUT
  python $RS/summarize_headlines.py $RUNS $FR $OUT
  python $RS/phase1_audit.py $RUNS survey $OUT/audit/phase1_audit.json
fi

# learned gates against rate-matched random gates; LLM-judge audit labels and audit-adjusted metrics
python $RS/learned_vs_random_table.py $OUT
python $RS/audit_labels_llm_judge.py $OUT/audits $OUT/audits_judged
python $RS/audit_robustness.py $OUT

# GPU studies: import the author's result summary, then recompute every GPU table from the raw per-question outputs
python $RS/import_gpu_results.py $OUT/gpu_v5/SEARCHCAL_v5_GPU_results.md $OUT
for a in raw_g1_e5_abst2x2 raw_g6_heldout raw_e6_labels; do
  [ -d "$WORK/gpu/$a" ] || { mkdir -p "$WORK/gpu/$a"; tar -xzf $OUT/gpu_v5/raw/$a.tgz -C "$WORK/gpu/$a"; }
done
python $RS/recompute_gpu_from_raw.py $WORK/gpu/raw_g6_heldout $WORK/gpu/raw_e6_labels $FR $OUT/gpu_v5 $RS $OUT/gpu_v6_check $WORK/gpu/raw_g1_e5_abst2x2

# LaTeX tables, then check every number quoted in the manuscript against the outputs
python $RS/make_tables_v4.py $OUT $TAB
python $RS/make_tables_v5.py $OUT $TAB
python $RS/make_tables_gpu.py $OUT $TAB
if [ "$MODE" != "--frames" ]; then python $RS/make_figures_v4.py $WORK/runs $FR $OUT $WORK/figures; fi   # figures are written to $WORK (PDF bytes are not deterministic)
python $RS/verify_claims.py $OUT $PAPER
echo "reproduce.sh finished"
