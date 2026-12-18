#!/usr/bin/env bash
# Runs G1, G6, G5, G3 and G4 in order of value (G2 needs a native index you build yourself; see README).
# Requires: IVF, FLAT, WIKI, RUNS_E1, OUT set; run from survey-paper/gpu_bundle after `pip install -e ..`.
set -u
: "${IVF:?}" "${FLAT:?}" "${WIKI:?}" "${RUNS_E1:?}" "${OUT:?}"
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/run_all.log"; }
run() { log "START $*"; "$@" 2>&1 | tee -a "$OUT/run_all.log"; log "END rc=${PIPESTATUS[0]} $*"; }

run python g1_abstention_2x2.py --arm with    --index "$IVF" --corpus "$WIKI" --flat "$FLAT" --out "$OUT"
run python g1_abstention_2x2.py --arm without --index "$IVF" --corpus "$WIKI" --flat "$FLAT" --out "$OUT"
run python g6_heldout_questions.py --config ../configs/e1_main.yaml --orig-runs "$RUNS_E1" --out "$OUT/heldout"
run python g6_score_heldout.py --frames ../revision_outputs/frames --heldout "$OUT/heldout" --lib ../revision_scripts --out "$OUT/g6_results.json"
run python g5_agent_relabel_native_format.py --config ../configs/e1_main.yaml --out "$OUT"
run python g5_summarize.py --runs "$RUNS_E1" --new "$OUT" --out "$OUT/g5_summary.csv"
run python g3_label_stability.py --out "$OUT"
run python g4_e6_rerun.py --out "$OUT/e6"
log "all done; results in $OUT"
