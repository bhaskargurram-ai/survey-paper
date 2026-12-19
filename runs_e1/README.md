# runs_e1 (copy of the released E1 runs needed by the v5 bundle)

Copied unchanged on 2026-12-18 from Google Drive `runs/` (labels) and from
`/mnt/project-files/runpod-results/wts_runpod_results.zip` (asearcher, research E1 runs).

- `labels/<model>/<dataset>.jsonl`: necessity labels for 9 models (2 readers + 7 agents), 6 datasets, 500 questions each.
  Read by `g6_heldout_questions.py --orig-runs` (readers) and `g5_summarize.py --runs` (agents).
- `e1/<agent>/e5/<dataset>/<method>.jsonl`: E1 agent runs for the 7 agents in `g5_summarize.py`. Read by `g5_summarize.py`.
