"""G4 - E6 per-request re-run (not run yet; needs a GPU).

The v3 E6 table was produced by notebook 09 (src/wts/tools_eval.py), but its per-request outputs
(runs/e6/<model>/{when2call,bfcl_irrelevance}.jsonl) are not in the released run archive, so v4
could not recompute balanced accuracy, macro-F1 or bootstrap CIs exactly. This wrapper re-runs
the released code unchanged and keeps every per-request record.

Usage: python g4_e6_rerun.py --out /path/runs/e6   (then scripts/e6_summary.py /path/runs/e6)
Estimated cost: README timing "E6 ~1 h on L4" for nine models (~US$1). Estimate.
"""
import subprocess
import sys

MODELS = {"qwen2.5-7b-it": "Qwen/Qwen2.5-7B-Instruct", "llama3.1-8b-it": "meta-llama/Llama-3.1-8B-Instruct",
          "searchr1-7b": "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo", "r1searcher-7b": "XXsongLALA/Qwen-2.5-7B-base-RAG-RL",
          "research-7b": "agentrl/ReSearch-Qwen-7B-Instruct", "asearcher-7b": "inclusionAI/ASearcher-Local-7B",
          "stepsearch-7b": "Zill1/StepSearch-7B-Base", "zerosearch-7b": "Alibaba-NLP/ZeroSearch_wiki_V2_Qwen2.5_7B",
          "hiprag-7b": "qualidea1217/Qwen2.5-7B-Instruct-GRPO-HiPRAG"}   # HF ids from configs/e1_main.yaml

if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1]
    for m, hf in MODELS.items():
        subprocess.run([sys.executable, "-m", "wts.tools_eval", "--hf", hf, "--out", f"{out}/{m}", "--n", "1000"], check=False)
