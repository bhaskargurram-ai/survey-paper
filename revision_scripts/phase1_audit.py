"""Phase 1 ground-truth audit. Writes revision_outputs/audit/phase1_audit.json.
Usage: phase1_audit.py RUNS_DIR REPO_SURVEY_DIR OUT_JSON"""
import sys, json, glob, collections
import pandas as pd
RUNS, SURV, OUT = sys.argv[1:4]
A = {}
# 1. label protocol as executed
recs = [json.loads(l) for f in glob.glob(f"{RUNS}/labels/*/*.jsonl") for l in open(f)]
mism = sum(1 for r in recs if r['label'] != ('known' if r['n_correct'] >= 6 else 'unknown' if r['n_correct'] <= 2 else 'uncertain'))
A['label_protocol'] = {
  'source': 'src/wts/labels.py necessity_labels(n=8, temperature=1.0, hi=6, lo=2, metric=cover) + configs/e1_main.yaml labels:{n:8,temperature:1.0}',
  'n_label_records': len(recs), 'n_values': dict(collections.Counter(r['n'] for r in recs)),
  'label_counts': dict(collections.Counter(r['label'] for r in recs)), 'mismatches_vs_rule': mism,
  'K_rule': 'n_correct>=6 of 8', 'unknown_rule': 'n_correct<=2 of 8', 'ambiguous_rule': '3..5 of 8 -> label uncertain; excluded from OSR and USR denominators',
  'a1_definition': 'greedy single-call RAG (single_rag, E5 top-5) cover-match correctness; one decode, not sampled',
  'oracle_gate': 'skip retrieval iff greedy closed-book answer is correct (cb_greedy_correct) -- uses privileged a0',
  'v3_def3_text': 'm=5, T=0.7, +1 greedy, >=1/2 -- NOT what was executed',
  'v3_HR_column': 'harm_rate = P[final wrong | cb_greedy_correct AND searched] (src/wts/metrics.py) -- neither HR(theta) nor RH(pi) as defined in v3'}
# 2. PRISMA flow from released files
s = json.load(open(f"{SURV}/data/screen/v2/screening_summary.json"))
p = pd.read_csv(f"{SURV}/review_outputs/candidates_pending_fulltext.csv")
n = pd.read_csv(f"{SURV}/review_outputs/newly_included_papers.csv")
x = pd.read_csv(f"{SURV}/review_outputs/fulltext_excluded_papers.csv")
ident = s['identified']
pr = {
 'identified_first_stage_sources': ident, 'identified_first_stage_total': sum(ident.values()),
 'update_search_records_claimed': 1087, 'identified_total_claimed': 6060,
 'identified_total_arithmetic': sum(ident.values()) + 1087,
 'dups_first_stage_verified': s['duplicates_removed_automatic'] + s['duplicates_removed_audit'],
 'dups_update_claimed_unverifiable': 285 + 19,
 'dups_total_arithmetic': s['duplicates_removed_automatic'] + s['duplicates_removed_audit'] + 285 + 19,
 'out_of_window_first_stage_verified': s['excluded_out_of_date_range'], 'out_of_window_update_claimed': 8,
 'screened_first_stage_verified': s['records_screened'],
 'screened_total_arithmetic': 6060 - 2141 - 46,
 'majority_tier_noncorpus_from_release_files': int((p.tier=='majority').sum() + (n.tier=='majority').sum() + (x.tier=='majority').sum()),
 'single_tier_from_release_files': int((p.tier=='single_screener').sum() + (n.tier=='single_screener').sum() + (x.tier=='single_screener').sum()),
 'corpus_retained_by_union_verified': s['corpus_retained_by_union'], 'corpus_excluded_by_both_verified': s['corpus_excluded_by_both'],
 'pending': int(len(p)), 'pending_by_tier': p.tier.value_counts().to_dict(),
 'newly_included': int(len(n)), 'fulltext_excluded': int(len(x)), 'fulltext_excluded_codes': x.exclusion_code.value_counts().to_dict(),
 'assessed_arithmetic': int(len(n) + len(x)),
 'kappa_blind_sample_n_verified': s['kappa_blind_sample']['n'], 'kappa_binary_verified': s['kappa_blind_sample']['kappa_binary'],
 'kappa_binary_ci_verified': s['kappa_blind_sample']['kappa_binary_ci95'],
 'not_verifiable_from_repo': ['3,900 screener-3 rows and 3,866/7 split (screener-3 output not in repo)', '605-record three-way sample and pairwise kappas 0.272/0.219 (screener-3 labels not in repo)', 'update-search duplicates 285+19 and 8 out-of-window', '266 not sought vs 75 (72 unique) not retrieved split'],
}
pr['retained_total_arithmetic'] = 157 + pr['majority_tier_noncorpus_from_release_files'] + pr['single_tier_from_release_files']
pr['excluded_arithmetic'] = 3873 - pr['retained_total_arithmetic']
pr['checks'] = {'6060': pr['identified_total_arithmetic'] == 6060, '2141': pr['dups_total_arithmetic'] == 2141,
  '3873': pr['screened_total_arithmetic'] == 3873, '418': pr['majority_tier_noncorpus_from_release_files'] == 418,
  '305': pr['single_tier_from_release_files'] == 305, '880': pr['retained_total_arithmetic'] == 880,
  '2993': pr['excluded_arithmetic'] == 2993, '382': pr['assessed_arithmetic'] == 382, '341': len(p) == 341,
  '463': 157 + len(n) == 463, '485': 157 + len(n) + 22 == 485, '607': s['kappa_blind_sample']['n'] == 607}
A['prisma'] = pr
A['licences'] = {
 'When2Call': {'licence': 'CC BY 4.0', 'source': 'huggingface.co/datasets/nvidia/When2Call dataset card (license field cc-by-4.0)', 'checked': '2026-12-18 via web fetch'},
 'BFCL (v4 irrelevance)': {'licence': 'Apache-2.0 (repository licence; no separate data licence found on repository front page)', 'source': 'github.com/ShishirPatil/gorilla', 'checked': '2026-12-18 via web fetch'},
 'OverSearchQA': {'licence': 'CC BY-NC-ND 4.0', 'source': 'github.com/apple/ml-over-searching/blob/main/LICENSE.md (fetched 17 Dec 2026 after two rate-limited attempts)', 'note': "NonCommercial and NoDerivatives: released E5 records derived from OverSearchQA should not be placed under the repository's CC BY 4.0 data licence; the paper flags this for the author (H7)."}}
json.dump(A, open(OUT, 'w'), indent=1)
print(json.dumps(pr['checks'])); print('label mismatches', mism)
