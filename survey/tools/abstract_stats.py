"""Count dataset and metric mentions in the abstracts of the corpus papers.

This is a proxy for usage: a paper may use a dataset without naming it in its
abstract. Output: paper/figures/abstract_stats.json
"""
import csv, json, re
from collections import Counter, defaultdict

meta = json.load(open('corpus/arxiv_metadata.json'))
rows = list(csv.DictReader(open('corpus/corpus_seed.csv')))

DATASETS = {
    'Natural Questions': r'natural questions|\bNQ\b',
    'TriviaQA': r'trivia ?qa',
    'PopQA': r'pop ?qa',
    'HotpotQA': r'hotpot ?qa',
    '2WikiMultiHopQA': r'2wiki',
    'MuSiQue': r'musique',
    'Bamboogle': r'bamboogle',
    'StrategyQA': r'strategy ?qa',
    'GAIA': r'\bgaia\b',
    'BrowseComp': r'browsecomp',
    'MMLU': r'\bmmlu\b',
    'GSM8K / MATH / AIME': r'gsm8k|math-500|\bmath\b|aime',
    'FEVER': r'\bfever\b',
}
METRICS = {
    'number of calls / retrieval frequency': r'(tool|search|retrieval|api) (calls?|invocations?|frequency|steps?|rounds?)|number of (calls|searches|retrievals)|fewer (calls|searches|retrievals)',
    'tokens': r'\btokens?\b(?![- ]level)',
    'latency / inference time': r'latency|inference time|wall-clock',
    'monetary cost': r'\$|cost-of-pass|api (cost|fees?)|dollar',
    'AUROC / calibration': r'auroc|roc-auc|calibrat',
    'abstention / refusal': r'abstain|abstention|refus|i don.t know|\bidk\b',
    'over-/under-search or overuse': r'over-?search|under-?search|overuse|over-?calling|over-?exploration|redundant',
}
def has(p, t): return re.search(p, t, re.I) is not None

ds, mt = Counter(), Counter()
year_cat = defaultdict(Counter)
cost_any = 0
for r in rows:
    a = meta[r['id']]['title'] + ' ' + meta[r['id']]['abstract']
    year_cat[meta[r['id']]['published'][:4]][r['category']] += 1
    for n, p in DATASETS.items():
        ds[n] += has(p, a)
    c = False
    for n, p in METRICS.items():
        h = has(p, a); mt[n] += h
        if h and n in ('number of calls / retrieval frequency', 'tokens', 'latency / inference time', 'monetary cost'):
            c = True
    cost_any += c

out = {'n': len(rows), 'datasets': dict(ds.most_common()), 'metrics': dict(mt.most_common()),
       'any_cost_in_abstract': cost_any,
       'year_by_category': {y: dict(c) for y, c in sorted(year_cat.items())}}
json.dump(out, open('paper/figures/abstract_stats.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
