"""Tabulate Axis A x Axis C from corpus/axis_C_manual.txt (hand-coded)."""
import csv, json
keys = json.load(open('corpus/bibkeys.json'))
cat = {keys[r['id']]: r['category'] for r in csv.DictReader(open('corpus/corpus_seed.csv'))}
A = {'T1': 'A1', 'T2': 'A2', 'T3': 'A3', 'T4': 'A4'}
codes = {}
for line in open('corpus/axis_C_manual.txt'):
    if line.startswith('#') or not line.strip():
        continue
    k, c = line.split()
    codes[k] = ['C' + x for x in c]
methods = [k for k, t in cat.items() if t in A]
missing = sorted(set(methods) - set(codes)); extra = sorted(set(codes) - set(methods))
assert not missing and not extra, (missing, extra)
counts = {a: {c: 0 for c in ('C1', 'C2', 'C3', 'C4')} for a in A.values()}
totals = {a: 0 for a in A.values()}
for k in methods:
    totals[A[cat[k]]] += 1
    for c in codes[k]:
        counts[A[cat[k]]][c] += 1
json.dump({'counts': counts, 'totals': totals}, open('paper/figures/axis_AxC.json', 'w'), indent=1)
print(totals); print(json.dumps(counts))
