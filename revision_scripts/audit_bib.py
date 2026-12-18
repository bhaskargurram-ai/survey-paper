"""Phase 1.3: cross-check cited arXiv IDs in references.bib against the frozen corpus
metadata (survey/corpus/arxiv_metadata.json). Usage: audit_bib.py BIB SECTIONS_DIR META OUT"""
import sys, re, json, glob, csv
bib, secdir, meta, out = sys.argv[1:5]
txt = open(bib).read()
entries = re.findall(r'@(\w+)\{([^,]+),(.*?)\n\}', txt, re.S)
cited = set()
for f in glob.glob(secdir + '/*.tex') + [secdir + '/../main.tex']:
    for m in re.finditer(r'\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}', open(f).read()):
        cited.update(k.strip() for k in m.group(1).split(','))
M = json.load(open(meta))
if isinstance(M, dict):
    md = M
else:
    md = {}
    for r in M:
        i = r.get('arxiv_id') or r.get('id')
        if i: md[str(i)] = r
def norm(s): return re.sub(r'v\d+$', '', s.strip())
mdn = {norm(k.split('/')[-1]): v for k, v in md.items()}
rows = []
for typ, key, body in entries:
    f = dict((k.lower(), v.strip().strip('{}').strip()) for k, v in re.findall(r'(\w+)\s*=\s*[{"](.*?)[}"]\s*,?\s*$', body, re.M))
    ax = None
    for fld in ('eprint', 'journal', 'url', 'note', 'howpublished', 'doi'):
        m = re.search(r'(\d{4}\.\d{4,5})', f.get(fld, ''))
        if m: ax = m.group(1); break
    year = f.get('year', '')
    status = 'no_arxiv_id'
    title_match = ''
    if ax:
        r = mdn.get(ax)
        if r is None: status = 'arxiv_id_not_in_corpus_metadata'
        else:
            status = 'in_corpus_metadata'
            t1 = re.sub(r'\W+', ' ', f.get('title', '').lower()).strip()
            t2 = re.sub(r'\W+', ' ', str(r.get('title', '')).lower()).strip()
            title_match = 'yes' if t1[:40] == t2[:40] else 'CHECK'
    rows.append(dict(key=key, type=typ, cited=key in cited, year=year, arxiv_id=ax or '', status=status, title_match=title_match, title=f.get('title', '')[:120]))
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
c = collections.Counter((r['cited'], r['status']) for r in rows)
print('entries', len(rows), 'cited', sum(r['cited'] for r in rows), 'missing-from-bib cited keys', sorted(cited - {r['key'] for r in rows}))
for k, v in sorted(c.items(), key=str): print(k, v)
print('title CHECK:', [(r['key'], r['arxiv_id']) for r in rows if r['title_match'] == 'CHECK'])
print('2026 cited:', sum(1 for r in rows if r['cited'] and r['year'] == '2026'))
