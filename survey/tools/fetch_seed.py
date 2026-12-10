"""Build data/raw/seed_records.csv from corpus/corpus_seed.csv via the arXiv API (id_list)."""
import csv, sys, time, requests, xml.etree.ElementTree as ET
sys.path.insert(0, 'tools')
from _common import RECORD_FIELDS
ids = [r['id'] for r in csv.DictReader(open('corpus/corpus_seed.csv'))]
ns = {'a': 'http://www.w3.org/2005/Atom'}
out = []
for i in range(0, len(ids), 50):
    for t in range(5):
        r = requests.get('http://export.arxiv.org/api/query', params={'id_list': ','.join(ids[i:i+50]), 'max_results': 50}, timeout=60)
        if r.status_code == 200: break
        time.sleep(10)
    for e in ET.fromstring(r.text).findall('a:entry', ns):
        aid = e.find('a:id', ns).text.rsplit('/abs/', 1)[-1].split('v')[0]
        out.append({'id': aid, 'title': ' '.join(e.find('a:title', ns).text.split()),
                    'abstract': ' '.join(e.find('a:summary', ns).text.split()),
                    'authors': '; '.join(a.find('a:name', ns).text for a in e.findall('a:author', ns)),
                    'date': e.find('a:published', ns).text[:10], 'primary_category': '', 'url': 'https://arxiv.org/abs/' + aid})
    time.sleep(3)
with open('data/raw/seed_records.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=RECORD_FIELDS); w.writeheader(); w.writerows(out)
print('seed records', len(out))
