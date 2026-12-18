"""Re-verify cited arXiv IDs against the live arXiv API (titles). Usage: in.csv out.csv"""
import sys, csv, re, time, urllib.request, xml.etree.ElementTree as ET
rows = list(csv.DictReader(open(sys.argv[1])))
ids = sorted({r['arxiv_id'] for r in rows if r['cited'] == 'True' and r['arxiv_id']})
ns = {'a': 'http://www.w3.org/2005/Atom'}
live = {}
for i in range(0, len(ids), 50):
    chunk = ids[i:i+50]
    url = 'https://export.arxiv.org/api/query?id_list=' + ','.join(chunk) + '&max_results=60'
    for attempt in range(3):
        try:
            x = urllib.request.urlopen(url, timeout=60).read(); break
        except Exception as e:
            time.sleep(5); x = None
    if x is None: continue
    for e in ET.fromstring(x).findall('a:entry', ns):
        idu = e.find('a:id', ns).text
        m = re.search(r'abs/(\d{4}\.\d{4,5})', idu)
        if m: live[m.group(1)] = ' '.join(e.find('a:title', ns).text.split())
    time.sleep(3)
n = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
out = []
for r in rows:
    if r['cited'] != 'True' or not r['arxiv_id']:
        r['live_status'] = 'not applicable (no arXiv id)' if r['cited'] == 'True' else 'not cited'
    elif r['arxiv_id'] not in live:
        r['live_status'] = 'not re-verified (no API response)'
    else:
        r['live_status'] = 'verified' if n(live[r['arxiv_id']])[:40] == n(r['title'])[:40] else 'TITLE MISMATCH: ' + live[r['arxiv_id']]
    out.append(r)
w = csv.DictWriter(open(sys.argv[2], 'w', newline=''), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
import collections; print(collections.Counter(r['live_status'][:25] for r in out))
