import json,re,glob,sys,csv
import xml.etree.ElementTree as ET
q=json.load(open('survey/protocol/queries.json'))['semantic_scholar']['blocks']
def parse(expr):
    # convert S2 boolean to python predicate on lowercased text
    toks=re.findall(r'"[^"]+"|\(|\)|\||\+|[^\s()|+]+',expr)
    out=[]
    for t in toks:
        if t=='(' or t==')': out.append(t)
        elif t=='|': out.append(' or ')
        elif t=='+': out.append(' and ')
        else:
            term=t.strip('"').lower()
            if t.startswith('"'): out.append(f'(%r in T)'%term)
            else: out.append(f'bool(re.search(r"\\b%s\\b",T))'%re.escape(term))
    return compile(''.join(out),'q','eval')
preds={k:parse(v) for k,v in q.items()}
def text(e):
    return ''.join(e.itertext()) if e is not None else ''
rows=[]
for f in sorted(glob.glob(''+sys.argv[1]+'/data/xml/202[2-6]*.xml')):
    try: root=ET.parse(f).getroot()
    except Exception as ex: print('ERR',f,ex,file=sys.stderr); continue
    cid=root.get('id')
    for vol in root.iter('volume'):
        vid=vol.get('id'); meta=vol.find('meta')
        year=text(meta.find('year')) if meta is not None else ''
        booktitle=text(meta.find('booktitle')) if meta is not None else ''
        for p in vol.iter('paper'):
            title=text(p.find('title')).strip(); ab=text(p.find('abstract')).strip()
            T=(title+' '+ab).lower(); T=re.sub(r'\s+',' ',T)
            hits=[k for k,c in preds.items() if eval(c,{'re':re,'T':T})]
            if not hits: continue
            url=text(p.find('url')).strip()
            aid=url if url and not url.startswith('http') else f"{cid}-{vid}.{p.get('id')}"
            rows.append(dict(acl_id=aid,title=re.sub(r'\s+',' ',title),abstract=re.sub(r'\s+',' ',ab),year=year,
              venue=re.sub(r'\s+',' ',booktitle)[:150],doi=text(p.find('doi')).strip(),link=f"https://aclanthology.org/{aid}/",blocks=';'.join(hits)))
w=csv.DictWriter(open('survey/data/acl_hits.csv','w'),fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows))
