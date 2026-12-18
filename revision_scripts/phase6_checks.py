"""Phase-6 manuscript checks: float placement, PDF metadata and forbidden strings.
usage: python phase6_checks.py PDF SRC_DIR OUT_JSON
"""
import json, re, sys, os, glob
from pypdf import PdfReader

pdf, src, out = sys.argv[1:4]
R = PdfReader(pdf)
pages = [p.extract_text() or "" for p in R.pages]

def first_page(pat, start=0):
    for i in range(start, len(pages)):
        if re.search(pat, pages[i]):
            return i + 1
    return None

res = {}
p9 = first_page(r"\n9\s+Unified Empirical Study")
pref = first_page(r"^References\n", (p9 or 1))
pA = first_page(r"(^|\n)A\s+Review Method", (pref or 1))
res["section9_first_page"], res["references_first_page"], res["appendixA_first_page"] = p9, pref, pA
# tables whose labels are inputs of section 9: find caption pages
tabs = {}
for i, t in enumerate(pages):
    for m in re.finditer(r"Table (\d+):", t):
        tabs.setdefault(int(m.group(1)), i + 1)
res["table_caption_pages"] = tabs
n9 = len(re.findall(r"\\input\{tables/", open(os.path.join(src, "sections", "09_unified_study.tex")).read()))
in9 = sorted(k for k, v in tabs.items() if p9 and pref and p9 <= v < pref)
res["sec9_table_inputs"] = n9
res["tables_between_sec9_and_references"] = in9
res["sec9_tables_placed_before_references"] = len(in9) >= n9
res["no_table_between_references_and_appendixA"] = not any(pref <= v < pA for v in tabs.values())
md = R.metadata or {}
res["pdf_metadata"] = {k: str(v) for k, v in md.items()}
res["metadata_ok"] = all(md.get(k) for k in ["/Title", "/Author", "/Subject", "/Keywords"])
# forbidden strings in sources
text = ""
for f in glob.glob(os.path.join(src, "**", "*.tex"), recursive=True) + glob.glob(os.path.join(src, "*.bib")):
    text += open(f, encoding="utf-8", errors="replace").read() + "\n"
pdftext = "\n".join(pages)
forb = {"neurips_2026": r"neurips_2026", "automated screening": r"automated screening",
        "the authors (self-reference; hits are reviewed by hand)": r"\b[Tt]he authors\b", # "p = 0.79" was forbidden while E6 used the v3 t-approximation; the v6 E6 rerun gives exact p = 0.79, so the check is retired.
       
        "[TODO": r"\[TODO", "TBD": r"\bTBD\b", "two-fold cross-fitting": r"two-fold"}
res["forbidden_in_source"] = {k: len(re.findall(v, text)) for k, v in forb.items()}
res["forbidden_in_pdf"] = {k: len(re.findall(v, pdftext)) for k, v in forb.items()}
res["n_pages"] = len(pages)
res["n_tables"] = len(tabs)
res["n_figures"] = len({m.group(1) for t in pages for m in re.finditer(r"Figure (\d+):", t)})
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
