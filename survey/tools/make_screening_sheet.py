"""Build the human screening workbook from merged records, the blind kappa sample and LLM labels."""
import argparse
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ap = argparse.ArgumentParser()
ap.add_argument("--records", default="data/screen/merged.csv")
ap.add_argument("--llm", default="data/screen/screen_llm.csv", help="LLM labels CSV, or 'none'")
ap.add_argument("--blind", default="data/screen/kappa_sample_human.csv")
ap.add_argument("-o", "--output", default="data/screen/screening_sheet.xlsx")
args = ap.parse_args()
m = pd.read_csv(args.records, dtype=str).fillna("")
if args.llm == "none":
    llm = pd.DataFrame({"id": m.id, "llm_label": "pending", "llm_exclusion_code": "", "llm_reason": ""})
else:
    llm = pd.read_csv(args.llm, dtype=str).fillna("")
blind = pd.read_csv(args.blind, dtype=str).fillna("")
rest = m[~m.id.isin(blind.id)].merge(llm[["id", "llm_label", "llm_exclusion_code", "llm_reason"]], on="id", how="left")
order = {"include": 0, "maybe": 1, "exclude": 2, "pending": 3}
rest = rest.assign(_o=rest.llm_label.map(order)).sort_values(["_o", "date"], ascending=[True, False])
CODES = ["E1_always_retrieve", "E2_tool_selection_no_none", "E3_overthinking_no_external", "E4_non_llm_qpp",
         "E5_multimodal_only", "E6_out_of_date_range", "E7_not_scholarly", "E8_duplicate", "E9_no_decision_treatment"]

F = "Arial"; HDR = PatternFill("solid", fgColor="DDE6F0"); INP = PatternFill("solid", fgColor="FFF2CC")
wb = Workbook()
rd = wb.active; rd.title = "Read me"
lines = [
    ("Screening sheet: Know When to Search (systematic search, version 2)", True),
    ("", False),
    ("What to do", True),
    (f"1. Start with the tab 'Blind sample' ({len(blind)} records, 20% random sample). Label each record from title and abstract only.", False),
    ("   Do not open the 'Remaining records' tab until the blind sample is finished: the kappa statistic needs your labels to be independent of the LLM.", False),
    (f"2. Then label the tab 'Remaining records' ({len(rest):,} records). Where available, the LLM suggestion is shown there ('pending' = not yet screened by the LLM).", False),
    ("3. Fill only the yellow columns: Your label (include / maybe / exclude), Exclusion code (only for exclude), Notes (optional).", False),
    ("4. Send the file back. Kappa and the PRISMA counts are then computed with tools/kappa.py and tools/prisma_counts.py.", False),
    ("", False),
    ("Inclusion (all must hold)", True),
    ("I1: the paper proposes, analyses or benchmarks how an LLM decides whether / when / how often / when to stop calling retrieval, web search or tools.", False),
    ("I2: it explicitly treats necessity, cost, budget, stopping or abstention in connection with external calls.", False),
    ("I3: first version between 2022-01-01 and 2026-11-30.  I4: scholarly paper or preprint, English.", False),
    ("", False),
    ("Exclusion codes", True),
    ("E1_always_retrieve: retrieval quality work with no decision about whether/when to retrieve (rerankers, chunking, compression).", False),
    ("E2_tool_selection_no_none: tool selection or routing without a 'no tool' option.", False),
    ("E3_overthinking_no_external: reasoning-length efficiency with no external calls.", False),
    ("E4_non_llm_qpp: query performance prediction or selective search without an LLM decision maker.", False),
    ("E5_multimodal_only, E6_out_of_date_range, E7_not_scholarly, E8_duplicate, E9_no_decision_treatment.", False),
    ("", False),
    ("Example row (format only)", True),
    ("Your label = exclude | Exclusion code = E1_always_retrieve | Notes = reranker for RAG, always retrieves", False),
    ("", False),
    ("Source of the records", True),
    (f"{len(m):,} records from the arXiv API and Semantic Scholar searches (query blocks Q1-Q6 in protocol/queries.json, 2022-01-01 to 2026-11-30), citation tracking, and the 179 curated papers.", False),
    ("LLM suggestions: Qwen2.5-32B-Instruct-AWQ, temperature 0, prompt in tools/screen_llm.py.", False),
]
for i, (t, b) in enumerate(lines, 1):
    c = rd.cell(row=i, column=1, value=t); c.font = Font(name=F, bold=b, size=12 if i == 1 else 10)
rd.column_dimensions["A"].width = 140


def sheet(name, df, cols, widths):
    ws = wb.create_sheet(name)
    heads = [h for h, _ in cols] + ["Your label", "Exclusion code", "Notes"]
    for j, h in enumerate(heads, 1):
        c = ws.cell(row=1, column=j, value=h); c.font = Font(name=F, bold=True); c.fill = HDR
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for i, r in enumerate(df.itertuples(index=False), 2):
        rr = r._asdict()
        for j, (_, k) in enumerate(cols, 1):
            v = rr.get(k, "")
            c = ws.cell(row=i, column=j, value=v); c.font = Font(name=F, size=9)
            c.alignment = Alignment(wrap_text=(k in ("title", "abstract", "llm_reason")), vertical="top")
            if k == "url" and v:
                c.hyperlink = v; c.font = Font(name=F, size=9, color="0563C1", underline="single")
        for j in range(len(cols) + 1, len(heads) + 1):
            c = ws.cell(row=i, column=j); c.fill = INP; c.font = Font(name=F, size=9)
    n = len(df) + 1
    lab = len(cols) + 1
    dv = DataValidation(type="list", formula1='"include,maybe,exclude"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"' + ",".join(CODES) + '"', allow_blank=True)
    ws.add_data_validation(dv); ws.add_data_validation(dv2)
    L = ws.cell(row=1, column=lab).column_letter; L2 = ws.cell(row=1, column=lab + 1).column_letter
    dv.add(f"{L}2:{L}{n}"); dv2.add(f"{L2}2:{L2}{n}")
    for j, w in enumerate(widths + [12, 28, 30], 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    ws.freeze_panes = "B2"; ws.auto_filter.ref = f"A1:{ws.cell(row=1, column=len(heads)).column_letter}{n}"
    return ws, L, n


b = blind.merge(m[["id", "date"]], on="id", how="left")
sheet("Blind sample", b, [("arXiv id", "id"), ("Title", "title"), ("Abstract", "abstract"), ("Link", "url"), ("Date", "date")],
      [12, 40, 90, 14, 11])
sheet("Remaining records", rest, [("arXiv id", "id"), ("Title", "title"), ("Abstract", "abstract"), ("Link", "url"),
      ("Date", "date"), ("In curated corpus", "in_seed"), ("LLM label", "llm_label"), ("LLM code", "llm_exclusion_code"),
      ("LLM reason", "llm_reason")], [12, 40, 80, 14, 11, 10, 10, 18, 40])

s = wb.create_sheet("Progress")
s["A1"] = "Labels entered so far (updates automatically)"; s["A1"].font = Font(name=F, bold=True)
hdr = ["Tab", "Records", "include", "maybe", "exclude", "Done"]
for j, h in enumerate(hdr, 1):
    c = s.cell(row=3, column=j, value=h); c.font = Font(name=F, bold=True); c.fill = HDR
for i, (tab, col, n) in enumerate([("Blind sample", "F", len(b) + 1), ("Remaining records", "J", len(rest) + 1)], 4):
    rng = f"'{tab}'!{col}2:{col}{n}"
    s.cell(row=i, column=1, value=tab)
    s.cell(row=i, column=2, value=n - 1)
    for j, lab in enumerate(["include", "maybe", "exclude"], 3):
        s.cell(row=i, column=j, value=f'=COUNTIF({rng},"{lab}")')
    s.cell(row=i, column=6, value=f"=IFERROR(SUM(C{i}:E{i})/B{i},0)").number_format = "0%"
    for j in range(1, 7):
        s.cell(row=i, column=j).font = Font(name=F)
s.column_dimensions["A"].width = 20
out = args.output
wb.save(out); print(out, len(b), len(rest))
