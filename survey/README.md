# Survey: Know When to Search

Systematic review + paper sources for **"Know When to Search: A Survey and Benchmark of
Search Calibration in Language Models"** (benchmark: SEARCHCAL)
(author: Bhaskar Gurram, ORCID 0009-0005-2947-102X).

This folder holds the *survey* half of the project: the protocol, the literature
pipeline, the corpus and the LaTeX paper. The benchmark code (`src/`), Colab
notebooks (`notebooks/`) and tests (`tests/`) live at the repository root.

```
survey/
  protocol/
    PROTOCOL.md          # PRISMA-2020 review protocol (RQs, criteria, sources, queries,
                         #   dedupe, snowballing stop rule, kappa, extraction, quality checklist)
    queries.json         # machine-readable query blocks + anchors (read by the tools)
  corpus/
    corpus_seed.csv      # 179-paper starter corpus (categories T1..T7)
    extraction_schema.yaml   # per-paper extraction fields (axes A-D, failure modes, setup, ...)
    awesome_seed.md      # paper list generated from the seed (category grouping)
  tools/                 # Python 3.10+, stdlib + requests + pandas (+ matplotlib for figures)
    search_arxiv.py      # arXiv API search with protocol blocks, 3 s politeness, date filter
    search_s2.py         # Semantic Scholar bulk search + citation/reference snowballing
    merge_dedupe.py      # merge sources; dedupe by arXiv id / DOI / normalized title; in_seed flag
    screen_llm.py        # LLM screener via any OpenAI-compatible endpoint; JSONL cache (run as Screener 1, Qwen2.5-32B-Instruct-AWQ)
    kappa.py             # blind 20% sample for human labels; Cohen's kappa + bootstrap CI
    prisma_counts.py     # PRISMA 2020 counts (JSON) + flow diagram (PDF/PNG)
    corpus_stats.py      # papers/year x category; taxonomy coverage heatmaps (gaps hatched)
    make_awesome_list.py # README-style awesome list grouped by taxonomy
    _common.py           # shared schema, normalisers, taxonomy codes, boolean query matcher
  figures/
    seed_provisional/    # figures from the seed corpus with keyword-INFERRED axes (not data)
  paper/                 # LaTeX (see paper/README.md)
```

Install: `pip install requests pandas matplotlib` (all are preinstalled on Colab).
Every tool has `--help`. Run commands from `survey/`.

## Review outputs (update search, December 2026)

Files in `review_outputs/` are the lists behind the PRISMA flow in the paper appendix:

| File | Rows | Content |
|---|---|---|
| `newly_included_papers.csv` | 306 | Papers newly included after full-text check (with evidence passage) |
| `fulltext_excluded_papers.csv` | 76 | Full-text exclusions with reason (E1-E5) |
| `candidates_pending_fulltext.csv` | 341 | Retained at title/abstract stage, full text not yet assessed |
| `human_audit_sample.csv` | 210 | Blind sample for human labelling (labels not yet filled in) |

`protocol/search_strategy.md` lists the query strings per source. `protocol/PROTOCOL.md` records
amendments A1-A9 (A9 corrects the screener roster: screener 2 was the author, a human).

Screening used one human (the author) and two language models. Agreement figures measure
consistency, not accuracy. See the appendix of `paper/main.pdf` for deviations from PRISMA 2020.

## Licence

Code: MIT (`/LICENSE`). Derived data and annotations: CC BY 4.0 (`/DATA_LICENSE.md`).
Source datasets keep their own licences (see the datasheet appendix).

## End-to-end workflow

### 0. Freeze the protocol
Fill `FREEZE_DATE` in `protocol/PROTOCOL.md` and `protocol/queries.json`, commit, and
record the commit hash (this is the registration record). Later changes go into the
amendment table in PROTOCOL.md section 12.

### 1. Identification (searches)
```bash
F=2026-12-15   # freeze date
python tools/search_arxiv.py --date-to $F -o data/raw/arxiv_$F.csv
python tools/search_arxiv.py --dry-run          # just print the exact queries
export S2_API_KEY=...                            # optional, recommended
python tools/search_s2.py search --year 2022-2026 -o data/raw/s2_$F.csv
python tools/search_s2.py snowball --direction both --prefilter \
       --known data/raw/arxiv_$F.csv data/raw/s2_$F.csv corpus/corpus_seed.csv \
       -o data/raw/snowball_r1_$F.csv
```
ACL Anthology / OpenReview / DBLP exports (PROTOCOL.md sections 4.3-4.5) only need to be
saved as CSVs with at least `id,title,abstract,date,url` to join the merge step.
`_common.protocol_filter()` applies exactly the protocol's boolean blocks to such dumps.

### 2. Merge and dedupe
```bash
python tools/merge_dedupe.py arxiv=data/raw/arxiv_$F.csv s2=data/raw/s2_$F.csv \
       snowball_r1=data/raw/snowball_r1_$F.csv --add-seed -o data/merged.csv
# -> data/merged.csv + data/merged.csv.counts.json (per-source counts, duplicates)
```
Name sources `seed`, `snowball*` or `manual*` so PRISMA puts them under "other methods".

### 3. Kappa sample first (blind), then LLM screening
```bash
python tools/kappa.py sample data/merged.csv -o data/kappa_sample_human.csv --stratify sources
#   -> label human_label (include/maybe/exclude) BEFORE looking at LLM output
# LLM second screener, e.g. local vLLM on Colab:
#   python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --port 8000 &
export LLM_BASE_URL=http://localhost:8000/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct LLM_API_KEY=EMPTY
python tools/screen_llm.py data/merged.csv -o data/screen_llm.csv --workers 16 --json-mode
python tools/kappa.py score data/kappa_sample_human.csv data/screen_llm.csv -o data/kappa.json
```
`screen_llm.py` caches every response in `data/screen_llm.csv.cache.jsonl`. Re-running
resumes and retries failures. Changing the prompt or model re-screens only what changed.
`--print-prompt` shows the exact prompt and its hash, which the paper should cite.

### 4. Human screening and reconciliation
The human screens all records (title/abstract). Create `data/screening_final.csv` with
`id, final_label, final_exclusion_code` (LLM `include` vs human `exclude` disagreements are
re-read; the LLM never decides alone). Snowball again from the included set
(`search_s2.py snowball --seeds-csv data/included_r1.csv --known data/merged.csv ...`) until a
round adds < 5% new included papers.

### 5. Full text and extraction
Fill `corpus/corpus_extracted.csv` following `corpus/extraction_schema.yaml`
(`decision`, `exclusion_reason`, `axis_A..axis_D`, failure modes, setup, cost metrics,
quality items). `screen_llm.py` already suggests axis codes in `llm_axis_*` columns as a
starting point. Every cell must be human-verified.

### 6. Figures, counts, paper list
```bash
python tools/prisma_counts.py --counts data/merged.csv.counts.json --merged data/merged.csv \
       --screening data/screening_final.csv --fulltext corpus/corpus_extracted.csv \
       --date-from 2022-01-01 --date-to $F -o figures/prisma
python tools/corpus_stats.py corpus/corpus_extracted.csv --only-included --pairs A:C A:B A:D --outdir figures
python tools/make_awesome_list.py corpus/corpus_extracted.csv --only-included -o ../AWESOME.md
```
Then build the paper (`paper/README.md`).

## What has been tested

- All tools: `--help` works and the files compile (`python -m py_compile tools/*.py`).
- Offline end-to-end run on synthetic search results derived from the seed corpus:
  merge/dedupe (arXiv id, DOI and case/punctuation title variants collapse correctly;
  445 raw -> 225 unique), `screen_llm.py --backend mock` plus a real HTTP run against a fake
  OpenAI-compatible server (JSON in code fences, list-or-string fields, caching and resume),
  `kappa.py sample/score`, `prisma_counts.py` (JSON + diagram), `corpus_stats.py`
  and `make_awesome_list.py` on the 179-paper seed corpus.
- arXiv and Semantic Scholar parsers were tested on fixture responses. **Live API calls
  were not tested**: the build sandbox's proxy blocks export.arxiv.org and
  api.semanticscholar.org (HTTP 403). Run step 1 on Colab or locally.

## Caveats

- `figures/seed_provisional/` uses **keyword-inferred** axis codes (`corpus_stats.py
  --infer-axes`). They show what the figures look like and must not be reported as data.
- `screen_llm.py --backend mock` is a keyword heuristic for pipeline tests only.
- Anchor BibTeX entries have TODO authors (see `paper/README.md`).
