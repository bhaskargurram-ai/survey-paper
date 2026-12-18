# Systematic Review Protocol

**Title.** To Search or Not to Search: A Survey and Unified Benchmark of Retrieval and Tool-Call Calibration, from Adaptive RAG to Agentic Search Agents

**Protocol version.** 1.0 (draft; becomes frozen on `FREEZE_DATE`, see section 12)
**Reporting standard.** PRISMA 2020 (Page et al., BMJ 2021), adapted for computer-science literature. Items that PRISMA defines for clinical trials (e.g., effect-size meta-analysis) are reported as "not applicable" in the appendix checklist.
**Review team.** One human author (screener 1, final arbiter) plus one LLM second screener (screener 2) that sees 100% of titles and abstracts. Agreement is reported as Cohen's kappa on a random 20% sample (section 7).

> **As executed (see amendments A1, A6 and A9).** The plan above was not followed. In the paper and in all released screening files the screeners are numbered as executed: **Screener 1** = Qwen2.5-32B-Instruct (AWQ, temperature 0, prompt `screen-v1.0`, `tools/screen_llm.py`); **Screener 2** = the author (human), who labelled a blind 20% sample and the records listed in A1; **Screener 3** = the screening module of an automated review tool used for the update search (model and version not reported by the tool). The full-text check (A7) was a language model whose name and version were not recorded. The numbering in this paragraph (human = screener 1) is the pre-registration plan and is kept only for the record.
**Registration.** This file, `queries.json` and all pipeline outputs are versioned in this Git repository; the commit hash at the freeze date is the registration record and is cited in the paper.

---

## 1. Background and rationale

Retrieval-augmented LLMs and search agents decide, explicitly or implicitly, *whether*, *when*, *how often* and *until when* to consult an external source. Bad decisions cost twice: unnecessary searches add latency, tokens and money and can overwrite correct parametric knowledge with distracting evidence, while missing searches leave hallucinations uncorrected. The literature on these decisions is split across adaptive RAG (2022-2024), RL-trained search agents (2025-), tool-use agents and abstention research, with inconsistent metrics and no shared benchmark. This review maps that literature with a four-axis taxonomy and feeds a unified benchmark.

## 2. Research questions

- **RQ1 (landscape).** Which methods have been proposed for deciding whether, when, how much and which (incl. none) external call an LLM should make, and how are they distributed over the taxonomy axes A (decision granularity), B (signal), C (learning paradigm) and D (objective)?
- **RQ2 (signals).** Which decision signals (classifier, logprob/entropy, verbalized self-knowledge, hidden-state probes, evidence-sufficiency feedback, learned RL policy) are used, and what evidence exists on their calibration relative to oracle retrieval necessity?
- **RQ3 (failure modes).** How do papers define and measure over-search, under-search, harmful search, search loops, premature stopping and tool over-calling, and how often are these quantified?
- **RQ4 (evaluation practice).** Which datasets, retrievers, base models and cost metrics are used, and how comparable are the reported results (fixed retriever, cost reporting, seeds, oracle baselines)?
- **RQ5 (gaps).** Which taxonomy cells (e.g. A3 x C3, A4 x B4) are empty or thinly populated, and which open problems follow?

RQ4 and RQ5 directly motivate the unified empirical study (E1-E7 in the paper).

## 3. Eligibility criteria

### 3.1 Inclusion (all must hold)

- **I1 Topic.** The paper proposes, analyzes or benchmarks how an LLM (decoder or encoder-decoder, >= 1B parameters, or an API LLM) decides **whether / when / how often / when to stop** invoking retrieval, web search or tools.
- **I2 Explicit treatment.** The paper explicitly treats at least one of: retrieval/tool **necessity**, **cost** (calls, tokens, latency, money), **budget**, **stopping/termination**, or **abstention** in connection with external calls. Papers that merely interleave retrieval at a fixed schedule qualify only if they analyze the schedule or its cost (e.g. IRCoT and ReAct are included as reference designs for A2).
- **I3 Date.** First public version between **2022-01-01** and the freeze date.
- **I4 Form.** Scholarly preprint or peer-reviewed paper (arXiv, ACL Anthology, OpenReview, PMLR, ACM/IEEE DL, NeurIPS proceedings); English.

### 3.2 Exclusion (any one suffices; codes are used in `extraction_schema.yaml`)

- **E1_always_retrieve.** Retrieval quality work under a fixed always-retrieve regime (rerankers, chunking, query rewriting, compression) without a decision about whether/when to retrieve.
- **E2_tool_selection_no_none.** Tool *selection* or routing among tools without a "no tool / answer directly" option.
- **E3_overthinking_no_external.** Reasoning-length / overthinking efficiency in single-turn generation with no external calls.
- **E4_non_llm_qpp.** Query performance prediction or classical IR selective search without an LLM decision maker (cited as background only).
- **E5_multimodal_only.** Multimodal-only (image/video retrieval decisions) work; discussed in Open Problems, not synthesized.
- **E6_out_of_date_range**, **E7_not_scholarly** (blogs, product pages, theses unless no paper version), **E8_duplicate** (keep the most complete version), **E9_no_decision_treatment** (mentions retrieval but no necessity/cost/budget/stop/abstention treatment).
- Surveys and position papers are coded `background` (category T7): used for snowballing and related-work positioning, not counted in RQ1-RQ4 statistics.

## 4. Information sources and search strategy

Date range for all sources: **2022-01-01 to FREEZE_DATE** (YYYY-MM-DD, filled in at freeze). All exact strings below are mirrored in `protocol/queries.json`, which the tools read; the JSON is authoritative if the two disagree.

### 4.1 arXiv (export.arxiv.org API) — `tools/search_arxiv.py`

Each block is AND-ed with the category filter `(cat:cs.CL OR cat:cs.AI OR cat:cs.IR OR cat:cs.LG)` and the date filter `submittedDate:[202201010000 TO <FREEZE>2359]`.

| Block | Query string |
|---|---|
| Q1 adaptive retrieval | `(abs:"adaptive retrieval" OR abs:"retrieval necessity" OR abs:"when to retrieve" OR abs:"whether to retrieve" OR abs:"dynamic retrieval" OR abs:"active retrieval" OR abs:"selective retrieval" OR abs:"on-demand retrieval" OR abs:"retrieval decision") AND (abs:"language model" OR abs:LLM OR abs:LLMs)` |
| Q2 self-knowledge | `(abs:"knowledge boundary" OR abs:"knowledge boundaries" OR abs:"self-knowledge" OR abs:"self-aware" OR abs:"parametric knowledge") AND (abs:retrieval OR abs:"search engine" OR abs:RAG)` |
| Q3 search-agent efficiency | `(abs:"search agent" OR abs:"search agents" OR abs:"agentic search" OR abs:"agentic RAG" OR abs:"deep research" OR abs:"deep search") AND (abs:"over-search" OR abs:oversearch OR abs:"under-search" OR abs:efficiency OR abs:efficient OR abs:"search calls" OR abs:"number of searches" OR abs:budget OR abs:redundant)` |
| Q4 tool necessity | `(abs:"tool use" OR abs:"tool calling" OR abs:"tool call" OR abs:"tool calls" OR abs:"function calling" OR abs:"tool learning") AND (abs:unnecessary OR abs:necessity OR abs:overuse OR abs:"tool overuse" OR abs:"whether to use" OR abs:"when to use" OR abs:"over-calling" OR abs:excessive)` |
| Q5 RAG abstention | `(abs:abstain OR abs:abstention OR abs:unanswerable OR abs:"sufficient context" OR abs:refusal OR abs:"selective prediction") AND (abs:"retrieval-augmented" OR abs:"retrieval augmented" OR abs:RAG)` |
| Q6 RL with search cost | `abs:"reinforcement learning" AND (abs:"search engine" OR abs:retrieval OR abs:"web search") AND (abs:"search calls" OR abs:"retrieval calls" OR abs:"tool calls" OR abs:cost OR abs:budget OR abs:"over-search")` |

Pagination: 100 results per request, 3 s between requests (arXiv API terms of use), stop at 2,000 results per block (if a block hits the cap, split it by year and log the split).

### 4.2 Semantic Scholar Graph API — `tools/search_s2.py`

Endpoint `/graph/v1/paper/search/bulk` with `fieldsOfStudy=Computer Science`, `year=2022-<freeze year>` and the boolean equivalents of Q1-Q6 (`+` AND, `|` OR, quoted phrases); strings in `queries.json`. Semantic Scholar also covers ACL Anthology, OpenReview-hosted venues and ACM venues (SIGIR, WWW, KDD, CIKM, WSDM, ECIR), which provides the main cross-venue net. The S2 API is also used for snowballing (section 6).

### 4.3 ACL Anthology

Full-text search on aclanthology.org is not query-stable; instead we (a) rely on S2 coverage of ACL venues, and (b) download the Anthology BibTeX export (`anthology+abstracts.bib.gz`) at the freeze date and filter titles+abstracts locally with the Q1-Q6 terms (case-insensitive phrase match, same AND/OR structure). The filtered result is converted to the common CSV schema and merged.

### 4.4 OpenReview

Venues: ICLR 2023-2026, NeurIPS 2022-2026 (incl. D&B track), COLM 2024-2026, TMLR. Retrieve all submission titles/abstracts for each venue via the public OpenReview API v2 (`/notes?content.venueid=...`) and apply the same local phrase filter as for the Anthology. Withdrawn/rejected submissions are retained if they have an arXiv version (they are still scholarly output); otherwise coded E7.

### 4.5 DBLP (SIGIR, WWW, KDD, CIKM, WSDM, ECIR)

`https://dblp.org/search/publ/api?q=<term> venue:<VENUE>:&format=json&h=1000` for each title query in `queries.json:dblp_title_queries` crossed with the six venues and years 2022-freeze. DBLP indexes titles only; hits are enriched with abstracts via S2 (`/paper/DOI:<doi>`) before screening.

### 4.6 Seed corpus

`corpus/corpus_seed.csv` (179 papers assembled before the protocol was written) is merged as an additional source and reported separately in the PRISMA "identification via other methods" box. Seed papers undergo the same screening as database hits; they are not automatically included.

## 5. Deduplication

`tools/merge_dedupe.py` merges all source CSVs and collapses records in this order: (1) identical arXiv id (version stripped); (2) identical DOI (lower-cased); (3) identical normalized title (lower-case, Unicode NFKD, punctuation and whitespace removed). The record kept is the one with the most non-empty fields; venue information from peer-reviewed sources overrides "arXiv". Every merged record lists all its sources (`sources` column) and whether it was in the seed corpus (`in_seed`).

## 6. Snowballing

- **Seeds.** The 12 anchors: 2212.10511 (Adaptive retrieval / PopQA), 2212.10509 (IRCoT), 2305.06983 (FLARE), 2310.05002 (SKR), 2310.11511 (Self-RAG), 2403.10081 (DRAGIN), 2403.14403 (Adaptive-RAG), 2406.19215 (SeaKR), 2503.09516 (Search-R1), 2504.14870 (OTC), 2505.17281 (beta-GRPO / Search Wisely), 2502.11435 (SMART).
- **Round 1.** Backward (references) and forward (citations) of all 12 anchors via `search_s2.py snowball`.
- **Round k >= 2.** Backward + forward of every paper *included* in round k-1.
- **Pre-filter.** Snowball candidates go through the same title/abstract screening; to keep forward snowballing tractable for highly cited anchors (Self-RAG, Search-R1 have thousands of citations), we apply the Q1-Q6 phrase filter to the citing paper's title+abstract first and log the number removed by the filter.
- **Stopping rule.** Stop when a round yields **< 5% new included papers** relative to the cumulative included set (new_included_k / included_{k-1} < 0.05), or after 4 rounds, whichever comes first. The per-round numbers are reported in the PRISMA diagram.

## 7. Selection process (screening)

1. **Stage 0: automatic.** Remove duplicates (section 5) and records outside the date range.
2. **Stage 1: title + abstract.** Human screener labels every record `include / exclude / maybe` with an exclusion code. Independently, the LLM second screener (`tools/screen_llm.py`; temperature 0; prompt fixed in the script and versioned) labels 100% of records with label, reason and suggested taxonomy codes. Model name, version/checkpoint and date are recorded in the paper.
3. **Disagreement resolution.** Any record where either screener says `include` or `maybe` proceeds to full text. Human `exclude` + LLM `include` disagreements are re-read by the human; the final decision is logged with a reason. The LLM never makes a final decision alone.
4. **Agreement.** `tools/kappa.py sample` draws a stratified-by-source random 20% sample (fixed seed 13) *before* the human sees any LLM label for those records; the human labels it blind; `tools/kappa.py score` reports Cohen's kappa (3-class and binarized include+maybe vs exclude), percent agreement and confusion matrix, with a 95% bootstrap CI (1,000 resamples). Target kappa >= 0.6; if lower, refine the written criteria (not the prompt alone), log an amendment, and re-screen.
5. **Stage 2: full text.** Human applies I1-I4/E1-E9 on the full text; reasons recorded per excluded paper (PRISMA requires reasons at this stage).

## 8. Data extraction

Fields are defined in `corpus/extraction_schema.yaml` (taxonomy axes A/B/C/D, failure modes, models and sizes, retriever, datasets, cost metrics, code/checkpoint availability, headline claim, decision and reason). Process: LLM pre-fills from the full text (optional), the human verifies every cell against the paper; `extractor` records who did it. 10% of extracted papers are re-extracted by the human after two weeks to report intra-rater consistency on the axis codes.

## 9. Risk-of-bias / quality checklist (empirical papers only)

Each item scores 1 (yes) or 0 (no / not reported); `quality_score` = sum (0-10). Used descriptively, not for exclusion.

| # | Item |
|---|---|
| Q1 | Reports at least one **cost** metric (calls, tokens, latency or money) alongside accuracy. |
| Q2 | Uses a **fixed, documented retriever and corpus** across compared methods (no confounding of retriever and decision policy). |
| Q3 | Compares against both **never-retrieve** and **always-retrieve** baselines. |
| Q4 | Reports an **oracle / necessity-labelled** analysis (e.g. accuracy of the retrieve decision vs. closed-book correctness). |
| Q5 | Reports **multiple seeds** or confidence intervals for main results. |
| Q6 | Evaluates on **>= 1 dataset not used for training/tuning** the decision policy (out-of-distribution). |
| Q7 | Base models and sizes fully specified (incl. API version/date for closed models). |
| Q8 | **Code** released. |
| Q9 | **Checkpoints / prompts** released (training-free methods: prompts and thresholds). |
| Q10 | Reports or discusses at least one **failure mode** (over-/under-search, harm, loops) quantitatively. |

## 10. Synthesis

Narrative synthesis organized by Axis A (sections A1-A4 of the paper), with cross-tabulations A x B, A x C, A x D (`tools/corpus_stats.py`) and failure-mode coverage. No pooled meta-analysis: reported numbers are not comparable across retrievers and corpora, which is precisely why we run the unified benchmark. Reported claims are tabulated as-is with their setup.

## 11. Outputs

PRISMA 2020 flow diagram (`tools/prisma_counts.py`), corpus statistics figures (`tools/corpus_stats.py`), awesome-list README (`tools/make_awesome_list.py`), the extracted CSV, and the PRISMA 2020 checklist in the paper appendix.

## 12. Freeze and amendments

- **Freeze date:** `FREEZE_DATE` (YYYY-MM-DD). Searches are run once on this date; the raw API responses (CSV) are committed under `survey/data/raw/<source>_<date>.csv`.
- **Post-freeze update:** an optional single update search before camera-ready, reported as a separate PRISMA "update" column.
- **Amendments** are logged here with date, change and rationale:

| Date | Change | Rationale |
|---|---|---|
| 2026-12-15 | **A1. Screeners. (Superseded by A9: the statement that no human screened is wrong.)** Stage 1 was carried out by two language-model screeners, not by a human and one LLM: Qwen2.5-32B-Instruct labelled all 3,072 records of the first four sources; a second LLM screener labelled the 615-record blind sample, every record the first screener did not exclude, every curated-corpus record, 100 sampled exclusions and the 104 records added from the ACL Anthology and OpenAlex. No human labelled the record set. | Deviation from section 7, reported as such in the paper. The agreement figure measures consistency between two models. |
| 2026-12-15 | **A2. Sources.** ACL Anthology searched from the Anthology XML (`tools/search_acl.py`), not the BibTeX export. OpenAlex added (top 50 non-preprint computer-science works per block). DBLP not searched. | DBLP could not be reached. OpenAlex was used in its place to cover published venues. |
| 2026-12-15 | **A3. Deduplication.** `tools/merge_dedupe.py` now maps an arXiv DOI (`10.48550/arXiv.<id>`) to the arXiv identifier. 40 residual duplicate pairs found in audit are listed in `data/screen/v2/corrections.csv` and merged by `tools/screening_summary.py`. | The automatic step had kept 34 arXiv-DOI copies, five preprint/published pairs with changed titles and one record without identifier. |
| 2026-12-15 | **A4. Criteria (kappa below target).** Binary kappa on the blind sample was 0.43 (95% CI 0.33-0.52), below 0.6. Clarifications: (a) I2 is met when the model itself controls the number or timing of calls, even if the abstract does not present this as a decision (RL search agents, ReAct-style reference designs); (b) abstention or refusal after retrieval counts as a stopping decision under I2; (c) E5 applies only when the contribution is specific to visual retrieval, not when a call-decision paper has multimodal input. | Both screeners excluded 22 of the 179 curated-corpus papers on the abstract, including Search-R1, ZeroSearch, ReAct and IRCoT. The records have **not** been re-screened under A4; section 7 step 4 remains open. |
| 2026-12-15 | **A5. Full text.** Stage 2 has not been run for the 519 retained records outside the curated corpus. They are released as candidates (`data/screen/v2/screening_status.csv`) and are not included in the review. | Reported as a limitation in the paper. |
| 2026-12-17 | **A6. Third screener and consensus rule.** A third LLM screener (score 1-5; retain at >= 4.0) labelled all 3,900 rows of the combined set, including 1,087 new records from an update search (SciSpace, Google Scholar, PubMed). A record passes stage 1 if >= 2 of 3 screeners retain it. Single-screener records pass if that screener includes them. Sensitivity: union (1,693), majority (575), unanimous (290), and third-screener thresholds 4.0-5.0. | Pairwise kappa 0.22-0.42 (target 0.6). The third screener retains 50% of the blind sample (screener 1: 20.8%, screener 2: 12.2%), so it is used as one vote and not alone. It recovers 173 of 179 corpus papers at >= 4.0, supporting A4. |
| 2026-12-17 | **A7. Full-text stage.** Stage 2 run on retrievable reports (arXiv PDFs) for 457 retained non-corpus records (majority tier with an arXiv id; single-screener tier with third-screener score >= 4.9). Assessed by an LLM against I1 and I2 (one row per paper, evidence quote). 382 assessed, 306 included, 76 excluded (E5 51, E1 15, E2 7, E3 2, E4 1); 72 not retrieved. 341 retained records remain without full-text assessment (`candidates_pending_fulltext.csv`). Corpus papers were not re-assessed. | Replaces A5. The check is LLM-only and liberal (80% included); a human audit sample is released (`human_audit_sample.csv`). |
| 2026-12-17 | **A8. Other changes.** Window cut applied to update records (8 out of window; 46 in total). 38 update records without a year were kept. The paper is reported as "following PRISMA 2020 with deviations" and carries a checklist. Protocol not registered in a public registry. | Transparency. |

| 2026-12-18 | **A9. Correction of A1.** The second screener (screener 2) was a human, the author, not a language model; A1 and the paper draft were wrong on this point. Screener 1 (Qwen2.5-32B-Instruct) and screener 3 are language models; the full-text check was a language model (name and version not recorded). The kappa values are therefore human-vs-LLM and LLM-vs-LLM agreement. | Correction made at the author's instruction before submission. |
