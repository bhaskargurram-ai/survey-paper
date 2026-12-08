# Paper sources (NeurIPS Datasets & Benchmarks, arXiv first)

```
paper/
  main.tex                 # preamble, title, abstract, \input of all sections
  references.bib           # 12 anchor entries (minimal, authors TODO) + PRISMA + Datasheets
  sections/
    01_introduction.tex    # full prose
    02_formalization.tex   # full prose + formal definitions (decision model, utility,
                           #   oracle necessity labels, OSR/USR/HR, Proposition 1)
    03_taxonomy.tex        # taxonomy table + heatmap figure
    04_a1_whether.tex .. 07_a4_which_or_none.tex   # structured outlines with TODOs
    08_benchmarks_metrics.tex  # metrics survey + reporting checklist
    09_unified_study.tex   # SearchCal benchmark, experiments E1-E7 (TODOs)
    10_open_problems.tex, 11_conclusion.tex (+ limitations / broader impact)
    appendix_review_method.tex  # PRISMA flow, kappa, quality appraisal
    appendix_datasheet.tex      # Datasheet + D&B hosting/licence/maintenance
```

## The NeurIPS style file (not included on purpose)

`main.tex` loads `\usepackage[preprint]{neurips_2026}` **only if `neurips_2026.sty` is
present**; otherwise it falls back to a 1-inch-margin `article` layout and prints a warning
in the log. We do not ship or fabricate the style file. To use the official one:

1. Download the official NeurIPS 2026 LaTeX style kit from the NeurIPS website
   (Call for Papers / "Style files" link) when it is released.
2. Copy `neurips_2026.sty` (and nothing else is required) into this `paper/` directory.
3. Read the header comments of the `.sty` and the 2026 Datasets & Benchmarks call:
   - `[preprint]` gives the non-anonymous arXiv layout;
   - no option gives the anonymous submission layout;
   - `[final]` gives camera-ready;
   - the D&B track may require an extra track option or a separate style; follow the
     2026 instructions rather than assuming previous years' options.
4. If the year's file is named differently (e.g. `neurips_2025.sty` while 2026 is not out),
   change both names in the `\IfFileExists{...}{\usepackage[preprint]{...}}` line.
5. Keep the page limit and the mandatory checklist from the official kit (the NeurIPS
   paper checklist is appended after the references in the official template).

## Building

```bash
cd survey/paper
latexmk -pdf main.tex        # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Overleaf: upload `paper/` and also `../figures/` as `figures/` and change the two
`../figures/` paths in `sections/03_taxonomy.tex` and `sections/appendix_review_method.tex`.
Missing figures render as framed placeholders, so the draft always compiles.

## Filling numbers

Macros in `main.tex` (`\NumIncluded`, `\NumScreened`, `\FreezeDate`) are red TODOs; take
values from `figures/prisma.json`, `data/kappa.json` and `figures/corpus_stats.json`
produced by the tools in `../tools/`. Search for `\todo{` to find every open item.

## Bibliography

Anchor entries are minimal `@misc` records (arXiv id + title from the corpus CSV);
authors are marked `TODO: verify authors` because they could not be verified from the
build environment. Replace them with the official BibTeX, e.g.
`curl https://arxiv.org/bibtex/2310.11511`, or the ACL Anthology / OpenReview entry for
the published version.
