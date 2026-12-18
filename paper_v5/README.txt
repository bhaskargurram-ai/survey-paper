ARXIV SOURCE PACKAGE
=====================

Title
-----
Know When to Search: Formalizing and Benchmarking Search Calibration in Language Models

Author
------
Bhaskar Gurram
Independent Researcher, United States
ORCID: 0009-0005-2947-102X
Email: gurrambhaskar.ai@gmail.com

Purpose of this archive
-----------------------
This is the complete LaTeX source package for the arXiv submission (version 5,
dated 18 December 2026; revised in response to peer review). The paper is
not presented as a survey-only article. Its primary contribution is SEARCHCAL, a
formal framework and reproducible benchmark for deciding when a language model
should answer, retrieve, call a tool, continue searching, or abstain. The paper
also provides a unified empirical evaluation of 25 methods and baselines,
including seven released reinforcement-learning search agents, plus realisable
learned gates, under matched retriever, corpus, and cost accounting. The literature synthesis motivates the
framework, taxonomy, and benchmark design.

Contents
--------
- main.tex: top-level LaTeX file.
- references.bib: bibliography.
- sections/: manuscript sections and appendices.
- tables/: manuscript tables.
- figures/: all figures required by main.tex.

Compilation
-----------
Use pdfLaTeX and BibTeX from this directory:

  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex

main.tex uses a standard article layout with one-inch margins for the arXiv
build (no external or venue-specific .sty file is required or referenced). If a
future venue supplies an official style file, it should be used only for that
venue's submission and not fabricated or substituted here.

Reproducibility
---------------
Code, notebooks, derived data, screening records, benchmark results, and the
annotated corpus are available at:

  https://github.com/bhaskargurram-ai/survey-paper

Every number in this version is produced by the scripts in revision_scripts/ of
the repository patch released with this version (Appendix B, Table "Reproduction
map"); GPU and human tasks that were not run are listed in
revision_outputs/pending_gpu_or_human_tasks.md and are not reported as results.

The archive contains the manuscript source and its figures, not the raw source
corpora. The paper's benchmark appendix records dataset sources and licences;
source datasets retain their original terms. OverSearchQA (used in E5) is
licensed CC BY-NC-ND 4.0, so records derived from it are not covered by the
repository's CC BY 4.0 data licence. The public repository contains the
released derived data and code under the licences stated there.

Review-method transparency
--------------------------
The review is reported following PRISMA 2020 with deviations; it is not claimed
to be fully PRISMA-compliant. The paper explicitly reports the use of one human
screener (the author), two language-model screeners, a language-model full-text
check, low pairwise agreement, unregistered protocol amendments, incomplete
retrieval, pending full-text candidates, and the absence of a formal risk-of-bias
assessment. These limitations are part of the scientific report and should not
be removed from the arXiv version.

Public-release note
-------------------
The private human_audit_key.csv is intentionally not included in this archive or
in the public release until the blind human audit is complete. The released audit
sample does not reveal its key.

Licence
-------
The recommended arXiv licence selection is: CC BY 4.0, provided that the author
has confirmed the right to distribute the manuscript and all included figures.
The repository's code and derived-data licences are described in the manuscript
and repository. arXiv's distribution licence is accepted separately during
submission.

Generated files
---------------
No .aux, .log, .out, .blg, .fls, .fdb_latexmk, or other build-clutter files are
included in this archive.
