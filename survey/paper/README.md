# Paper source: version 5 (18 December 2026)

*Know When to Search: Formalizing and Benchmarking Search Calibration in Language Models* (SEARCHCAL).
Standard `article` class (no conference style file). `main.pdf` is the compiled v5 manuscript.

Build:
```
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every number in the tables is produced by `revision_scripts/` from the per-question runs; Appendix B,
Table "Reproduction map", lists the script, inputs and CPU time for each table and figure.
`make_tables_v4.py` and `make_tables_v5.py` write `tables/`; `make_figures_v4.py` writes the data figures.

Figures that only the earlier pipeline (`scripts/paper_figures.py`) produced, such as the per-dataset Pareto
plots, are kept in `figures/` but are not used by v5. Version history is in `/CHANGELOG.md`.
