# Paper source: version 6 (18 December 2026)

*Know When to Search: Formalizing and Benchmarking Search Calibration in Language Models* (SEARCHCAL).
Standard `article` class (no conference style file). `main.pdf` is the compiled v6 manuscript.

Build:
```
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every CPU-side number in the tables is produced by `revision_scripts/` from the per-question runs; the GPU-side tables
(E5 2x2, held-out gate test, label stability, native-format agent labels, E6) are written by `make_tables_gpu.py` from
`revision_outputs/gpu_v5/`, which `import_gpu_results.py` imports from the author's GPU result summary
(`recompute_gpu_from_raw.py` recomputes all of them but the E5 table from the raw outputs in `revision_outputs/gpu_v5/raw/`); Appendix B,
Table "Reproduction map", lists the script, inputs and CPU time for each table and figure.
`make_tables_v4.py`, `make_tables_v5.py` and `make_tables_gpu.py` (in that order) write `tables/`; `make_figures_v4.py` writes the data figures.

Figures that only the earlier pipeline (`scripts/paper_figures.py`) produced, such as the per-dataset Pareto
plots, are kept in `figures/` but are not used by v6. Version history is in `/CHANGELOG.md`.
