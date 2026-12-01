# Paper: STATS 295 final report

ICLR 2026 template (from github.com/ICLR/Master-Template), with the header
changed to the course name. 6–8 pages excluding references and appendix.

## Build

```bash
cd paper
latexmk -pdf main.tex        # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```

Overleaf also works: upload the whole `paper/` folder and set `main.tex` as the main file.

## Layout

| file | contents | page budget |
|---|---|---|
| `main.tex` | preamble, title, abstract, acknowledgments | |
| `sections/01_introduction.tex` | motivation, question, contributions | ~1 |
| `sections/02_related_work.tex` | background and related work | ~0.75–1 |
| `sections/03_methods.tex` | models, data, the three experiments, statistics | ~1.5 |
| `sections/04_results.tex` | results, primary-test tables, all figures | ~2.5–3 |
| `sections/05_discussion.tex` | answers, limitations, future work | ~0.75–1 |
| `sections/A_appendix.tex` | extra metrics, per-dataset tables, reproducibility | not counted |
| `references.bib` | 18 entries; check each against the published version | |
| `figures/` | copies of the PNGs from `results/exp*/` (`expN_` prefix) | |

Each section holds a blue **[Outline]** box: the claims, numbers and the
figure or table that backs each one, drawn from `results/exp*/tables.md`.
Replace each box with your prose. Red **[TODO]** marks need a fact checked.
When everything is written, set `\showoutlinefalse` in `main.tex` to hide any
leftovers. The three primary-test tables in `04_results.tex` are already
filled in from `tables.md`.

## Pacing

| by | what |
|---|---|
| Thu Dec 3 | Methods (§3) and Results (§4) in prose; fill Table 1 (dataset d, N) |
| Sat Dec 5 | Introduction (§1), Related work (§2), Discussion (§5) |
| Sun Dec 6 | Abstract, captions, cut to 8 pages, check references, hide outline |
| ~Dec 7 | Submit |

## Open checks

- Course number: STATS 295 vs STATS 210 (Canvas) in the header.
- Exact TabPFN package and model version for §3.1.
- Optional: does eye_movements have another position-like feature that leaks the label?
- Course policy on disclosing AI assistance.
