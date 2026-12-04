# IEEE Paper Project

## Contents

- `main.tex`: complete IEEEtran manuscript.
- `references.bib`: verified core bibliography with DOI metadata.
- `figures/`: publication figures in vector PDF and 300-dpi PNG.
- `tables/`: machine-readable numerical sources used by the manuscript.
- `research/`: code/experiment/literature audits, decisions, blueprint,
  evidence map, and reviewer assessment.

## Rebuild analysis assets

From the repository root:

```bash
MPLCONFIGDIR=/tmp/mpl-paper python3 scripts/build_paper_assets.py
```

This reads only the archived benchmark and matched-addition results; it does
not refit forecasting models.

## Compile

With an IEEE LaTeX distribution installed:

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Current environment blockers

`conference-latex-template.zip` was not present in the workspace, so the draft
uses standard `\documentclass[conference]{IEEEtran}`. No `pdflatex`, `latexmk`,
`xelatex`, `lualatex`, or `tectonic` executable was available during the final
audit. Consequently `main.pdf`, rendered page count, overfull-box checks, and
visual inspection of the composed two-column PDF could not be produced here.
The individual vector/raster figures were generated and visually inspected.

Author names, affiliations, acknowledgments, and funding were not provided;
the manuscript therefore retains anonymous-review metadata rather than
inventing identity information.
