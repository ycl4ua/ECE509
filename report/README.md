# Final report

`report.tex` is the IEEEtran conference-format final report; `report.pdf` is the
compiled six-page PDF. `references.bib` contains the WaNet, BadNets, Neural
Cleanse, Fine-Pruning, STRIP, and Grad-CAM references.

## Compile

- Overleaf: upload `report.tex`, `references.bib`, and the `figures/` folder
  (the LaTeX references `../figures/...`, so keep the same relative layout).
- Local: `pdflatex report && bibtex report && pdflatex report && pdflatex report`.
