# Presentation slides

`slides.pdf` is the 12-minute ECE 509 Track A presentation (12 main slides plus
5 backup slides). The source is `slides.tex` (Beamer, 16:9).

## Rebuild

```powershell
python make_figures.py
C:\workplace\_tex\TinyTeX\TinyTeX\bin\windows\pdflatex.exe -interaction=nonstopmode -halt-on-error slides.tex
C:\workplace\_tex\TinyTeX\TinyTeX\bin\windows\pdflatex.exe -interaction=nonstopmode -halt-on-error slides.tex
```

The second pass is needed for the total frame count in the footer.

## Structure

- Slides 1–12: title, motivation, WaNet mechanism, methodology, main results,
  defenses, noise-mode ablation, V1, V2, real-world transfer, takeaways, Q&A.
- Slides 13–17: backup — full claims table, assumptions/discrepancies,
  per-seed numbers and compute, defense details.
