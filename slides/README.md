# Presentation slides

## Final deck

`WaNet_Seminar.pptx` is the final 12-minute deck in the paper-seminar
template used by the reference deck: 16:9, Calibri, a small gray section label,
a 27 pt navy title, 19 pt body bullets with bold lead-ins, and a bottom-right
page number. It has 12 main slides plus 5 backup slides, and **no speaker
notes pages**.

`WaNet_Seminar.pdf` is a PDF export for backup/projector safety.

Rebuild the PPTX with:

```powershell
C:\workplace\Python\python.exe make_seminar_ppt.py
```

The script writes `WaNet_Seminar.pptx` in this directory; open it in PowerPoint
and export to PDF if needed.

## Earlier Beamer version

`slides.tex` / `slides.pdf` is the earlier Beamer deck, kept for reference.
The final PPTX above is the one to present.

## Structure

- Slides 1–12: title, introduction, background, system design, main result,
  defenses, noise mode, V1, V2, real-world transfer, strengths, weaknesses.
- Slides 13–17: backup — claims table, assumptions/discrepancies, per-seed
  numbers and compute, defense details.
