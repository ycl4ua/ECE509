# Presentation slides

## Final deck

`WaNet_Seminar.pptx` is the final 12-minute deck in the paper-seminar
template used by the reference deck: 16:9, Calibri, a small gray section label,
a 27 pt navy title, 19 pt body bullets with bold lead-ins, and a bottom-right
page number. It has 15 main slides plus 5 backup slides.

`WaNet_Seminar.pdf` is a PDF export for backup/projector safety.

Rebuild the PPTX with:

```powershell
C:\workplace\Python\python.exe make_seminar_ppt.py
```

The script writes `WaNet_Seminar.pptx` in this directory; open it in PowerPoint
and export to PDF if needed.

## Structure

- Slides 1–15: title, introduction (backdoor basics), paper threat model and
  claims, WaNet's warping idea, warping-field construction, training/testing
  pipeline, noise mode, reproduction setup, main result, how the three
  defenses work, defenses, noise-mode ablation, tighter-budget study,
  deployment stress test, strengths and limitations. Section labels cite the paper's numbering (Paper §...);
  the budget and deployment studies are marked Extension.
- Slides 16–20: backup — claims and status (2 pages),
  assumptions/discrepancies, per-seed numbers and compute, defense details.

The warping-field diagram (`figures/warp_field_diagram.png`) is generated
separately with the GPU environment, which has torch and torchvision:

```powershell
C:\workplace\_gpu_env\Scripts\python.exe make_warp_diagram.py
```
