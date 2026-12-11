# ECE 509 — Reproducing WaNet

Track A (Reproduction) of **WaNet — Imperceptible Warping-based Backdoor Attack**
(ICLR 2021). Team: Yicheng Leng, Zhuo Wang.

**Repository:** https://github.com/ycl4ua/ECE509

## What this is

An independent re-implementation of WaNet's warping field, poisoning pipeline,
noise mode, training loop, and evaluation (`src/wanet_repro`). We evaluate the
released checkpoints on MNIST, CIFAR-10, GTSRB, and CelebA, train our own
three-seed models, reproduce Neural Cleanse, STRIP, and Fine-Pruning with the
official implementations, and study V1 (data-only), V2 (tighter budget), and
deployment pipelines.

Clean and attack accuracy match the paper within 0.3 pp on all four datasets;
the defense claims reproduce qualitatively. The complete claims table, threat
model, gaps, and limitations are in `report/report.pdf` (6 pages). Slides:
`slides/WaNet_Seminar.pdf`; demo: `demo/wanet_demo.ipynb`.

## Setup

Python 3.11 with CUDA 12.1. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you use an existing environment, set `$env:PYTHON` to its interpreter.

## Reproduce

- Main results, released-checkpoint evaluations, and main figures:
  `.\scripts\reproduce.ps1 -Mode Quick`
- Training runs, ablations, and training curves:
  `.\scripts\reproduce.ps1 -Mode Full`
- Defense numbers and figures (official code):
  `.\scripts\run_official_defenses.ps1`, then
  `python scripts/make_official_defense_figures.py`
- Threat-model figure: `python scripts/make_threat_model.py`

The compiled report is `report/report.pdf`; the source is `report/report.tex`.

## Data and checkpoints

Datasets are downloaded by torchvision. The released checkpoints are not
redistributed: download them from
https://github.com/VinAIResearch/Warping-based_Backdoor_Attack-release and
place them under `checkpoints_official/checkpoints/` as
`<dataset>_all2one_morph.pth.tar`.

## Layout

```
src/wanet_repro/     independent attack re-implementation
scripts/             reproduction, training, and defense entry points
report/              IEEEtran report (source + PDF)
slides/              seminar deck (15 main + 5 backup)
demo/                notebook demo
results/             result JSONs
figures/             report and slide figures
third_party/         official WaNet code (AGPL, defense reproduction)
```

## Notes

- The attack artifact is `src/wanet_repro`; the official code in
  `third_party/wanet_official` is used only for defense reproduction and
  cross-checking, and keeps its AGPL license.
- Experiments used one RTX 4070 Laptop GPU; total compute is roughly 50
  GPU-hours.
