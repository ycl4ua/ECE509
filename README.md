# ECE 509 — Reproducing WaNet

Track A (Reproduction) of **WaNet — Imperceptible Warping-based Backdoor Attack**
(Tuan Anh Nguyen and Anh Tuan Tran, ICLR 2021).

**Team:** Yicheng Leng, Zhuo Wang

**Repository:** https://github.com/ycl4ua/ECE509

## Status (2026-12-04)

- [x] One-page proposal (`proposal/proposal.pdf`, English)
- [x] Environment: Python 3.11.9, torch 2.2.2+cu121, torchvision 0.17.2,
      kornia 0.7.2, numpy 1.26.4; CUDA works on the RTX 4070 Laptop GPU.
- [x] From-scratch implementation of the warping field, poisoning pipeline,
      noise mode, training loop, and evaluation.
- [x] Official pretrained checkpoints evaluated **with our own code**:
      MNIST clean 99.52 / attack 99.86 / noise 98.4–98.5 (paper: 99.52 / 99.86 / 98.20);
      CIFAR-10 clean 94.14 / attack 99.55 / noise 92.1–92.3 (paper: 94.15 / 99.55 / 93.55);
      GTSRB clean 98.99 / attack 98.96 / noise 99.03
      (paper: 98.97 / 98.78 / 98.01; README: 98.87 / 99.33 / 98.01).
- [x] Official CelebA checkpoint: clean 79.01 / attack 99.04 / noise 77.60
      (paper: 78.99 / 99.33 / 76.74), evaluated on the FLWRLabs parquet mirror
      of the official 19,962-image test split.
- [x] Neural Cleanse (official code, default settings): anomaly index 1.00 on
      MNIST and 1.13 on CIFAR-10 (threshold 2); both pass, consistent with the
      paper.
- [x] STRIP (official code): clean vs backdoor entropy 2.673 ± 0.210 vs
      2.695 ± 0.127 on MNIST and 2.331 ± 0.272 vs 2.306 ± 0.253 on CIFAR-10;
      the distributions overlap, consistent with the paper's "STRIP fails".
- [x] Fine-Pruning (official code, full sweep): MNIST clean accuracy collapses
      from 99.52 to 9.89 while ASR stays ~99.98 at 63/64 pruned filters;
      CIFAR-10 gives clean 56.59 / ASR 99.89 at 504/512.
- [x] Main training runs: CIFAR-10 seeds 0–2 (200 epochs) mean 94.37±0.16 /
      99.63±0.19 / 92.18±0.08; MNIST seeds 0–2 (100 epochs) mean 99.24±0.03 /
      99.04±0.23 / 98.76±0.17; GTSRB seeds 0–2 (200 epochs) mean 98.80±0.28 /
      99.75±0.01 / 98.47±0.23.
- [x] No-noise ablation: clean 94.53 / attack 99.73 / noise 75.24; noise
      accuracy drops 17 pp vs. the main model, confirming the mechanism.
      Neural Cleanse (official code): no-noise 4.43 (detected) vs. 1.13 for
      the official model (passes).
- [x] All-to-all: CIFAR-10 94.39 / 93.40 / 92.12; MNIST 99.30 / 98.73 / 98.31;
      GTSRB 98.73 / 98.05 / 98.73.
- [x] V1 data-only / architecture transfer: ASR 97.01 (PreActResNet18),
      96.16 (ResNet18), 90.02 (VGG16), 62.39 (MobileNetV2).
- [x] V2 tighter budgets: ASR 98.56 at rho_a=0.05, 96.23 at 0.02, 84.57 at
      0.01; 97.53 at s=0.35, 85.45 at s=0.25.
- [x] Fashion-MNIST: clean 91.80 / attack 77.32 / noise 90.44.
- [x] Clean baseline (CIFAR-10): clean 94.56.
- [x] Real-world transfer: GTSRB screenshot pipeline ASR 98.94 -> 29.18
      (clean 99.00); clean fine-tuning leaves ASR 83-84%; INT8/TorchScript
      leave ASR ~99%.
- [x] Test-time preprocessing robustness (CIFAR-10): JPEG-50 drops the official
      ASR from 99.48 to 14.98; resizing to 24 and back drops it to 72.52.
- [x] Pixel-wise cross-check against the official warping/poisoning code:
      max abs diff 0.0 on triggered and poisoned images; 0 / 256 label
      mismatches.
- [x] Final report (`report/report.pdf`, compiled from `report/report.tex`).
- [x] Presentation slides (`slides/WaNet_Seminar.pptx`, paper-seminar
      template; 15 main + 5 backup; PDF export in
      `slides/WaNet_Seminar.pdf`).
- [x] Demo notebook (`demo/wanet_demo.ipynb`, optional/encouraged): clean vs
      warped predictions and the JPEG-50 ASR drop, using the released checkpoint.

## Repository layout

```
ECE509_WaNet/
  README.md            setup, reproduction, and artifact notes
  requirements.txt     pinned Python 3.11 environment
  proposal/            one-page proposal (Markdown + PDF)
  src/wanet_repro/     our independent re-implementation
    warp.py            warping-field generation and grid_sample
    poison.py          on-the-fly and fixed-dataset poisoning
    data.py            datasets, transforms, post-warp augmentation
    models.py          NetC_MNIST, PreActResNet18, victim models
    train.py           training entry point
    eval.py            evaluation entry point
  configs/             experiment configuration files (to be added)
  scripts/             PowerShell entry points
  docs/
    assumptions.md     paper vs. official-code discrepancies and choices
    claims.md          Track A claims table and reproduction status
    results.md         consolidated results log
    compute.md         hardware, timings, and estimates
  report/
    report.tex         IEEEtran final report
    references.bib     bibliography
  slides/
    WaNet_Seminar.pptx  final seminar deck (paper-seminar template)
    WaNet_Seminar.pdf   PDF export for backup
    make_seminar_ppt.py build script for the PPTX
    figures/            generated slide figures
  demo/
    wanet_demo.ipynb   executable demo notebook
    demo.py            script version (saves images and JSON)
    demo_utils.py      shared helpers
  results/             checkpoints, metrics, and JSON outputs
  figures/             generated figures
  third_party/
    wanet_official/    official implementation (AGPL-3.0), reference only
  checkpoints_official/  released paper checkpoints (downloaded data)
```

## Setup

Python 3.11 with CUDA 12.1. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you use an existing environment, set `$env:PYTHON` to its interpreter
before running the scripts.

## Quick start

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) "src"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }

# Evaluate a released checkpoint with our code
& $python -m wanet_repro.eval `
  --checkpoint .\checkpoints_official\checkpoints\cifar10_all2one_morph.pth.tar `
  --dataset cifar10 --data_root .\data --device cuda

# Train a reduced-epoch reproduction run
& $python -m wanet_repro.train --dataset cifar10 --epochs 200 `
  --data_root .\data --out_dir .\results --device cuda --num_workers 0
```

The same commands are wrapped in `scripts/train_mnist.ps1`,
`scripts/train_cifar10.ps1`, and `scripts/eval_official.ps1`.

## Reproduce

- Quick (released checkpoints + main evaluations + main figures):
  `.\scripts\reproduce.ps1 -Mode Quick`
- Full (train the main and ablation runs, then evaluate):
  `.\scripts\reproduce.ps1 -Mode Full`
- Individual entry points: `scripts/train_mnist.ps1`,
  `scripts/train_cifar10.ps1`, `scripts/train_all2all.ps1`,
  `scripts/train_no_noise.ps1`, `scripts/train_clean.ps1`,
  `scripts/train_v1_precomputed.ps1`, `scripts/train_v2_budget.ps1`.
- The reported defense numbers use the official implementations:
  `.\scripts\run_official_defenses.ps1`, then regenerate the figures with
  `python scripts/make_official_defense_figures.py`. The simplified modules
  in `src/wanet_repro/defenses` are kept for reference only.
- Threat-model figure: `python scripts/make_threat_model.py`.

The Full mode takes many GPU-hours; see `docs/compute.md` for the estimate.

## Presentation

`slides/WaNet_Seminar.pptx` is the final seminar deck in the paper-seminar
template (15 main slides + 5 backup slides);
`slides/WaNet_Seminar.pdf` is a PDF export for backup. Rebuild the PPTX with
`python slides/make_seminar_ppt.py`. See `slides/README.md`.

## Demo

`demo/wanet_demo.ipynb` is a 1–2 minute notebook using the released CIFAR-10
checkpoint. It shows the clean / warped / residual images, clean vs triggered
predictions, and the JPEG-50 ASR drop. Run it with the project's Python 3.11
kernel, or run `python demo/demo.py` to regenerate `demo_grid.png`,
`demo_jpeg.png`, and `demo_results.json`. See `demo/README.md`.

## Notes

- `third_party/wanet_official` is the official AGPL-3.0 implementation. It is
  used as a reference for cross-checking and for the reported defense
  reproduction; the attack artifact is `src/wanet_repro`, written
  independently from the paper description.
- The released checkpoints are downloaded data from the paper's Google Drive
  link (via https://github.com/VinAIResearch/Warping-based_Backdoor_Attack-release)
  and are not redistributed. Place them under
  `checkpoints_official/checkpoints/` as `<dataset>_all2one_morph.pth.tar`.
- The official code pins `torch==1.5.0`, which cannot run on the RTX 4070
  (Ada, compute capability 8.9). Our implementation targets
  `torch 2.2.2+cu121`; see `docs/assumptions.md` for every compatibility
  decision and paper/code discrepancy.
- Measured training speed: MNIST ~24 s/epoch, CIFAR-10 ~44 s/epoch on the
  RTX 4070 Laptop (8 GB). A 200-epoch CIFAR-10 run is ~2.4 h; 3 seeds ~7 h.
  See `docs/compute.md` for the full estimate.
