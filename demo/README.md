# Demo

A short demo of the reproduction using the released CIFAR-10 checkpoint. The
syllabus accepts a notebook (video ≤ 3 min or notebook), so this is a notebook;
no training is required and the runtime is under two minutes on the project's
RTX 4070 Laptop.

## Run

Open `wanet_demo.ipynb` in VS Code/Jupyter and select the project's Python 3.11
kernel (see `requirements.txt`), then run all cells. Alternatively, from the
repository root:

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) "src"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $python demo/demo.py --device cuda --n-eval 1000
```

The script writes `demo_grid.png`, `demo_jpeg.png`, and `demo_results.json`.

## What it shows

1. Clean, warped, and magnified residual images for eight CIFAR-10 test inputs.
2. The clean prediction (cat, ship, frog, ...) flips to the target class
   (airplane) after the warp.
3. On 1,000 test images: identity clean/ASR ≈ 94.0 / 99.7; JPEG-50 clean/ASR
   ≈ 81.2 / 14.7. The trigger is fragile to ordinary image sanitization, which
   is the deployment point discussed in the report.

Files: `wanet_demo.ipynb` (notebook), `demo.py` (script), `demo_utils.py`
(shared helpers), `demo_grid.png`, `demo_jpeg.png`, `demo_results.json`.
