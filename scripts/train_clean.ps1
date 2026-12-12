$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }

& $python -m wanet_repro.train `
  --dataset cifar10 `
  --epochs 200 `
  --batch_size 128 `
  --rho_a 0 `
  --rho_n 0 `
  --tag clean `
  --data_root (Join-Path $root "data") `
  --out_dir (Join-Path $root "results") `
  --device cuda `
  --num_workers 0
