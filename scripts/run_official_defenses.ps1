# Reproduce the defense numbers with the official WaNet defense implementations.
# The official code lives in third_party/wanet_official/defenses and carries
# small Windows compatibility patches documented in the report and source comments.

param(
    [string]$Python = ""
)
if (-not $Python) {
    $Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
}

$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root "data"
$ckpt = Join-Path $root "_defense_ckpt"
$ckptNoNoise = Join-Path $root "_defense_ckpt_nononoise"
$defenses = Join-Path $root "third_party\wanet_official\defenses"

# Official checkpoints must be arranged as checkpoints/<dataset>/<dataset>_all2one_morph.pth.tar.
foreach ($dataset in @("mnist", "cifar10")) {
    $dst = Join-Path $ckpt $dataset
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item (Join-Path $root "checkpoints_official\checkpoints\${dataset}_all2one_morph.pth.tar") `
        (Join-Path $dst "${dataset}_all2one_morph.pth.tar") -Force
}

# The no-noise ablation checkpoint (our 200-epoch CIFAR-10 run).
$noNoiseDst = Join-Path $ckptNoNoise "cifar10"
New-Item -ItemType Directory -Force $noNoiseDst | Out-Null
Copy-Item (Join-Path $root "results\cifar10_preact18_all2one_seed0_no_noise\checkpoint.pth.tar") `
    (Join-Path $noNoiseDst "cifar10_all2one_morph.pth.tar") -Force

# Neural Cleanse (full test set, bs=64, 20 epochs, early stop).
Push-Location (Join-Path $defenses "neural_cleanse")
foreach ($dataset in @("mnist", "cifar10")) {
    & $Python neural_cleanse.py --dataset $dataset --attack_mode all2one `
        --checkpoints $ckpt --data_root $data --result ./_nc_results `
        --n_times_test 1 --epoch 20 --bs 64 --num_workers 0 --device cuda
}
& $Python neural_cleanse.py --dataset cifar10 --attack_mode all2one `
    --checkpoints $ckptNoNoise --data_root $data --result ./_nc_results_nononoise `
    --n_times_test 1 --epoch 20 --bs 64 --num_workers 0 --device cuda
Pop-Location

# STRIP (100 clean images, 100 test inputs, 10 rounds).
Push-Location (Join-Path $defenses "STRIP")
foreach ($dataset in @("mnist", "cifar10")) {
    & $Python STRIP.py --dataset $dataset --attack_mode all2one `
        --checkpoints $ckpt --data_root $data --results ./_strip_results `
        --num_workers 0 --device cuda
}
Pop-Location

# Fine-Pruning (full filter sweep, no fine-tuning).
Push-Location (Join-Path $defenses "fine_pruning")
& $Python fine-pruning-mnist.py --dataset mnist --attack_mode all2one `
    --checkpoints $ckpt --data_root $data --num_workers 0 --device cuda
& $Python fine-pruning-cifar10-gtsrb.py --dataset cifar10 --attack_mode all2one `
    --checkpoints $ckpt --data_root $data --num_workers 0 --device cuda
Pop-Location

Write-Output "Official defense outputs are under $defenses."
