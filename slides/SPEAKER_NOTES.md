# 12-minute presentation — speaker notes

Total: 12:00. Slides 1–12 are the talk; slides 13–17 are backup for Q\&A.
Pace: about 130 words per minute. If you run long, cut V1/V2 (slides 8–9) to
45 seconds each; never cut slide 10 (real-world transfer).

## 0:00–0:45 — Slides 1–2: title + why

"Good morning. I'm Yicheng Leng, with Zhuo Wang. This is a Track A
reproduction of WaNet, an ICLR 2021 backdoor attack that uses a subtle image
warp as the trigger.

A backdoored model passes clean validation, but misclassifies inputs carrying
a secret trigger. WaNet claims two things: the trigger is imperceptible to
humans, and it evades Neural Cleanse, Fine-Pruning, and STRIP.

We asked three questions: does it reproduce exactly, does the stealth claim
hold and under what conditions, and does it survive real-world pipelines?
Our takeaway is that a reproduction should test the claim's boundary, not only
its average."

## 0:45–2:15 — Slide 3: WaNet in one slide

- Point at the image: clean, warped, residual. "The trigger is a global elastic
  warp, not a patch."
- "A k-by-k control grid is normalized, bicubically upsampled, scaled by s,
  clipped, and applied with grid_sample."
- "The key is noise mode: with probability rho_n, apply a random warp but keep
  the clean label. The model must learn the specific warp, not pixel artifacts."
- Threat model: "The attacker controls training and ships the weights; the
  victim validates only on clean data."
- Transition: "So can we reproduce it?"

## 2:15–3:30 — Slide 4: method

- "We wrote our own implementation: warping field, poisoning, noise mode,
  training, evaluation."
- "The strongest evidence is the pixel-wise cross-check: triggered and poisoned
  images match the official code exactly; 0 of 256 label mismatches; only
  3e-8 float32 rounding on the identity grid."
- "We evaluated the released checkpoints on four datasets, and trained three
  seeds on MNIST, CIFAR-10, and GTSRB. 47 GPU-hours on one RTX 4070 Laptop."
- "This is not a wrapper around the repository."

## 3:30–4:45 — Slide 5: main result

- "Clean and attack match within 0.3 percentage points on all four datasets:
  MNIST 99.52/99.86; CIFAR-10 94.14/99.55; GTSRB 98.99/98.96; CelebA
  79.01/99.04."
- "Our own three-seed means: CIFAR-10 94.37/99.63; GTSRB 98.80/99.75; MNIST
  99.24/99.04."
- "Noise accuracy varies because the noise warp is random; we report ranges."
- Transition: "The numbers match. Now the stealth claim."

## 4:45–7:00 — Slides 6–7: defenses + noise mode

- Neural Cleanse: "CIFAR-10 official passes comfortably at 0.89. MNIST sits at
  the threshold: 1.99 in one run, 2.08 plus or minus 0.06 over three runs. The
  official README warns that Neural Cleanse is unstable. A five-epoch scan
  gives 37.4, so the verdict depends on scan budget and run variance."
- "Our 200-epoch model is marginal at 2.40; the no-noise model is clearly
  caught at 5.14."
- "STRIP: clean and backdoor entropy overlap. Fine-Pruning: clean accuracy
  collapses to 9.89 while attack stays 99.98 at 63 of 64 filters."
- Noise mode: "Removing noise mode leaves clean and attack accuracy unchanged,
  but noise accuracy drops 17 points, and Neural Cleanse goes from 0.89 to
  5.14. This is the mechanism."
- "The claim is real, but the margin is thin."

## 7:00–8:30 — Slides 8–9: V1/V2

- V1: "A data-only attacker, a fixed poisoned dataset, an unknown victim.
  ASR is 97.0 on PreActResNet18, 96.2 on ResNet18, 90.0 on VGG16, and 62.4 on
  MobileNetV2. The strong total-training-control assumption can be relaxed on
  residual networks; MobileNetV2 is a failure case, with clean accuracy only
  85.2."
- V2: "ASR is 98.6 at rho=0.05, 96.2 at 0.02, 84.6 at 0.01; 97.5 at s=0.35,
  85.5 at s=0.25. Five times less poison and a 30 percent weaker warp still
  work; the breaking point is around 0.01 and 0.25."
- Transition: "These are still benchmark experiments. The instructor's feedback
  was about realism, so we went further."

## 8:30–10:45 — Slide 10: real-world transfer (the key slide)

- "We simulated a display/capture pipeline: resize, JPEG, blur, color shift.
  GTSRB ASR falls from 98.9 to 29.2 while clean stays 99.0; CIFAR-10 falls to
  60.9."
- "JPEG-50 is even stronger: 4.8 on GTSRB, 15.0 on CIFAR-10. Blur does not
  help: ASR stays around 100."
- "Victim fine-tuning on 20 percent clean data for 10 epochs: clean accuracy is
  unchanged, ASR 83.1 for the official model and 84.3 for ours. Fine-tuning
  alone does not remove it."
- "INT8 and TorchScript keep ASR around 99 percent and 98.9 percent."
- "So ordinary JPEG/resize sanitization removes most of the attack;
  fine-tuning, blur, and quantization do not. Provenance and supply-chain
  controls remain necessary."
- "This is our answer to the realism concern: the attack is real, but its
  practical surface depends on the input and deployment pipeline."

## 10:45–11:45 — Slide 11: takeaways

- "Three things: exact reproduction; stealth is conditional; real-world
  matters."
- Limitations: "200 epochs versus 1000; no human study or physical camera
  capture; single-seed variations; simplified defenses."
- "The report and artifact are in the repository."

## 11:45–12:00 — Slide 12: thank you

"Thank you. Questions?"

---

## Likely Q\&A

1. **Why is Neural Cleanse 2.40 for your model but 0.89 official?**
   200 epochs versus 1000; the reduced-epoch model relies more on pixel
   artifacts. The no-noise model at 5.14 confirms the mechanism. Neural Cleanse
   is budget- and run-sensitive.
2. **Why only 200 epochs?**
   1000 epochs is about 12 hours per run, 36 hours for three seeds. The
   released checkpoints give exact paper numbers; we spent compute on breadth:
   three seeds, defenses, variations, and deployment.
3. **Is the attack practical?**
   The trigger is digital. JPEG/resize removes most of it; fine-tuning and
   quantization do not. The practical surface depends on the victim pipeline.
4. **What did you re-implement?**
   Everything: warping, poisoning, noise mode, training, evaluation. The
   official code is only for cross-checking; max diff 0.0, 0 of 256 labels.
5. **Why does MobileNetV2 fail?**
   The hyperparameters are tuned for PreActResNet18; its clean accuracy is also
   only 85.2. It is a failure case, not a clean architecture comparison.
6. **Ethics?**
   Public datasets, a published attack, no deployment. The work is dual-use and
   supports defense and supply-chain research.
7. **Human study or physical camera capture?**
   Not reproduced. We use a simulated display/capture proxy, which is the
   realistic pipeline we could run; the report lists this as a limitation.

## If you have 20 minutes

- Expand slide 10 with the per-condition pipeline table; walk through each row.
- Use backup slides 13–17: full claims table, assumptions/discrepancies,
  per-seed numbers and compute, defense details.
- Add a live demo: open `demo/wanet_demo.ipynb`, run the first cells, show the
  prediction flip and the JPEG-50 bar.

## Do not

- Do not read tables line by line.
- Do not claim a human study or a physical camera capture.
- Do not overinterpret the MobileNetV2 result.
- Do not say "we ran the repo"; say "we re-implemented and cross-checked".

## 讲前 5 分钟（中文提示）

- 先记住三个 headline：**exact reproduction**、**stealth is conditional**、
  **real-world matters**。
- 第 10 页至少给 2 分钟，这是老师 realism comment 的核心。
- 不要念表；用 trigger 图、NC bar chart、real-world bar chart 讲。
- 被问 NC 2.40 vs 0.89：200 vs 1000 epochs；no-noise 5.14 证明机制；
  NC 对 scan budget 和 run variance 都敏感。
- 如果讲快了，用 backup 13–17 补充；如果讲慢了，V1/V2 各压到 45 秒。
