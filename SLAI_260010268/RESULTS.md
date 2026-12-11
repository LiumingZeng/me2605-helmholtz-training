# Results log

## 2026-12-11 — first NPU baseline

- Job: `SLAI_260010268-n2-sin` (host atlas-15, devices 8,9)
- Config: n=2, activation=sin, width=150, depth=3, steps=5000, seed=0
- Final relative L2: **2.589e-3**
- Time to 1e-2: **37.6 s**
- Total: **55.2 s**
- Environment: Ascend 910, 2 dies, Python 3.9.9, torch 2.8.0+cpu,
  torch_npu 2.8.0, CANN 8.3.RC1
- Artifact: `runs/n2_sin_w150_d3_seed0/metrics.json`

Reference pilot (RTX 5070, same PyTorch code, single seed): final 5.60e-3,
time-to-1e-2 35.9 s. The NPU and GPU numbers are consistent.

## 2026-12-11 — n=2/4 sweep (NPU)

All runs: width 150, depth 3, 5000 Adam steps, seed 0, 10 points per
wavelength per dimension.

| n | activation | final rel L2 | time to 1e-2 | total time |
|---|---|---|---|---|
| 2 | sin  | **2.589e-3** | **37.2 s** | 54.3 s |
| 2 | tanh | 1.724 | never | 51.3 s |
| 4 | sin  | 1.000 | never | 54.7 s |
| 4 | tanh | 1.000 | never | 53.6 s |

At n=2, `tanh` fails to train while `sin` reaches 1e-2. At n=4, both
activations collapse to the zero output under the DeepXDE-scale recipe.
This reproduces the local pilot and is the phenomenon the project studies.

## 2026-12-11 — n=8 stress test (NPU)

- n=8, width 256, depth 4, 10k steps, 10 points/wavelength: **relL2 1.0** for
  both sin and tanh; the loss is flat at the source-only value.
- Local diagnostics: residual normalization alone, 20 points/wavelength,
  Fourier features, soft boundary, output scaling, and curriculum n=2->4->8
  did not recover the n=8 solution. The failure is not a single missing knob.

## Local recipe pilot (RTX 5070, to be confirmed on NPU)

- n=2, sin, lr=5e-3, cosine decay, 5000 steps:
  - time to 1e-2: **23.2 s** (baseline 35.9 s)
  - time to 5.6e-3: **28.2 s** (target <= 47 s)
  - final rel L2: **1.34e-3** (baseline 5.6e-3)

The recipe is being validated with 3 seeds on the NPU (`run_recipe.sh`).

