# Results log

> **Sampling correction (2026-12-12).** DeepXDE's `PDE` default sampler is
> **Hammersley**, not a regular grid or pseudo-random points. The early
> grid/random experiments below are sampling ablations, not the official
> baseline. The official DeepXDE validation and the Hammersley 3-seed
> baseline/recipe runs are the numbers to use for the report. The previous
> "33.8% faster" claim was measured on the grid ablation and is retracted as
> an official-baseline claim until the Hammersley NPU runs are in.

## 2026-12-20 — scale-up follow-up (phase C, 10 runs, 17:27–17:53)

Job `8add7a6d-c208-493f-b99c-1911db1fe1ba`, source log
`receipt-from-trainning-pool/scaleup2.txt`. 10 runs on 8 dies; all ok.

- **n=16, 40 pts/lambda** (640^2 = 409,600 points), 3 seeds:
  0.13878 / 0.13444 / 0.13939 -> **0.1375 +/- 0.0026**; identical to 20 pts/lambda
  (0.1374 +/- 0.0036) -> more resolution does nothing at n=16.
- **n=32, eps probes** at scale 160: eps=0.002 -> 0.2236, eps=0.001 -> 0.2452
  (eps=0.005 was 0.2235 +/- 0.0095) -> smoothing is not the limit.
- **3D n=4 recipe probes** (5,000 steps): scale 40 -> 0.2685, scale 80 ->
  0.2874, eps=0.002 at scale 20 -> 0.2763 (baseline scale 20: 0.2966 +/- 0.0178)
  -> all near 0.27, a floor at 5,000 steps.
- **3D n=2**: baseline at 15,000 steps 0.7552 (degraded from 0.3144 at 5,000);
  recipe at 15,000 steps **0.05093** (from 0.1557 at 5,000) -> 3D n=2 needs
  more steps, and the recipe benefits from them.

## 2026-12-20 — scale-up batch (4 cards = 8 dies, 39 runs, 14:37–16:04)

Job `6f262120-2a3a-48b6-a8d0-413c67bfb4a2` (host 10.1.30.14, devices 8–15),
source log `receipt-from-trainning-pool/scaleup.txt`. 39 runs in 87 min
(8 concurrent slots, one per die). Recipe = first-layer scale, Dirichlet
preconditioned residual eps=0.005, grid sampling 20 pts/lambda, Adam lr 1e-3,
5,000 steps unless stated.

### S1 frequency scale-up (20 pts/lambda, grid, recipe)

| n | grid | first-layer scale | final relL2 |
|---|---|---|---|
| 16 | 320^2 = 102,400 | 40 | 1.000 (fails) |
| 16 | | 80 | 0.1496 (seed 0) |
| 16 | | 160 | **0.1374 +/- 0.0036** (3 seeds: 0.1396/0.1333/0.1393) |
| 32 | 640^2 = 409,600 | 80 | 1.000 (fails) |
| 32 | | 160 | **0.2235 +/- 0.0095** (3 seeds: 0.2190/0.2344/0.2170) |
| 32 | | 320 | 0.2297 (seed 0) |
| 64 | 1280^2 = 1,638,400 | 320 | 0.4084 (seed 0, 3,661 s) |

The first-layer scale threshold doubles with n (5n rule: 20 at n=4, 40 at
n=8, 80 at n=16, 160 at n=32, 320 at n=64); below it the run stays at 1.000.
Error grows with frequency at fixed budget: 0.080 (4) -> 0.102 (8) ->
0.137 (16) -> 0.224 (32) -> 0.408 (64).

### S2 grid scale-up (fixed n, eps=0.005, scale 20 / 40)

| n | 20 pts/lambda | 40 pts/lambda | 80 pts/lambda | grid control (40 ppw, no precond/scale) |
|---|---|---|---|---|
| 4 | 0.0798 +/- 0.0059 (3) | **0.0686 +/- 0.0013** (3) | 0.0693 +/- 0.0021 (3) | 1.000 |
| 8 | 0.1018 +/- 0.0018 (3) | 0.0988 +/- 0.0010 (3) | 0.0984 +/- 0.0009 (3) | 1.000 |

Resolution helps a little (n=4: 14%, saturates at 40 ppw; n=8: 3%) and a
bigger grid alone does not leave the plateau (controls 1.000).

### S3 3D Helmholtz (train3d.py, [0,1]^3)

| setting | grid | final relL2 |
|---|---|---|
| n=2 baseline, 10 pts/lambda | 20^3 = 8,000 | 0.314 (seed 0) |
| n=2 recipe, 20 pts/lambda, scale 10 | 40^3 = 64,000 | 0.156 (seed 0) |
| n=4 baseline, 10 pts/lambda | 40^3 = 64,000 | 1.000 (seed 0) |
| n=4 recipe, 20 pts/lambda, scale 20 | 80^3 = 512,000 | **0.2966 +/- 0.0178** (3 seeds: 0.2772/0.3001/0.3124) |

The plateau reproduces in 3D (n=4 baseline 1.000) and the recipe still
reduces the error to 0.30 (vs 0.08 in 2D); 3D n=2 only reaches 0.31 (base) /
0.16 (recipe) within 5,000 steps, so 3D is simply harder at this budget.

### S4 network scale-up (recipe, 20 pts/lambda)

| n | width 150 depth 3 | width 256 depth 4 | width 512 depth 3 |
|---|---|---|---|
| 4 | 0.0798 +/- 0.0059 | 0.1044 +/- 0.0243 | 0.0779 (1 seed) |
| 8 | 0.1018 +/- 0.0018 | 0.1410 +/- 0.0255 | 0.1508 (1 seed) |

Wider/deeper networks do not help (sometimes worse): capacity is not the
bottleneck at this budget.

## 2026-12-14 — sweep-extra job finished (final log summary)

Job `SLAI_260010268-sweep-extra` exited 0 at 17:24:58
(`training-receipt-final.json`, log tail `final (2).txt`). The complete
summary tables A–E are in the tail; only the per-step curves of n = 2, 2.5,
3, 3.5, 4 are in the truncated head.

**B. Frequency sweep, 50,000 steps, 10 pts/λ Hammersley** ("loss<1 at step" =
first logged step with relL2 < 0.999):

| n | loss<1 at step | final relL2 |
|---|---|---|
| 2 | 1,000 | 1.028e-2 |
| 2.5 | 2,000 | 2.675e-2 (resonant) |
| 3 | 2,000 | 1.283e-2 |
| 3.5 | 4,000 | 0.4734 |
| 4 | 12,000 | 3.992e-2 |
| 5 | 25,000 | 1.238 (resonant) |
| 6 | 28,000 | 0.5020 |
| 8 | never | 1.000 |

Doubling pairs: n=2→4 ×12; n=2.5→5 ×12.5 (both resonant); n=3→6 ×14;
n=4→8 >×4.2 (censored at 50k). Supports the ≈10× per doubling estimate.
At 50k: n=2..3 reach 1.0–2.7e-2; n=4 0.0399; n=3.5 and 6 stall at 0.473 and
0.502; n=5 resonant 1.238; n=8 still 1.000.

**C. n=4, 30 pts/λ, ε=0.005: 0.06991** (71 s) — best single-network result,
just below 0.0701 at 40 pts/λ.

**D. FBPINN n=4 S=2, 3 seeds: 0.6096 / 0.5957 / 0.6021 → 0.602 ± 0.007.**

**E. Spurious mode (−4,1) relative to target in the recipe checkpoints:**
seed0 3.59%, seed1 4.47%, seed2 2.84% (range 2.8–4.5%). (The 35% figure in the
report belongs to the fast-escape / scale-only model, not the recipe.)

## 2026-12-14 — ablation seeds and n=5 at 50k (partial sweep-extra log)

Job `SLAI_260010268-sweep-extra`, log
`receipt-from-trainning-pool/sweep-extra.txt`. The captured log is the last
~32 KB of the job output: the k-sweep head is missing, and the tail ends at
n=6 step 9,000 (still 1.000). What is complete so far:

### Ablation, 3 seeds (n=4, 20 points/lambda, grid, 5000 steps, eps=0.1)

| arm | seeds | mean |
|---|---|---|
| neither | 1.000 / 1.000 / 1.000 | 1.000 |
| scale only | 0.6195 / 0.5877 / 0.6146 | **0.607 +/- 0.017** |
| precondition only | 1.000 / 1.000 / 1.000 | 1.000 |
| both | 0.0888 / 0.0923 / 0.0803 | **0.087 +/- 0.006** |

### n=5 at 50,000 steps — a resonant frequency

- loss 2.256e5 until step 24,000; starts decreasing at 25,000.
- relL2: 0.848 at 25k, min 0.741 at 26k, then rises to 1.238 at 50k;
  final loss 77.9 (3.5e-4 of the zero-solution value, still falling).
- **n=5 is resonant.** k0^2 = 100 pi^2 is an eigenvalue of -Delta on
  [0,1]^2 because 6^2 + 8^2 = 10^2, so ker(-Delta - k0^2) contains
  sin(6 pi x) sin(8 pi y) and sin(8 pi x) sin(6 pi y). The Dirichlet
  problem has a two-parameter family of solutions
  u* + a sin(6 pi x) sin(8 pi y) + b sin(8 pi x) sin(6 pi y).
  The run is consistent with drift along this family, and relL2 to u* is
  not a convergence measure at this frequency. Do not read the n=5 final
  as a training failure.
- For the same reason n=2.5 is resonant (3^2 + 4^2 = 5^2): treat its
  k-sweep point the same way. n=2, 3, 3.5, 4, 6, 8 are not resonant.

## 2026-12-14 — three seeds for the final recipe

Job `SLAI_260010268-seeds`. Source log:
`receipt-from-trainning-pool/seeds (2).txt`.

| n | seeds | mean |
|---|---|---|
| 4 | 0.0802 / 0.0854 / 0.0737 | **0.0798 +/- 0.0059** |
| 8 | 0.0997 / 0.1029 / 0.1028 | **0.1018 +/- 0.0018** |

Both headline numbers now have three seeds. The n=8 spread is 2% of the
value.

## 2026-12-14 — epsilon saturates below 0.02

Job `SLAI_260010268-eps2`. Source log:
`receipt-from-trainning-pool/eps2.txt`.

| eps | 0.10 | 0.05 | 0.02 | 0.01 | 0.005 |
|---|---|---|---|---|---|
| n=8 | 0.1975 | 0.1263 | 0.1026 | 0.1017 | **0.0997** |
| n=4 | 0.0888 | -- | 0.0829 | -- | **0.0802** |

The improvement saturates below eps = 0.02. Final single-network numbers:
**0.0802 at n=4 and 0.0997 at n=8**, both in 5000 steps (78 s and 75 s),
against 1.000 within the budget and 0.169 only after 30,000 steps at n=4 for
the baseline.

## 2026-12-14 — the n=8 floor was the preconditioner smoothing

Job `SLAI_260010268-eps`. Source log:
`receipt-from-trainning-pool/eps.txt`.

| n | eps 0.10 | eps 0.05 | eps 0.02 |
|---|---|---|---|
| 8 | 0.1975 | 0.1263 | **0.1026** |
| 4 | 0.0888 | -- | 0.0829 |

Grid fidelity of the trained n=8 model (rms of the preconditioned residual
against rms of the error): N=160 gives 0.0435 vs 0.0981 (ratio 2.26), N=320
gives 0.0431 vs 0.0984 (ratio 2.28). The grid resolves the error; the residual
factor of ~2 is the smoothing, and reducing eps recovers most of it.

So the 0.19-0.20 floor was not a wall: it was `eps*k0^2 = 253` at n=8
flattening exactly the near-null modes. Smaller eps is the next test
(`run_eps2.sh`).

## 2026-12-14 — width does not explain the n=8 floor either

Job `SLAI_260010268-width`. Source log:
`receipt-from-trainning-pool/width.txt`.

| configuration | relL2 |
|---|---|
| width 150, depth 3 (reference) | **0.1975** |
| width 256, depth 3 | 0.2151 |
| width 256, depth 4 | 0.2156 |

Wider and deeper is slightly worse, so capacity is ruled out. The n=8 error
floor near 0.2 is invariant to points (20/40 per wavelength), steps (5k/15k),
first-layer scale (40/60) and width (150/256). The remaining candidate is the
preconditioner's smoothing: at n=8, eps*k0^2 = 253, which flattens exactly the
modes with |mu| below that value. `run_eps.sh` tests smaller eps.

## 2026-12-14 — ablation: the two ingredients are synergistic

Job `SLAI_260010268-ablation`. Source log:
`receipt-from-trainning-pool/ablation.txt`.

All runs: grid sampling, 20 points/λ, 5000 steps.

| n | first-layer scale | precondition | relL2 |
|---|---|---|---|
| 4 | off | off | 1.000 |
| 4 | 20 | off | 0.620 |
| 4 | off | on | **1.000** |
| 4 | 20 | on | **0.0888 / 0.0923 / 0.0803** (3 seeds) |
| 8 | off | on | 1.000 |
| 8 | 40 | off | 0.530 |
| 8 | 40 | on | 0.198 |

Neither ingredient works alone:

- **Preconditioning alone leaves the run at 1.000.** The objective is now
  correct, but the network is still inside the plateau; the supervised fit
  with a normal initialisation needs about 12,000 steps to escape, and this
  budget is 5,000.
- **First-layer scaling alone escapes but lands at 0.62.** The plain residual
  cannot see the near-null modes, so the fast escape converges to a wrong
  high-frequency solution.
- Together they reach 0.089 ± 0.006 at n=4 and 0.198 at n=8: one ingredient
  leaves the plateau, the other selects the right solution.

## 2026-12-14 — n=8 hits a floor near 0.2

Job `SLAI_260010268-n8ppw40`. Source log:
`receipt-from-trainning-pool/n8ppw40.txt`.

| configuration | relL2 |
|---|---|
| 20 points/λ, 5k steps (previous best) | 0.1975 |
| **40 points/λ, 5k steps** | **0.1931** |
| 20 points/λ, **15k steps** | 0.2022 |
| 40 points/λ, first-layer scale 60 | 0.2009 |

Neither more collocation points (2% better), more steps (slightly worse), nor
a larger first-layer scale moves the error below 0.19. At n=4 doubling the
points still helps by 20% (0.0888 to 0.0701); at n=8 it does not, which points
to network capacity (width 150, depth 3 for eight wavelengths) rather than
resolution. A width test at n=8 is the natural next experiment.

## 2026-12-14 — preconditioning works for the single network, not for FBPINN

Job `SLAI_260010268-precond`. Source log:
`receipt-from-trainning-pool/precond.txt`. All runs: 5000 steps, grid
sampling, Dirichlet preconditioned residual, first-layer scale 20 (n=4) / 40
(n=8).

| run | relL2 | total |
|---|---|---|
| n=4 single, 20 points/λ | **0.0888** | 81 s |
| n=4 single, 40 points/λ | **0.0701** | 78 s |
| n=8 single, 20 points/λ | **0.1975** | 75 s |
| n=4 FBPINN S=2, 20 points/λ | 0.868 | 351 s |
| n=8 FBPINN S=4, 10 points/λ | 0.914 | 1192 s |

Comparison points: the baseline needs 30,000 steps to reach 0.169 at n=4 and
never leaves 1.000 at n=8 after 50,000 steps. The single-network
preconditioned run therefore reaches a better error at n=4 with **6x fewer
steps**, and at n=8 reaches in 5,000 steps an error the baseline never
reaches.

**FBPINN plus preconditioning fails** (0.87 at n=4, 0.91 at n=8, against
0.61 and 0.34 for FBPINN alone). The windowed sum produces sharp interface
structure; the global sine-basis inverse amplifies those interface
components and the optimiser is dominated by them. The preconditioner is
only valid when the error lives in the part of the sine basis that the grid
resolves.

Combination that works: first-layer scaling (fast escape) + Dirichlet
preconditioned residual + 20 points per wavelength.

## 2026-12-14 — preconditioned residual: the near-null modes explained

Job `SLAI_260010268-escape` (source log `escape.txt`) first showed that
adding collocation points does **not** remove the spurious modes:

| run | relL2 |
|---|---|
| n=4, first-layer scale 20, 20 points/λ | 0.620 |
| n=4, first-layer scale 20, **40 points/λ** | **0.619** |
| n=8, scale 40, 10 points/λ | 0.523 |
| n=8, scale 40, 20 points/λ | 0.512 |

### Diagnosis

FFT of the trained n=4 models: the dominant modes are exactly the target
(±4,±4), but there are spurious modes at (±1,∓4) with 35% of the amplitude.
The Helmholtz symbol at (1,4) is k0² − |k|² = 16 − 17 = −1, against −16 at
(4,4), so those modes are almost free in the residual loss while carrying a
large share of the error. This is the near-null space of the indefinite
operator, and it explains every residual-error decoupling in this project.

Adding points does not help because the near-null modes are a property of the
operator, not of the sampling. On a **10 point/λ grid the discrete operator
has its own near-null space**: for the same trained model,

| grid | rms(error) | rms(preconditioned residual) |
|---|---|---|
| 40 (10 pts/λ) | 0.362 | **0.0082** (44× smaller) |
| 80 (20 pts/λ) | 0.367 | 0.276 (1.33×) |
| 256 | 0.371 | 0.272 (1.36×) |

### The fix: Dirichlet preconditioner on a resolved grid

`precondition_residual` weights each sine-transform mode by
1/|lambda_k + lambda_l − k0²| (smoothed by eps). The transform is verified
against the explicit sine matrix (1e-15) and against synthetic errors
(‖r_p‖/‖e‖ = 1.02–1.05). Periodic FFT failed first because it ignores the
Dirichlet boundary; the sine basis fixes that.

Training results, local CPU:

| configuration | steps | relL2 |
|---|---|---|
| n=4, scale 20, precondition, **10 pts/λ** | 5,000 | 0.744 |
| n=4, scale 20, precondition, **20 pts/λ** | **2,000** | **0.126** |

With the resolved grid the loss tracks the error and the run converges
roughly 15× faster than the 30,000-step plateau: 0.126 at 2,000 steps, still
falling. `run_precond.sh` takes this to n=8 and to domain decomposition.

## 2026-12-14 — first-layer scaling: fast escape, wrong solution (local CPU)

Multiplying the first layer's weights after Glorot initialisation
(SIREN-style omega0), 600-step probe at n=4:

| scale | plateau? | final loss | test relL2 |
|---|---|---|---|
| 5 | flat | 9.07e4 | 1.000 |
| 10 | flat | 9.07e4 | 1.000 |
| 20 | escapes in <400 steps | 9.59e3 | 0.646 |

Longer runs at n=4:

| scale | ppw | steps | final loss | test relL2 |
|---|---|---|---|---|
| 20 | 10 | 5,000 | 229 | 0.725 |
| 30 | 10 | 3,000 | 187 | 0.828 |
| 40 | 10 | 3,000 | 10.9 | 0.955 |
| 20 | 20 | 5,000 | 403 | 0.621 |

**The plateau is escapable**: scale 20 leaves it in under 400 steps, against
12,000 for the baseline. But the faster escape lands on a wrong
high-frequency solution: the training loss falls two to three orders of
magnitude while the test error stalls at 0.6-0.9. This is the same
residual-error decoupling seen with Gauss-Newton on 400 points and with
Fourier features. There is a threshold between scale 10 (no effect) and
scale 20 (escape).

Conclusion: escape speed and solution accuracy are separate obstacles. A
fast escape exposes the discretisation limit. `run_escape.sh` crosses the
first-layer scale with collocation density (20/40 points per wavelength at
n=4, 10/20 at n=8) to test whether the two together reach a solution.

## 2026-12-14 — the failure is a plateau, not a wall

Job `SLAI_260010268-long`. Source log:
`receipt-from-trainning-pool/long2.txt`.

PDE loss, faithful configuration, lr 1e-3, long budgets:

| n | steps | plateau ends | final relL2 |
|---|---|---|---|
| 4 | 30,000 | **step 12,000** | **0.169** (still falling) |
| 8 | 50,000 | no escape | 1.000 |

n=4 is flat at 9.070e4 for the first 11,000 steps, then drops to 1.65e3 by
step 14,000 and decays slowly to 0.169 at step 30,000. n=8 is flat at
1.520e6 = k0^4/4 for all 50,000 steps.

A supervised fit of the exact solution shows the same structure on a
different objective: at n=4 the fit loss stays at 0.227 for ~12,000 steps
and then escapes to relL2 5.5e-2 by step 20,000; at n=2 the escape is at
about step 1,200 (local CPU, `verify_n4.py`).

**The escape time grows by roughly an order of magnitude per frequency
doubling**: ~1.2k steps at n=2, ~12k at n=4, >50k at n=8. The official
5000-step budget sits inside the n=4 plateau and an order of magnitude
short at n=8.

This reframes every earlier result:

- "n>=4 fails" means "fails within the 5000-step budget".
- The 40-configuration grid fails because all of its points lie inside the
  plateau; the plateau is robust to lr and width in that range.
- Warm start (0.506) and domain decomposition (0.34 at n=8) work by
  shortening the escape, not by finding a different solution.
- The A-type recipe at n=2 works because the target is reached faster; at
  n=4 the recipe cannot help because the run ends before the plateau ends.

Verification that this is not an implementation bug (`verify_n4.py`):
metric sanity (zeros -> 1.0, exact -> 0), exact-solution residual 6.2e-5 at
n=4, and the supervised fit above.

## 2026-12-14 — parallel sweep, corrected rerun

Job `SLAI_260010268-sweepgrid` with `FORCE=1` after fixing the missing
`--lr` flag. 80 runs, two dies in parallel, 45 minutes (07:11 to 07:55).
Source log: `receipt-from-trainning-pool/sweepgird2.txt`.

Final relative L2, mean of two seeds, constant learning rate:

| lr \ width | 50 | 100 | 150 | 200 |
|---|---|---|---|---|
| 1e-4 | 0.677 | 0.527 | 0.457 | 0.393 |
| 3e-4 | 0.513 | 0.341 | 0.168 | 0.0610 |
| **1e-3** | 0.214 | 0.0185 | **0.00419** | 0.0300 |
| 3e-3 | 0.0208 | 0.00689 | 0.0332 | 0.00976 |
| 5e-3 | 0.0194 | 0.0199 | 0.0512 | 0.0141 |

At n=4 every one of the 40 configurations returns exactly 1.000.

Findings:

1. **At n=2 the good region is narrow and centred on the baseline's own
   setting**: lr 1e-3 with width 150 gives the best final error (4.19e-3);
   width 50 never recovers, and both larger and smaller lr degrade it.
2. **At n=4 the failure is independent of both hyper-parameters**: 40
   configurations, zero exceptions. This is much stronger evidence than the
   single-point interventions.
3. A constant lr of 5e-3 ends *worse* than 1e-3 (1.41e-2 at best versus
   4.19e-3). The A-type recipe pairs 5e-3 with cosine decay: the peak buys
   speed and the decay recovers final accuracy. Constant high lr gets
   neither.

Throughput: 80 runs in 45 minutes with both dies busy, about half the
serial time.

## 2026-12-13/14 — parallel sweep (partially invalid)

Job `SLAI_260010268-sweepgrid` on atlas-15, two dies in parallel, 80 runs in
45 minutes (23:18 to 00:03). Source log:
`receipt-from-trainning-pool/sweepgrid.txt`.

**Bug: the `--lr` flag was not passed to `train.py`**, so all 80 runs used the
default lr = 1e-3. The lr dimension is therefore invalid (five identical
rows in the summary) and 64 of the runs are duplicates. The script is fixed
and a `FORCE=1` rerun is queued.

Two dimensions are still valid because they were varied correctly:

| width | 50 | 100 | 150 | 200 |
|---|---|---|---|---|
| n=2 final relL2 (mean of 2 seeds, lr 1e-3) | 0.214 | 0.0185 | **4.19e-3** | 0.030 |
| n=4 final relL2 | 1.000 | 1.000 | 1.000 | 1.000 |

- At n=2 width 150 is best; width 50 and 200 are both clearly worse, so
  capacity has a lower and an upper useful bound at this frequency.
- At n=4 all four widths are exactly 1.000: capacity is not the bottleneck.

Throughput: 80 runs completed in 45 min with two processes pinned to the two
dies, versus about 75 min serially.

## 2026-12-13 — domain decomposition (PyTorch FBPINN reimplementation)

Job `SLAI_260010268-fbpinn`. Source log:
`receipt-from-trainning-pool/fbpinn.txt`.

Partition of unity with one small network per subdomain (width 64–128, depth
3, sin), local coordinates, 5000 Adam steps, lr 5e-3 with cosine, Hammersley
10 points per wavelength.

| run | n | S | relL2 | total |
|---|---|---|---|---|
| control, S=1 | 2 | 1 | **4.072e-3** | 58 s |
| | 4 | 2 | **0.610** | 336 s |
| | 4 | 4 | **0.721** | 1164 s |
| | 8 | 4 | **0.340** | 1203 s |

Baseline reference: n=2 4.07e-3, n=4 1.000, n=8 1.000.

Findings:

1. **The S=1 control reproduces the baseline exactly** (4.072e-3 vs the
   baseline's 4.071e-3 for seed 0), so any change at S>1 is attributable to
   the decomposition and not to the implementation.
2. **Decomposition is the only intervention besides a warm start that
   improves n>=4 substantially**: 1.000 → 0.610 at n=4, 1.000 → 0.340 at
   n=8. It does not reach 1e-2 within the same step budget.
3. **The trend contradicts the "wavelengths per subnetwork" prediction.**
   At n=4, S=4 gives each window 1 wavelength yet is *worse* than S=2 with 2
   wavelengths (0.721 vs 0.610); n=8 with S=4 (2 wavelengths per window) is
   better than both (0.340). The number of wavelengths per subnetwork is
   therefore not the dominant factor, or 5000 steps shared by 16 networks is
   not a fair comparison with 4 networks.
4. The residual–error decoupling persists: at n=8 the training residual is
   0.8% of the source while the test error is 0.34.

Report as a partial success: domain decomposition is the strongest
intervention we found, but it is not a solver at this budget, and the
mechanism's quantitative prediction is not confirmed.

## 2026-12-13 — the warm-start diagnostic closes the mechanism

Job `SLAI_260010268-diag2`. Source log:
`receipt-from-trainning-pool/diag2.txt`.

The warm-start run (`n4_sin_ham_initn2_seed0`, relL2 0.506) is the only n=4
run that leaves the zero solution. Its tangent space, measured at the same
n, density and batch size as the collapsed checkpoint:

| n=4 checkpoint | m | λ_max | src @1e-6 | src @1e-8 |
|---|---|---|---|---|
| collapsed (relL2 1.000) | 400 | 6.78e5 | 0.0200 | 0.1144 |
| collapsed (relL2 1.000) | 1,760 | 3.06e6 | **0.0000** | 0.0114 |
| warm start (relL2 0.506) | 400 | 6.50e9 | 0.9977 | 1.0000 |
| warm start (relL2 0.506) | 1,760 | 3.13e10 | **0.9849** | 0.9989 |

**The reachable fraction at the working collocation set is 0.0000 in the
collapsed state and 0.9849 in the warm-started state.** Reachability is
therefore a property of the parameters, not a fixed limit imposed by the
frequency.

This reframes the mechanism as a basin problem:

- At the collapsed point the source has no reachable direction, so neither
  Adam's gradient nor a full-collocation Gauss--Newton step can move the
  network. That is why `lr = 0` at every step of the m=1,760 run.
- Once the parameters are outside that basin (warm start), the source is
  ~99% reachable and training makes real progress (1.000 → 0.506).
- Fourier features also leave the basin but converge to a wrong stationary
  point (relL2 1.232), so escape is necessary but not sufficient.
- Sub-sampled Gauss--Newton invents a reachable direction that does not
  exist for the full residual, which is why it "descends" into an
  overfitted solution.

What remains open is why the dynamics leave the basin at n=2 but not at
n=4, given that the initial reachable fraction is low at both (0.0001 vs
0.0000 at 1e-6). The λ_max ∝ k0⁴ stiffening is the natural candidate; it is
not proven here.

## 2026-12-13 — final batch: activation, density, features, warm start

Job `SLAI_260010268-final` on atlas-14 (devices 0,1).
Source log: `receipt-from-trainning-pool/final.txt`.

| run | relL2 | time | note |
|---|---|---|---|
| n=2 tanh + Fourier features | 1.002 | 79.6 s | Fourier does **not** rescue tanh |
| n=4, 20 points/wavelength | 1.000 | 54.3 s | density does not carry the message |
| n=4 + Fourier features | **1.232** | 83.1 s | moves off zero but to a wrong solution |
| n=4, warm start from n=2 | **0.506** | 54.1 s | only intervention that helps; still far from a solution |
| n=4, seed 1 | 1.000 | 56.2 s | collapse is not seed-specific |

The warm start is the one partial success: the error falls to 0.63 by step
900 and then decays slowly to 0.506 while the loss falls from 7.9e4 to 3.1e2.
It is also the only run in which the model is not stuck at u = 0.

### Diagnostics

| diag | activation | n | m | λ_max | src @1e-6 | src @1e-8 |
|---|---|---|---|---|---|---|
| `diag_sin_n2` | sin | 2 | 400 | 9.99e4 | 0.0039 | **0.1086** |
| `diag_tanh_n2` | tanh | 2 | 400 | 9.82e4 | 0.0072 | **0.1083** |
| `diag_n4_ckpt_m400` | sin | 4 | 400 | 6.78e5 | 0.0200 | 0.1144 |
| `diag_n4_ckpt_mfull` | sin | 4 | 1,760 | 3.06e6 | **0.0000** | 0.0114 |

### Two different failure modes

1. **tanh at n=2 is not a representation failure.** At the same seed-0
   initialisation, tanh and sin have the same source reachable fraction
   (0.1083 vs 0.1086) and nearly the same λ_max (9.8e4 vs 10.0e4). Giving
   tanh Fourier features does not help either (1.002). The `tanh` gap must
   therefore be a property of the optimisation dynamics, not of what the
   network can represent.
2. **n=4 is stuck at a strict minimum of the loss over the low-frequency
   subspace.** For any perturbation δu orthogonal to f,
   ‖Δu + k0²u - f‖² = ‖Δu + k0²u‖² + ‖f‖² ≥ ‖f‖², with equality only at
   u = 0. Since the network's initial output is low-frequency, u ≡ 0 is an
   exact minimum over the reachable function class, which is why the loss
   equals mean(f²) = k0⁴/4 to three digits for all 5000 steps.

### Retraction: the cross-frequency reachable fraction

The 2026-12-12 text claimed "0.170 at n=2, 0.000 at n=4". The NPU run does
not reproduce it. Density-matched, full-collocation, seed-0 initialisation:

| row | λ_max | @1e-10 | @1e-8 | @1e-6 |
|---|---|---|---|---|
| n=2, m=480, init | 1.16e5 | 0.487 | 0.099 | 0.0001 |
| n=4, m=1,760, init | 9.10e6 | 0.385 | 0.041 | 0.0000 |
| n=2, m=400, init | 9.99e4 | 0.439 | 0.109 | 0.0039 |
| n=4, m=400, collapsed ckpt | 6.78e5 | 0.365 | 0.114 | 0.0200 |
| n=4, m=1,760, collapsed ckpt | 3.06e6 | 0.432 | 0.011 | 0.0000 |

At matched density the two frequencies are close at every threshold, and at
1e-6 both are essentially zero, even though n=2 trains. **A static
tangent-space reachability measure does not separate the trainable from the
untrainable regime and must not be presented as the mechanism.**

What the table does show robustly: the fraction collapses as the batch grows,
for both n=2 (0.0039 → 0.0001 at 1e-6) and n=4 (0.0200 → 0.0000), and λ_max
grows ≈ k0⁴. Sub-sampling therefore inflates apparent reachability, which is
exactly why Gauss–Newton on 400 points descends into an overfitted solution.

## 2026-12-13 — full-collocation NGD and the density-matched diagnostic

Job `SLAI_260010268-ngdfull`. Source log:
`receipt-from-trainning-pool/ngdfull.txt`.

### n=4 Gauss–Newton with all 1,760 collocation points

| step | loss | relL2 | accepted lr |
|---|---|---|---|
| 1–30 | 9.070e4 constant | 1.000 | **0 at every step** |

All 20 backtracking levels were rejected at every step: with the full
collocation set the damped Gauss–Newton step produced no measurable decrease.
232.7 s for 30 steps (~7.8 s/step).

### The density-matched control (corrected 2026-12-13)

An earlier version of this entry reported 0.170 at n=2 and 0.000 at n=4
from a local CPU preview. The NPU run does not reproduce it: at matched
density the two frequencies give 0.099 vs 0.041 at 1e-8 and 0.0001 vs
0.0000 at 1e-6, i.e. no separation, even though n=2 trains. **A static
reachability measure is not the mechanism and must not be presented as
one.** The authoritative numbers and retraction are in the "final batch"
entry above.

What survives is the batch-size dependence at a fixed n=4 checkpoint
(0.0200 at m=400, 0.0000 at m=1,760 at 1e-6) and lambda_max ~ k0^4.
Both are used in the report; the cross-frequency claim is not.

## 2026-12-13 — long NGD runs (NPU, 10:19–10:32)

Job `SLAI_260010268-ngdlong`, `bash run_ngd_long.sh`.
Source log: `receipt-from-trainning-pool/ngdlong.txt`.

### n=4, 300 steps, m=400 of 1,760 collocation points

| step | training loss | test relL2 |
|---|---|---|
| 1 | 8.59e4 | 1.000 |
| 30 | 1.37e4 | 0.788 |
| 41 | 3.30e3 | **0.734 (minimum)** |
| 75 | 2.16e2 | 0.877 |
| 150 | 2.54e1 | 0.918 |
| 300 | **2.57** | 0.932 |

The training residual falls by a factor of **3.3e4** (rms 293 → 1.6, i.e. 0.5%
of the source rms) while the test error **rises monotonically after step 41**.
The network is fitting the PDE residual on 400 points without approximating
the solution; this is an under-constrained collocation set, not an optimizer
that cannot descend. It also means the 30-step "n=4 NGD escapes to 0.788"
result was the early part of an overfitting trajectory, not progress toward
the solution.

Follow-up running: `run_ngd_full.sh` repeats the experiment with all 1,760
points (10 per wavelength, the set Adam used) for 30 steps. **Result pending.**

### n=2, 100 steps, m=400

| step | training loss | test relL2 |
|---|---|---|
| 1 | 3.95e-2 | 1.781e-3 |
| 30 | 1.65e-2 | 1.112e-3 |
| 51 | 1.17e-2 | 1.000e-3 |
| 100 | 7.06e-3 | **8.661e-4** |

Unlike n=4, the n=2 test error decreases monotonically with the training
residual — the 400-point objective is consistent with the true solution at
this frequency. NGD costs ~1.9 s/step versus ~5.6 ms for one Adam step, so it
is a polish step, not a faster optimizer.

## 2026-12-13 — NGD re-run with the correct sampler (NPU, atlas-14)

Job `SLAI_260010268-ngdfix`, `bash run_ngd_fix.sh`, 17:14–17:20.
Source log: `receipt-from-trainning-pool/ngdfix.txt`.

The first NGD job used grid collocation points on Hammersley-trained
checkpoints; this run follows the checkpoint's sampler. The line search now
allows 20 halvings instead of 6.

| run | start relL2 | end relL2 | loss | steps | time |
|---|---|---|---|---|---|
| n=2, recipe seed 2 | 1.780e-3 | **1.112e-3** | 3.95e-2 → 1.65e-2 | 30 | 57.9 s |
| n=4, lr 1.0, damping 1e-3 | 1.000 | **0.788** | 8.59e4 → **1.37e4** | 30 | 57.8 s |
| n=4, lr 1.0, damping 0.1 | 1.000 | 0.898 | 8.59e4 → 5.71e4 | 30 | 60.5 s |
| n=4, fixed lr 1e-2 | 1.000 | 1.004 | 8.59e4 → 8.39e4 | 30 | 57.0 s |

Findings:

1. **The earlier "n=4 NGD is frozen" result was an artefact of the six-level
   backtracking.** With 20 levels the same start moves off the zero solution:
   loss falls 86% and relL2 1.000 → 0.788 in 30 steps. Accepted step sizes
   start at 1/128 and grow to 0.25–0.5 as the quadratic model becomes accurate.
2. A *smaller fixed* step (lr 1e-2) does worse than backtracking from 1.0,
   because backtracking grows the step once the local model is trustworthy.
3. NGD at n=4 is still far from a solution after 30 steps, but the loss is
   accelerating downwards at the end (2.0e4 → 1.37e4 over the last 3 steps), so
   a longer run is required before claiming either rescue or failure.

## 2026-12-12 — tangent-space spectrum vs n (NPU)

`--diagnose --no-load`, batch 400, same seed-0 initialisation for every n so
only k0 and the sampled points differ.

| n | k0 | residual rms | λ_max | ratio to previous | src reachable @1e-6 | @1e-8 |
|---|---|---|---|---|---|---|
| 2 | 12.57 | 71.7 | 9.99e4 | — | 0.0039 | 0.1086 |
| 4 | 25.13 | 293.2 | 2.01e6 | 20.1× | 0.0125 | 0.1140 |
| 8 | 50.27 | 1200.5 | 3.58e7 | 17.9× | 0.0048 | 0.1184 |
| 16 | 100.53 | 5245.2 | 6.34e8 | 17.7× | 0.0048 | 0.1190 |

- λ_max grows by a factor ≈ 17–20 per doubling of n, i.e. ≈ k0⁴ (kkᵀ carries
  two factors of k0²). The tangent-space **scale** is the part that changes
  with frequency.
- The reachable fraction at 1e-8 is flat (0.109 → 0.119) across n, and at 1e-6
  it is non-monotone. **Representational reachability does not explain the
  n=2 vs n=4 boundary**; the four-order-of-magnitude stiffening of the
  spectrum does.
- This is consistent with the NGD result: Gauss–Newton normalises the spectrum
  scale (damping is relative to mean diag(JJᵀ)), so it escapes the zero
  solution at n=4 where Adam with a fixed step does not.

## 2026-12-12 — full Hammersley sweep, one job (NPU, atlas-14)

Job `SLAI_260010268-sweep`, `bash run_all.sh`, 1 card (2 dies), 15:48–16:02.
All ten steps exited 0. Source log: `receipt-from-trainning-pool/sweep.txt`.

### Frequency map — faithful configuration

Width 150, depth 3, 5000 Adam steps, lr 1e-3, hard BC, Hammersley sampling.
The n=2 row is the 3-seed baseline mean from the earlier job.

| n | k0 | domain points | relL2 | total |
|---|---|---|---|---|
| 2 | 4π ≈ 12.6 | 400 | **4.40e-3** | 44.0 s to 1e-2 |
| 4 | 8π ≈ 25.1 | 1,600 | **1.000** | 55.5 s |
| 8 | 16π ≈ 50.3 | 6,400 | **1.000** | 60.5 s |
| 16 | 32π ≈ 100.5 | 25,600 | **1.000** | 67.7 s |
| 32 | 64π ≈ 201.1 | 102,400 | **1.000** | 221.3 s |

`relL2 = 1.000` means the prediction is the zero function: the reported loss
equals mean(f²) = k0⁴/4 to three digits at every evaluation (n=16 faithful:
2.491e7 constant for all 5000 steps), so the network never leaves u ≡ 0.

### Failure is invariant to the interventions tried

| run | configuration | relL2 |
|---|---|---|
| n=4 + recipe | lr 5e-3 + cosine decay | 1.000 |
| n=8 stress | w256, d4, 10k steps, normalized residual | 1.000 |
| n=16 stress | w256, d4, 5000 steps, normalized residual | 1.000 |
| n=32 normalized | w150, d3, residual / k0² | 1.000 |

Capacity (2.9× params), 2× steps, residual normalization and the A-type lr
recipe all fail. The failure boundary sits between n=2 and n=4 and is not a
tuning problem under any of these knobs.

### Natural gradient

| run | start relL2 | end relL2 | loss | steps | time | lr |
|---|---|---|---|---|---|---|
| n=2, from recipe seed 2 | 1.515e-3 | **1.149e-3** | 3.98e-2 → 1.54e-2 | 30 | 65.3 s | 1.0 accepted every step |
| n=4, from faithful baseline | 1.000 | 1.000 | 9.656e4 flat | 30 | 60.8 s | **0** at every step |

The n=4 run never moved a parameter: all six backtracking levels (lr down to
1/32) were rejected. **Caveat — this run is not valid as stated:** it was
executed before a bug fix, and `ngd_finetune.py` hard-coded `grid_points` for
its collocation and test sets, so a model trained on Hammersley was fine-tuned
and evaluated on a grid. The run is being repeated with the checkpoint's own
sampler and 20 backtracking levels.

### Tangent-space diagnostic (local CPU, not an efficiency measurement)

`ngd_finetune.py --diagnose --no-load` builds the checkpoint's architecture
with the same seed 0 initialisation for every n, so the parameters are
identical and only k0 and the point set differ. It projects the source
f = k0² sin(k0 x) sin(k0 y) onto the eigenspace of J Jᵀ.

| n | residual rms | λ_max | source reachable @1e-6 | @1e-8 |
|---|---|---|---|---|
| 2 | 71.7 | 9.99e4 | 0.39% | 16.5% |
| 4 | 293 | 2.01e6 | 1.25% | 17.2% |

Two conclusions:

1. **Ruled out:** "the network's tangent space cannot represent the source" is
   *not* the mechanism. At n=4 the reachable fraction is, if anything, larger
   than at n=2.
2. λ_max grows by ≈20× when k0 doubles, consistent with the k0⁴ scaling of
   J Jᵀ (the residual operator carries two factors of k0²). A Gauss–Newton step
   Δ = Jᵀ(J Jᵀ + λI)⁻¹r therefore scales like k0⁻⁴, so a step size that is
   correct at n=2 is roughly 16× too large at n=4 — which is exactly why the
   six-level backtracking (down to 1/32) exhausted without accepting a step.

## 2026-12-12 — frequency-map run definitions (not yet run on the NPU)

The n=4/8/16/32 Hammersley sweep has been redefined so every row of the
frequency map has a **faithful** run (width 150, depth 3, 5000 steps,
lr 1e-3, no residual normalization):

| script | faithful run | extra run |
|---|---|---|
| `run_ham_n4.sh` | n=4, lr 1e-3 | lr 5e-3 + cosine (A-type recipe) |
| `run_ham_n8.sh` | n=8, lr 1e-3 | w256 d4, 10k steps, normalized residual |
| `run_ham_n16.sh` | n=16, lr 1e-3 | w256 d4, 5000 steps, normalized residual |
| `run_ham_n32.sh` | n=32, lr 1e-3 | w150 d3, normalized residual |

`run_ham_ngd_n4.sh` applies the dual Gauss–Newton steps to the collapsed n=4
checkpoint, to test whether the n=4 failure is optimizer conditioning.
The earlier w256/d4 numbers for n=8/16/32 were run under a different
configuration and are not comparable rows in the frequency map.

## 2026-12-12 — official DeepXDE validation (local RTX 5070, numerical only)

The official `Helmholtz_Dirichlet_2d.py` was run with the PyTorch backend,
Hammersley sampling, `[2,150,150,150,1]`, sin activation, hard BC,
5000 Adam steps, lr=1e-3.

| n | official DeepXDE final relL2 | time |
|---|---|---|
| 2 | **1.15e-3** | 80.3 s |
| 4 | **1.00** (loss 9.07e4 constant) | 54.5 s |

Our PyTorch Hammersley port:

| n | port final relL2 | time |
|---|---|---|
| 2 | 1.97e-3 | 52.2 s |
| 4 | 1.00 | 47.6 s |

The n=2 numbers agree within 2x, and the n=4 failure is reproduced by the
official DeepXDE code. **The n>=4 collapse is not a port artifact.** These
local times are for numerical validation only; efficiency comparisons must
be done on the same NPU.

### Implementation audit vs official DeepXDE

| item | result |
|---|---|
| Hammersley domain points (n=400/1600/3600) | maxdiff **0.0** |
| Hammersley boundary points (n=80/160) | maxdiff **0.0** |
| Initial weights (DeepXDE FNN vs our net, seed 0) | maxdiff **0.0** |
| Initial PDE residual / loss | maxdiff 7e-9; loss 5207.9756 both |
| 10 consecutive Adam steps | parameter maxdiff **0.0** (bitwise) |

The implementation is algorithmically faithful: data, initialization,
residual, loss and optimizer all match. The 5000-step n=2 trajectory differs
(1.15e-3 official vs 5.84e-3 port) because long GPU runs diverge numerically
(the official run does not enable deterministic kernels; our script does).
This is a trajectory difference, not an implementation mismatch.

For the A-type comparison, baseline and recipe will both be run with the same
code and settings on the same NPU; local official-DeepXDE timings are not used
for efficiency claims.

## 2026-12-12 — valid NPU Hammersley baseline vs recipe (3 seeds)

Same NPU (Ascend 910, 2 dies), same code, Hammersley sampling, 5000 Adam steps.

| seed | baseline t(1e-2) | recipe t(1e-2) | baseline final | recipe final |
|---|---|---|---|---|
| 0 | 45.17 s | 29.49 s | 4.072e-3 | 1.505e-3 |
| 1 | 40.72 s | 35.00 s | 4.317e-3 | 2.466e-3 |
| 2 | 46.13 s | 27.96 s | 4.805e-3 | 1.540e-3 |
| mean | **44.0 s** | **30.8 s** | **4.40e-3** | **1.84e-3** |

- Time-to-1e-2 improves by **30.0%** on average; per-seed **34.7% / 14.1% /
  39.4%**, all at least 10%.
- Time to the baseline mean final error (4.40e-3): recipe **39.3 s** on
  average; the baseline reaches 4.40e-3 at 51.9 s / 54.9 s (seed 2 never
  reaches it). Per-seed comparison: 29.5% / 14.6% / seed 2 never reaches the
  baseline target; all at least 10% in the sense that the recipe does.
- Every recipe seed's final error (1.50-2.47e-3) is better than every baseline
  seed's final error (4.07-4.80e-3).
- n=2 tanh baseline: 1.152, never reaches 1e-2.

This is the A-type result to use. The earlier grid numbers are sampling
ablations, not the official baseline.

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

## 2026-12-12 — NPU baseline vs recipe (3 seeds)

n=2, sin, 5000 Adam steps. Baseline: lr=1e-3, constant. Recipe: peak lr=5e-3,
cosine decay. Same seeds.

| seed | baseline t(1e-2) | recipe t(1e-2) | baseline t(5.6e-3) | recipe t(5.6e-3) | baseline final | recipe final |
|---|---|---|---|---|---|---|
| 0 | 37.2 s | 29.2 s | 40.4 s | 36.0 s | 2.589e-3 | 2.269e-3 |
| 1 | 37.8 s | 26.6 s | 46.7 s | 33.5 s | 3.680e-2 | 1.747e-3 |
| 2 | 38.5 s | 19.3 s | 39.6 s | 23.7 s | 4.071e-3 | 1.021e-3 |
| mean | **37.8 s** | **25.0 s** | **42.2 s** | **31.1 s** | **1.45e-2** | **1.68e-3** |

- **These are grid-sampling ablation numbers, not the official DeepXDE
  baseline.** The 33.8% / 10% claims are retracted as official-baseline
  claims until the Hammersley NPU runs are complete.
- Grid ablation: time-to-1e-2 improves by 33.8% on average (37.8 s -> 25.0 s).
- Grid ablation: time-to-5.6e-3 improves by 10.9%, 28.3%, 40.2% per seed.
- The baseline final error is unstable across seeds (seed 1 ends at 3.68e-2
  after crossing 1e-2); the recipe is consistently in the 1e-3 range.

The recipe does **not** rescue the higher-frequency cases:

- n=4 sin, lr=5e-3 cosine: relL2 1.0 (no training).
- n=2 tanh, lr=5e-3 cosine: relL2 1.021 (no training).

So the speedup is specific to the sin/low-frequency regime; activation and
frequency remain the dominant mechanism.

## 2026-12-12 — dual Gauss–Newton natural-gradient PoC (local RTX 5070)

Implementation: `ngd_finetune.py`, residual-space Gauss–Newton step
`delta = J^T (J J^T + lambda I)^(-1) r`, row-by-row Jacobian, backtracking
line search.

- n=2 checkpoint `runs/curr_n2` (relL2 5.94e-2):
  - 20 NGD steps, m=400, damping=1e-3, lr=1.0
  - relL2 **5.94e-2 -> 4.77e-3** (12.5x lower)
  - residual loss 1.43e-4 -> 3.67e-6 (97% lower)
- n=4 failed checkpoint `runs/curr_n4` (relL2 0.66):
  - NGD lowers the residual on a 400-point subset but relL2 stays 0.66-0.72;
  - full 1600-point NGD reduces the residual only ~2% per step.
  - NGD does **not** rescue the high-frequency failure.

This supports the mechanism conclusion: second-order preconditioning helps
the trainable low-frequency regime, but the n=4 failure is not just
optimizer conditioning.

NPU NGD run (seed-2 recipe checkpoint, relL2 1.021e-3):

- 30 dual Gauss–Newton steps: relL2 **6.671e-4** (35% lower)
- residual loss 1.61e-2 -> 7.17e-3 (55% lower)
- 54 s; the 400x400 linear solve falls back to CPU on NPU, which is fine.

NGD is a useful final polish for an already trainable solution, but it does
not rescue the n=4 high-frequency failure.

## Frequency-scaling map (pending n=16/32)

| n | k0 = 2*pi*n | wavelengths | points (10/λ) | status |
|---|---|---|---|---|
| 2 | 4*pi ~ 12.6 | 2 | 400 | sin works (1e-3) |
| 4 | 8*pi ~ 25.1 | 4 | 1,600 | fails (1.0) |
| 8 | 16*pi ~ 50.3 | 8 | 6,400 | fails (1.0) |
| 16 | 32*pi ~ 100.5 | 16 | 25,600 | fails (1.0), 219.5 s |
| 32 | 64*pi ~ 201 | 32 | 102,400 | fails (1.0), 439.5 s |

Both n=16 and n=32 use width 256, depth 4, residual normalization, and
10 points per wavelength. The loss stays flat at the normalized source-only
value (~0.247 for n=16, ~0.248 for n=32), i.e. the network output remains
zero. The failure boundary is between n=2 and n=4 under the current recipe.

