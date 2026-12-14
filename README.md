# ME2605 Final Project — Why High-Frequency Helmholtz PINNs Appear to Stall

**Course:** ME2605 Training Neural Networks, Fall 2026  
**Author:** Liuming Zeng · SLAI ID 260010268  
**Report:** [`report/report.pdf`](report/report.pdf) · **Poster:** [`poster/poster.pdf`](poster/poster.pdf)

A mechanism study (project type B) with an A-style ≥10% time-to-target result.

## Summary

We reproduce the official DeepXDE 2D Helmholtz benchmark exactly — same Hammersley
points, same initial weights, same initial loss, and ten bitwise-identical Adam
steps — and show that its apparent collapse at `n ≥ 4` is a **plateau, not a wall**.
At `n = 4` the training loss holds its `u ≡ 0` value for 11,000 steps, escapes at
step 12,000 and reaches `0.169` by step 30,000; at `n = 8` it is still flat after
50,000 steps. The escape time grows about tenfold per doubling of the frequency, so
the official 5,000-step budget ends inside the plateau.

The plateau is exact: over any function class whose image under `−Δ − k₀²` is
orthogonal to the source, the residual loss is minimised by `u ≡ 0`, and the
network's low-frequency initialisation is such a class. Once a run escapes, a second
problem appears: the loss is nearly blind to modes near `|k| = k₀`, whose Helmholtz
multiplier `μ = λk + λl − k₀²` is small, so fast escapes converge to wrong solutions.

A **Dirichlet-preconditioned residual** (sine transform, weight `1/|λ − k₀²|`)
combined with a **scaled first layer** and **20 points per wavelength** reaches
`0.080 ± 0.006` at `n = 4` and `0.102 ± 0.002` at `n = 8` in 5,000 steps, where the
baseline is exactly `1.000`. At `n = 2`, a peak learning rate of `5×10⁻³` with
cosine decay cuts the time to `10⁻²` from `44.0 s` to `30.8 s` (−30.0%, every seed
≥ 10%).

## Headline results

| Experiment | Result |
|---|---|
| A-type, `n = 2`, 3 seeds | 44.0 s → **30.8 s** to `10⁻²` (30.0%); final `4.4×10⁻³` → `1.8×10⁻³` |
| Faithful frequency map, 5,000 steps | `n = 2`: `4.4×10⁻³`; `n = 4,8,16,32`: **1.000** |
| Escape time (long runs) | ≈1,200 / 12,000 / >50,000 steps at `n = 2 / 4 / 8` |
| Learning-rate × width grid | all **40** configurations exactly `1.000` at `n = 4` |
| Warm start from `n = 2` | `0.506` at `n = 4` |
| Domain decomposition (FBPINN) | `0.610` at `n = 4`, `0.340` at `n = 8` |
| **Preconditioned recipe** | **`0.080 ± 0.006`** at `n = 4`, **`0.102 ± 0.002`** at `n = 8` |

The one proposal target that was **not** reached is `10⁻²` at `n = 4`; the best is
`0.0701` at 40 points per wavelength. The report states this explicitly (Table 1).

## Repository layout

```
SLAI_260010268/      training code, job scripts, results log
  train.py           baseline / recipe / first-layer scale / Dirichlet preconditioner
  fbpinn.py          domain decomposition (S, windows, local coordinates, preconditioner)
  ngd_finetune.py    dual Gauss–Newton, plus --diagnose (tangent-space spectrum)
  verify_n4.py       checks that rule out an implementation bug
  run_*.sh           resume-safe job scripts (see below)
  RESULTS.md         every result, including retracted claims and why
report/              LaTeX source, compiled PDF, figure scripts
poster/              90×120 cm poster (PPTX + PDF) and its generator
proposal/            submitted proposal
HANDOFF.md           status / handoff notes
```

## Reproducing

All training runs are launched by shell scripts that source the Ascend environment and
skip any step whose `runs/<name>/metrics.json` already exists:

| script | what it runs |
|---|---|
| `run_all.sh` | frequency map, A-type comparison, first batch |
| `run_precond.sh` | preconditioned recipe (single network and FBPINN) |
| `run_ablation.sh` | scale × preconditioner ablation, 3 seeds |
| `run_eps.sh`, `run_eps2.sh` | preconditioner smoothing sweep |
| `run_sweep_grid.sh` | 80-run learning-rate × width sweep, two dies in parallel |
| `run_fbpinn.sh`, `run_long.sh`, `run_escape.sh`, `run_width_n8.sh`, `run_seeds.sh` | supporting runs |

Single runs can be launched directly, e.g.

```bash
python train.py --n 4 --activation sin --sampling hammersley --steps 5000
python train.py --n 4 --sampling grid --precondition --precond-eps 0.005 \
                --first-layer-scale 20 --train-per-wavelength 20
python fbpinn.py --n 8 --subdomains 4 --width 64 --lr 5e-3 --steps 5000
python ngd_finetune.py --checkpoint runs/n4_sin_ham_seed0/model.pt --diagnose
```

`runs/` holds `metrics.json`, `history.csv` and (where applicable) `diagnosis.json`
and `model.pt` for every run.

## Hardware

All efficiency measurements are on one **Ascend 910** card (two dies), CANN 8.3.RC1,
Python 3.9.9, PyTorch 2.8.0 + torch_npu 2.8.0. Local timings (used only for numerical
validation) are never compared with NPU timings.

## Documents

- [`report/report.pdf`](report/report.pdf) — 17-page report.
- [`poster/poster.pdf`](poster/poster.pdf) — 90×120 cm poster.
- [`SLAI_260010268/RESULTS.md`](SLAI_260010268/RESULTS.md) — full result log,
  including the three claims that were later retracted and the measurements that
  overturned them.
- [`HANDOFF.md`](HANDOFF.md) — working method, file map, job workflow.

## Known limitations

- One equation, one geometry, constant coefficients, smooth source.
- The A-type result covers `n = 2`; at `n ≥ 4` the comparison is in steps-to-error,
  because the baseline needs 30,000 steps to reach `0.169`.
- The preconditioner requires a structured grid (it cannot use the Hammersley points)
  and does not combine with the windowed domain-decomposition model.
- The static tangent-space diagnostic does **not** separate `n = 2` from `n = 4`; the
  paper reports that negative result rather than hiding it.
