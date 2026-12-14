# ME2605 Helmholtz Project — Handoff / Status

**Last updated:** 2026-12-12  
**If you are Claude resuming this project after a context compaction: read this file
first, then `SLAI_260010268/RESULTS.md`, then `SLAI_260010268/README.md`.**  
Do not re-derive the baseline or re-use old chat claims; the status below is the source of truth.

---

## 1. Project goal

- ME2605 final project: high-frequency Helmholtz PINN.
- Type B (mechanism) + A-style ≥10% speed validation.
- Proposal: `proposal/proposal.pdf` / `proposal/proposal.tex`.
- Report: 10–20 pages, Week 14.
- Core question: why does `tanh` fail at n=2 while `sin` works, and why do both
  collapse for n≥4? What training interventions help?

---

## 2. Hardware and working method

### NPU environment

- SLAI cluster, Ascend 910, **1 card = 2 dies** per job.
- CANN **8.3.RC1**, Python **3.9.9**, `torch 2.8.0+cpu`, `torch_npu 2.8.0`.
- `ASCEND_RT_VISIBLE_DEVICES=8,9` for a 1-card job.
- `torch.linalg.solve` falls back to CPU on NPU for the 400×400 NGD system; fine.

### SSH

- `ssh SLAI_260010268` (password only).
- Server **does not accept public keys**; ControlMaster is reset. Do not attempt
  key-only or multiplexed login. The dedicated key exists but is unused.
- Never use `sudo`.

### Workflow

1. Edit local repo: `D:\ME2603FinalProject\me2605-helmholtz-training`.
2. Upload:
   ```powershell
   cd D:\ME2603FinalProject\me2605-helmholtz-training
   scp -r -P 22 ".\SLAI_260010268" s260010268@10.1.30.10:/mnt/model/NN_Training/260010268/
   ```
3. Submit a job on the SLAI website:
   - **Job name:** `SLAI_260010268-<tag>`
   - **Physical cards:** `1 cards (2 die)`
   - **Startup command:**
     ```bash
     cd /mnt/model/NN_Training/260010268/SLAI_260010268
     bash run_<tag>.sh
     ```
4. Paste the job log back into the session.
5. Add the result to `SLAI_260010268/RESULTS.md`.

Only write under `/mnt/model/NN_Training/260010268/`. Do not touch other users' folders.

---

## 3. Baseline definition (critical)

The baseline is the **official DeepXDE** `Helmholtz_Dirichlet_2d.py`:

- Domain `[0,1]^2`; exact solution `u = sin(k0 x) sin(k0 y)`, `k0 = 2*pi*n`.
- Source `f = k0^2 sin(k0 x) sin(k0 y)`; Dirichlet `u=0`.
- Hard constraint `x(1-x)y(1-y)`.
- Network `[2,150,150,150,1]`, `sin` activation, **Glorot uniform**.
- 5000 Adam steps, lr `1e-3`.
- 10 points per wavelength; DeepXDE default sampling is **Hammersley**, not
  grid and not pseudo-random.
- `num_domain = (10n)^2`, `num_boundary = 4*(10n)`, `num_test = (30n)^2`.

### Official DeepXDE numerical validation

Run locally on an RTX 5070 **for numerical validation only** (not efficiency):

| n | official DeepXDE final relL2 | time |
|---|---|---|
| 2 | **1.15e-3** | 80.3 s |
| 4 | **1.00** (loss 9.07e4 constant) | 54.5 s |

Our PyTorch Hammersley port: n=2 **1.97e-3**, n=4 **1.00**.

### Implementation audit vs official DeepXDE

| item | result |
|---|---|
| Hammersley domain points (n=400/1600/3600) | maxdiff **0.0** |
| Hammersley boundary points (n=80/160) | maxdiff **0.0** |
| Initial weights (DeepXDE FNN vs our net, seed 0) | maxdiff **0.0** |
| Initial PDE residual / loss | maxdiff 7e-9; loss **5207.9756** both |
| 10 consecutive Adam steps | parameter maxdiff **0.0** (bitwise) |

Conclusion: the implementation is **algorithmically faithful**. The 5000-step
n=2 trajectory differs (1.15e-3 official vs 5.84e-3 port) because long GPU
runs diverge numerically (the official run does not enable deterministic
kernels; our script does). This is not an implementation mismatch.

**n≥4 collapse is confirmed in the official DeepXDE code (n=4).**

Official wrapper: `D:\ME2603FinalProject\deepxde_validation\official_deepxde_helmholtz.py`.

---

## 4. Valid results to use

### 4.1 A-type result — Hammersley, same NPU, 3 seeds, n=2

| seed | baseline t(1e-2) | recipe t(1e-2) | baseline final | recipe final |
|---|---|---|---|---|
| 0 | 45.17 s | 29.49 s | 4.072e-3 | 1.505e-3 |
| 1 | 40.72 s | 35.00 s | 4.317e-3 | 2.466e-3 |
| 2 | 46.13 s | 27.96 s | 4.805e-3 | 1.540e-3 |
| **mean** | **44.0 s** | **30.8 s** | **4.40e-3** | **1.84e-3** |

- Recipe = peak lr `5e-3` + cosine decay, 5000 steps.
- Time-to-1e-2 improves by **30.0%** on average; per-seed **34.7% / 14.1% /
  39.4%**, all ≥10%.
- Time to baseline final 4.40e-3: recipe **39.3 s**; baseline first reaches it
  at 51.9 s / 54.9 s (seed 2 never reaches 4.40e-3). Per-seed 29.5% / 14.6% /
  seed 2 unreachable.
- Every recipe seed's final error beats every baseline seed's final error.
- `n=2 tanh` baseline: final **1.152**, never reaches 1e-2.
- Artifacts:
  - `runs/n2_sin_ham_lr1e-3_seed{0,1,2}`
  - `runs/n2_sin_ham_cos_seed{0,1,2}`

### 4.2 Frequency map — COMPLETE (2026-12-12 sweep)

Faithful configuration everywhere (w150, d3, 5000 steps, lr 1e-3, Hammersley):

| n | k0 | points | relL2 | total |
|---|---|---|---|---|
| 2 | 4π ≈ 12.6 | 400 | **4.40e-3** | 44.0 s to 1e-2 |
| 4 | 8π ≈ 25.1 | 1,600 | **1.000** | 55.5 s |
| 8 | 16π ≈ 50.3 | 6,400 | **1.000** | 60.5 s |
| 16 | 32π ≈ 100.5 | 25,600 | **1.000** | 67.7 s |
| 32 | 64π ≈ 201.1 | 102,400 | **1.000** | 221.3 s |

`relL2 = 1.000` is the zero function: the loss is pinned at mean(f²) = k0⁴/4
(n=16: 2.491e7 for all 5000 steps), so the network never leaves u ≡ 0.
n≥4 also survives w256/d4/10k, residual normalization, and the lr 5e-3 +
cosine recipe — none of them moves the error. Full table and caveats in
`RESULTS.md`.

### 4.3 Natural gradient (NGD)

Implementation: `ngd_finetune.py`, dual Gauss–Newton
`Δθ = Jᵀ(JJᵀ + λI)⁻¹r`, row-by-row Jacobian, backtracking line search.

**Fixed 2026-12-12:** the script used to hard-code `grid_points` for its
collocation and test sets, so Hammersley-trained checkpoints were fine-tuned
and scored on a grid. It now follows `metrics.json["args"]["sampling"]`.
`--max-halvings`, `--diagnose` and `--no-load` were added.

First (invalid) run — grid points, 6 backtracking levels, retired.

Corrected run (`run_ngd_fix.sh`, Hammersley points, 20 halvings):

| case | start | 30 steps | loss |
|---|---|---|---|
| n=2 recipe seed2 | 1.780e-3 | **1.112e-3** | 3.95e-2 → 1.65e-2 |
| n=4 lr 1.0 damping 1e-3 | 1.000 | **0.788** | 8.59e4 → **1.37e4** |
| n=4 lr 1.0 damping 0.1 | 1.000 | 0.898 | 8.59e4 → 5.71e4 |
| n=4 fixed lr 1e-2 | 1.000 | 1.004 | 8.59e4 → 8.39e4 |

- The old "n=4 NGD is frozen" result was a six-level-backtracking artefact.
  With 20 levels it escapes the zero solution; accepted lr starts at 1/128 and
  grows to 0.25–0.5 as the quadratic model becomes accurate.
- **300-step follow-up (n=4, m=400 of 1,760):** the training loss falls 3.3e4×
  (8.59e4 → 2.57) but the test error bottoms at **0.734 at step 41** and then
  rises to **0.932** at step 300. So the "escape" is overfitting to 400
  collocation points, not progress toward the solution. n=2 over the same
  100 steps improves monotonically to **8.661e-4**.
- **Full collocation (m=1,760), 30 steps:** loss 9.070e4 flat, relL2 1.000,
  **accepted lr = 0 at every step** (20 halvings rejected each time).
- **Density-matched control (corrected):** the NPU numbers are 0.099 (n=2,
  m=480) vs 0.041 (n=4, m=1,760) at 1e-8, and 0.0001 vs 0.0000 at 1e-6, so a
  static reachability measure does **not** separate the regimes. The earlier
  0.170-vs-0.000 claim came from a local CPU preview and is retracted.
- Robust and used in the report: the same n=4 checkpoint gives 0.0200 at
  m=400 and 0.0000 at m=1,760 (1e-6), and λ_max ≈ k0⁴.

### 4.4 Tangent-space diagnostic (NPU, `--diagnose --no-load`)

Same seed-0 initialisation for every n, so only k0 and the points differ:

| n | residual rms | λ_max | ratio | src reachable @1e-6 | @1e-8 |
|---|---|---|---|---|---|
| 2 | 71.7 | 9.99e4 | — | 0.0039 | 0.1086 |
| 4 | 293.2 | 2.01e6 | 20.1× | 0.0125 | 0.1140 |
| 8 | 1200.5 | 3.58e7 | 17.9× | 0.0048 | 0.1184 |
| 16 | 5245.2 | 6.34e8 | 17.7× | 0.0048 | 0.1190 |

- **Ruled out:** "the tangent space cannot represent the source" — the
  reachable fraction at 1e-8 is flat (0.109 → 0.119) across n.
- **Mechanism:** λ_max grows ≈ k0⁴ (17–20× per n doubling), so the tangent
  space stiffens by four orders of magnitude while what it can represent does
  not change. This matches the NGD result: GN normalises the spectrum scale,
  Adam with a fixed step does not.

---

## 5. Claims status

**Valid:**
- Official DeepXDE n=2 ≈ 1e-3; n=4 = 1.00 (failure).
- Implementation audit: exact points/init/loss/10-step.
- Hammersley NPU A-type table (30.0% average, all seeds ≥10%).
- tanh/n=2 failure under Hammersley.
- Complete faithful frequency map: n=2 works, n=4/8/16/32 = 1.000, invariant
  to capacity, steps, residual normalization and the lr recipe.
- Tangent-space diagnostic: source reachability is *not* the bottleneck;
  λ_max ≈ k0⁴ explains the NGD step-size stall.

**Retracted / do not use as baseline:**
- The old grid `33.8%` / `10%` claims.
- All grid n=4/8/16/32 numbers as the baseline frequency map (ablations only).
- The first NGD job's numbers as "faithful NGD": it used grid collocation and
  test points on Hammersley checkpoints. The n=2 improvement is being re-run;
  the n=4 lr=0 outcome is being re-run with a deeper line search.

**Ruled out as the mechanism:**
- Capacity (w256/d4), step count, residual normalization, the lr recipe, and
  second-order optimization with full collocation — none of them moves n≥4.

**Mechanism (final, 2026-12-14): a plateau, not a wall.**
- At n=4 the PDE loss holds exactly its u=0 value for 11,000 steps, escapes
  at step 12,000, and reaches relL2 **0.169** by step 30,000 (still falling).
  At n=8 it is still flat at 1.520e6 = k0^4/4 after **50,000** steps.
- A supervised fit of the exact solution shows the same structure: escape at
  ~1,200 steps for n=2 and ~12,000 for n=4 (local CPU, `verify_n4.py`).
- **Escape time grows ~10x per frequency doubling.** The official 5,000-step
  budget ends inside the n=4 plateau and an order of magnitude short at n=8.
- Not a code bug: metric sanity (zeros -> 1.0, exact -> 0), exact-solution
  residual 6.2e-5, and the supervised fit all pass.
- The plateau itself is exact: for any class whose A u is orthogonal to f,
  the loss is minimised at u=0 (Section 8.1).
- The 40-config grid all gives 1.000 at n=4 because all of it lies inside the
  plateau, not because tuning is hopeless.
- Warm start (0.506) and domain decomposition (0.340 at n=8 in 5,000 steps
  against >50,000 for the single network) work by shortening the escape.

### 4.4 Tangent-space diagnostic (NPU, `--diagnose --no-load`)

Same seed-0 initialisation for every n, so only k0 and the points differ:

| n | residual rms | λ_max | ratio | src reachable @1e-6 | @1e-8 |
|---|---|---|---|---|---|
| 2 | 71.7 | 9.99e4 | — | 0.0039 | 0.1086 |
| 4 | 293.2 | 2.01e6 | 20.1× | 0.0125 | 0.1140 |
| 8 | 1200.5 | 3.58e7 | 17.9× | 0.0048 | 0.1184 |
| 16 | 5245.2 | 6.34e8 | 17.7× | 0.0048 | 0.1190 |

- **Ruled out:** "the tangent space cannot represent the source" — the
  reachable fraction at 1e-8 is flat (0.109 → 0.119) across n.
- **Mechanism:** λ_max grows ≈ k0⁴ (17–20× per n doubling), so the tangent
  space stiffens by four orders of magnitude while what it can represent does
  not change. This matches the NGD result: GN normalises the spectrum scale,
  Adam with a fixed step does not.

---

## 5. Claims status

**Valid:**
- Official DeepXDE n=2 ≈ 1e-3; n=4 = 1.00 (failure).
- Implementation audit: exact points/init/loss/10-step.
- Hammersley NPU A-type table (30.0% average, all seeds ≥10%).
- tanh/n=2 failure under Hammersley.
- Complete faithful frequency map: n=2 works, n=4/8/16/32 = 1.000, invariant
  to capacity, steps, residual normalization and the lr recipe.
- Tangent-space diagnostic: source reachability is *not* the bottleneck;
  λ_max ≈ k0⁴ explains the NGD step-size stall.

**Retracted / do not use as baseline:**
- The old grid `33.8%` / `10%` claims.
- All grid n=4/8/16/32 numbers as the baseline frequency map (ablations only).
- The first NGD job's numbers as "faithful NGD": it used grid collocation and
  test points on Hammersley checkpoints. The n=2 improvement is being re-run;
  the n=4 lr=0 outcome is being re-run with a deeper line search.

**Ruled out as the mechanism:**
- Capacity (w256/d4), step count, residual normalization, the lr recipe, and
  second-order optimization with full collocation — none of them moves n≥4.

**Mechanism (final, after the warm-start diagnostic 2026-12-13):**
- **Basin, not a fixed representational limit.** At n=4, m=1,760 the source
  reachable fraction is **0.0000 at the collapsed checkpoint** and **0.9849 at
  the warm-start checkpoint** (relL2 0.506). Reachability is a property of the
  parameters, so the failure is that the initial parameters sit in a
  low-reachability basin that the n=4 dynamics do not leave.
- Consequence: at the collapsed point neither Adam nor full-collocation
  Gauss–Newton has a usable direction (hence lr=0 at every step); warm start
  puts the parameters outside the basin and training then makes real progress
  (1.000 → 0.506); Fourier features escape but converge to a wrong solution
  (1.232); sub-sampled GN invents a direction and overfits.
- **Analytical:** for any δu orthogonal to f, ‖Au−f‖² = ‖Au‖² + ‖f‖² ≥ ‖f‖²,
  with equality only at u=0, so the loss is pinned at k0⁴/4 inside the
  low-frequency class.
- **Scaling:** λ_max grows ≈ k0⁴ (17–20× per doubling of n).
- **Open:** why the n=2 dynamics leave the basin and n=4 do not, given a low
  initial fraction at both (0.0001 vs 0.0000 at 1e-6).

**Do not compare local RTX 5070 timings with NPU timings.** Efficiency claims
must be same-hardware, same-code.

---

## 6. Job submission template

For every job:

- **Job name:** `SLAI_260010268-<tag>`
- **Physical cards:** `1 cards (2 die)`
- **Startup command:**
  ```bash
  cd /mnt/model/NN_Training/260010268/SLAI_260010268
  bash run_<tag>.sh
  ```

Available scripts:

| script | purpose |
|---|---|
| **`run_all.sh`** | **one submission for the whole remaining sweep**; resume-safe, per-step logs/timeouts, prints a metrics table |
| `run_ham_baseline.sh` | n=2 Hammersley baseline, 3 seeds + tanh |
| `run_ham_recipe.sh` | n=2 Hammersley recipe, 3 seeds |
| `run_ham_n4.sh` | n=4 faithful baseline **+ A-type recipe** (2 runs) |
| `run_ham_n8.sh` | n=8 faithful baseline **+ w256/d4/10k stress** (2 runs) |
| `run_ham_n16.sh` | n=16 faithful baseline + w256/d4 stress (2 runs) |
| `run_ham_n32.sh` | n=32 faithful baseline + normalized residual (2 runs) |
| `run_ham_ngd.sh` | NGD from n=2 Hammersley recipe seed 2 |
| `run_ham_ngd_n4.sh` | NGD from the collapsed n=4 Hammersley checkpoint |
| `run_ngd_fix.sh` | NGD re-run with the correct sampler + tangent-space diagnostics |
| `run_train.sh` | generic: `bash run_train.sh --n ... --sampling hammersley ...` |
| `setup_torch_npu.sh` | one-time torch_npu install (already done) |

**Config rule for the frequency map:** every n must have a run with the
*faithful* configuration (width 150, depth 3, 5000 steps, lr 1e-3, no residual
normalization) so the n rows are comparable. The w256/d4/normalized runs are
labelled stress tests and answer "is it capacity or loss scale?", not "where is
the baseline's failure boundary?".

---

## 7. File map

- Local repo: `D:\ME2603FinalProject\me2605-helmholtz-training`
- Remote project: `/mnt/model/NN_Training/260010268/SLAI_260010268`
- Results log: `SLAI_260010268/RESULTS.md`
- Job README: `SLAI_260010268/README.md`
- Training code: `SLAI_260010268/train.py`
- NGD code: `SLAI_260010268/ngd_finetune.py`
- Job scripts: `SLAI_260010268/run_*.sh`
- Proposal: `proposal/proposal.tex`, `proposal/proposal.pdf`
- Official DeepXDE wrapper: `D:\ME2603FinalProject\deepxde_validation\official_deepxde_helmholtz.py`
- Job logs: `D:\ME2603FinalProject\receipt-from-trainning-pool\*.txt`
- GitHub: https://github.com/LiumingZeng/me2605-helmholtz-training

---

## 8. Next actions

1. Upload latest code:
   ```powershell
   cd D:\ME2603FinalProject\me2605-helmholtz-training
   scp -r -P 22 ".\SLAI_260010268" s260010268@10.1.30.10:/mnt/model/NN_Training/260010268/
   ```
2. Submit **one** job: `SLAI_260010268-final` → `bash run_final.sh` (~9 min)
   - `diag_sin_n2`, `diag_tanh_n2` — RQ1: same seed-0 init, sin vs tanh
     tangent-space spectrum and source reachability.
   - `n2_tanh_ff` — RQ1: do Fourier features rescue tanh at n=2?
   - `n4_ppw20` — RQ2: 20 points per wavelength rules out sampling density.
   - `n4_ff`, `n4_warm_n2` — RQ3: Fourier features / warm start from n=2.
   - `n4_seed1` — second seed at n=4.
   - Resume-safe; each step skipped when its marker file exists.
3. Paste the log; update `RESULTS.md`, then write the report.
4. Write the report:
   - Introduction: high-frequency Helmholtz; spectral bias vs conditioning.
   - Method: DeepXDE baseline, Hammersley, sin/tanh, recipe, NGD.
   - Setup: Ascend 910, CANN 8.3, torch_npu 2.8, 3 seeds.
   - Results: A-type table, frequency map, NGD.
   - Discussion: why n≥4 fails; activation/spectral bias; NGD limits.
   - Future work: FBPINN/domain decomposition, operator learning.

---

## 9. Lessons / rules

- Always check the official sampler; DeepXDE uses **Hammersley**.
- Never claim a speedup without a same-hardware baseline.
- Keep grid/random results labelled as ablations.
- Do not delete old results; mark them.
- The server has no public-key auth and no ControlMaster; use password + scp + website jobs.
- **Every `.sh` must be LF.** A CRLF script dies with `$'\r': command not found`
  before running. `.gitattributes` now forces LF for `*.sh`/`*.py`; never edit a
  shell script through Python's text-mode `write_text()` (it writes CRLF on
  Windows). Check with:
  `python -c "from pathlib import Path; print([p for p in Path('.').rglob('*.sh') if b'\r\n' in p.read_bytes()])"`
  A crashed job can be made CRLF-proof by prefixing the startup command with
  `sed -i 's/\r$//' <script>.sh &&`.
