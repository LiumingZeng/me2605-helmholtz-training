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

### 4.2 Frequency map

| n | k0 | wavelengths | points | status |
|---|---|---|---|---|
| 2 | 4π ≈ 12.6 | 2 | 400 | ✅ sin works (Hammersley: 4.40e-3) |
| 4 | 8π ≈ 25.1 | 4 | 1,600 | ❌ official DeepXDE = 1.00 |
| 4 | 8π ≈ 25.1 | 4 | 1,600 | grid ablation = 1.00 |
| 8 | 16π ≈ 50.3 | 8 | 6,400 | grid ablation = 1.00 |
| 16 | 32π ≈ 100.5 | 16 | 25,600 | grid ablation = 1.00 |
| 32 | 64π ≈ 201 | 32 | 102,400 | grid ablation = 1.00 |

**Hammersley NPU runs for n=4/8/16/32 are pending** (scripts `run_ham_n4.sh`,
`run_ham_n8.sh`, `run_ham_n16.sh`, `run_ham_n32.sh`). Do not present the grid
n=4/8/16/32 numbers as the official baseline; they are sampling ablations.

### 4.3 Natural gradient (NGD)

Implementation: `ngd_finetune.py`, dual Gauss–Newton
`Δθ = Jᵀ(JJᵀ + λI)⁻¹r`, row-by-row Jacobian, backtracking line search.

| case | start | result |
|---|---|---|
| local n=2 `curr_n2` (grid) | 5.94e-2 | **4.77e-3** in 20 steps |
| local n=4 `curr_n4` (grid) | 0.66 | 0.66–0.72; not rescued |
| NPU n=2 recipe seed2 (grid) | 1.021e-3 | **6.671e-4** in 30 steps |

These are **grid-checkpoint** results. The faithful Hammersley NGD run is
pending: `run_ham_ngd.sh` starts from `runs/n2_sin_ham_cos_seed2/model.pt`.

---

## 5. Claims status

**Valid:**
- Official DeepXDE n=2 ≈ 1e-3; n=4 = 1.00 (failure).
- Implementation audit: exact points/init/loss/10-step.
- Hammersley NPU A-type table (30.0% average, all seeds ≥10%).
- tanh/n=2 failure under Hammersley.

**Retracted / do not use as baseline:**
- The old grid `33.8%` / `10%` claims.
- Grid n=4/8/16/32 frequency numbers as official baseline (they are ablations).
- NGD grid numbers as faithful-baseline NGD (they are pilots).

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
2. Submit **one** job (none of these runs existed as of 2026-12-12):
   - `SLAI_260010268-sweep` → `bash run_all.sh`
   - Order inside the job: n4 faithful → n4 recipe → n8 faithful → n8 stress
     → n16 faithful → n16 stress → n32 faithful → n32 norm → NGD n=2 → NGD n=4.
   - ~40 min total worst case. If the scheduler kills it, **resubmit the same
     job**: every step with `runs/<dir>/metrics.json` is skipped, so it resumes.
   - `FORCE=1 bash run_all.sh` re-runs everything; the per-tag scripts remain for
     one-off reruns.
3. Paste the combined log + the `--- metrics table ---` block; update `RESULTS.md`.
   Per-step logs land in `logs/<stamp>_NN_<slug>.log`.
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
