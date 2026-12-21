# ME2605 Helmholtz Project — Handoff / Status

**Last updated:** 2026-12-14 (late)  
**If you are Claude resuming after a context compaction: read this file first, then
`SLAI_260010268/RESULTS.md`.** The status below is the source of truth; do not re-derive
the baseline or reuse numbers from the chat.

---

## 0. Where we are, in one paragraph

**The experiment campaign is complete.** `SLAI_260010268-sweep-extra` exited
0 at 17:24:58 (`training-receipt-final.json`). The pasted log tail
(`final (2).txt`) carries the full summary tables A–E, including the k-sweep
table B (n = 2 … 8 at 50k) — only the per-step curves for n = 2, 2.5, 3, 3.5,
4 are in the truncated head. Report and poster are updated with all final
numbers: full escape sweep (Table 5, Fig. 3, poster obstacle chart and bullet),
30 pts/λ = 0.0699, FBPINN n=4 3 seeds 0.602 ± 0.007, spurious 2.8–4.5% over
3 recipe seeds, ablation 3 seeds, audit items #13–#21. The poster PDF
(`D:\ME2603FinalProject\ME2605_poster_helmholtz.pdf`) is rendered from the
HTML pipeline. Nothing is pending unless the full ksweep curves are wanted
for an extra curve figure (scp `logs/ksweep_*.log`).

---

## 0.1 Scale-up stage (2026-12-19, deadline ~3 days)

Teacher asked for **compute/scale-up**: bigger grids and bigger problems (not
more parallel small runs). Up to **4 cards** available. Committed `0099be2`.

New files in `SLAI_260010268/`:

- `train3d.py` — 3D Helmholtz on [0,1]^3: u*=sin(k0x)sin(k0y)sin(k0z),
  f = 2 k0^2 u*, hard bc x(1-x)y(1-y)z(1-z), Glorot init, Adam, optional 3D
  Dirichlet sine-transform preconditioner (mu = lam_k+lam_l+lam_m-k0^2).
  Verified by `verify3d.py` locally: exact-solution residual 1.5e-5 (n=2) /
  6.6e-5 (n=4); preconditioner ratios match (8,8,8) / (4,4,4) / (3,4,5).
- `scaleup.py` — 4-card worker pool. Reads ASCEND_RT_VISIBLE_DEVICES
  (comma list; each entry = one die slot), launches tasks concurrently,
  skips any run whose metrics.json exists, logs to logs/scaleup/<name>.log,
  prints a summary table at the end.
  - Phase A (32 tasks, longest first): S1 n=16 s{40,80,160} ppw20 eps.005
    seed0, n=32 s{80,160,320} ppw20 seed0; S2 n=4 ppw{40,80} x 3 seeds,
    n=8 ppw{40,80} x 3 seeds, controls n=4/n=8 ppw40 baseline (no precond,
    no scale); S3 3D n2 base ppw10, n2 recipe ppw20 s10, n4 base ppw10,
    n4 recipe ppw20 s20 seed0; S4 w256 d4 n4 + n8 x 3 seeds, w512 d3
    n4 + n8 seed0.
  - Phase B (after A): seeds 1–2 for the best first-layer scale at n=16 and
    n=32; 3D n4 recipe seeds 1–2 if it trained (else an s40 probe); last,
    optional n=64 s320 ppw20 seed0 (1.64M pts, may be slow/OOM).
  - Task names: `runs/su_*` (2D), `runs3d/su3d_*` (3D).
- `run_scaleup.sh` — launcher: cd → `source ./env.sh` → `"$PY" -u scaleup.py`.

Submit with **4 cards**; startup:

```bash
cd /mnt/model/NN_Training/260010268/SLAI_260010268 && sed -i 's/\r$//' run_scaleup.sh && bash run_scaleup.sh
```

When the log arrives: read the `=== SCALEUP SUMMARY ===` table at the end
(and the `[ok]/[FAIL] name slot time` lines); if the job was cut, resubmit
the same command (resume-safe).

**DONE (2026-12-21): both scale-up batches finished.** `scaleup.txt` (39
runs, 14:37–16:04, job `6f262120…`) and `scaleup2.txt` (10 runs, 17:27–17:53,
job `8add7a6d…`), all ok on 8 dies. Headline results are in RESULTS.md
(2026-12-20 entries) and in the new Section 11 "Scale-up: frequency, grid,
dimension, and width" of the report (3 tables). Report is now 19 pages
(limit 20), deliverable copied to
`D:\ME2603FinalProject\ME2605_report_helmholtz.pdf`.
Scale-up numbers: n=16 0.1374±0.0036 (scale 160), n=32 0.2235±0.0095 (160),
n=64 0.408 (320); grid 40 pts/λ: n=4 0.0686±0.0013, n=8 0.0988±0.0010,
n=16 0.1375±0.0026 (no gain), controls 1.000; 3D n=4 baseline 1.000, recipe
0.2966±0.0178 (scale 20; probes s40 0.268, s80 0.287, eps 0.002 0.276);
width 256/d4 and 512/d3 do not help; 3D n=2 recipe 15k steps 0.0509.

---

## 1. Project definition

- ME2605 final project, **type B mechanism study + A-style ≥10% speed-up**.
- Task: the official DeepXDE 2D Helmholtz benchmark, `-Δu - k0²u = f` on [0,1]²,
  `u=0` on the boundary, `k0 = 2πn`, exact `u = sin(k0x)sin(k0y)`.
- Baseline: `[2,150,150,150,1]` sin network, hard boundary factor, 10 points per
  wavelength, 5000 Adam steps at lr 1e-3, **Hammersley** sampling.
- Hardware: one **Ascend 910** card (2 dies), CANN 8.3.RC1, Python 3.9.9,
  torch 2.8.0+cpu, torch_npu 2.8.0.

---

## 2. Canonical results (use these)

### A-type, n = 2 (3 seeds, same NPU)

| | time to 10⁻² | final rel. L² |
|---|---|---|
| baseline, lr 1e-3 | 44.0 s | 4.40e-3 |
| recipe, peak 5e-3 + cosine | **30.8 s (−30.0%)** | **1.84e-3** |

Per-seed reductions 34.7 / 14.1 / 39.4% (every seed ≥ 10%).

### Frequency map at the official 5,000 steps

n=2: 4.40e-3. **n = 4, 8, 16, 32: exactly 1.000** (the zero solution).

### Long runs (the plateau)

| n | steps | loss starts to decrease at | final |
|---|---|---|---|
| 4 | 30,000 | 12,000 | 0.169 (still falling) |
| 5 | 50,000 | 25,000 | 1.238 (min 0.741 at 26k) — **resonant** |
| 8 | 50,000 | never | 1.000 |

**n=5 is a resonant frequency**: k0² = 100π² is an eigenvalue of −Δ on [0,1]²
because 6²+8²=10², so the Dirichlet problem has a two-parameter family of
solutions u* + a sin(6πx)sin(8πy) + b sin(8πx)sin(6πy) and the distance to u*
is not a convergence measure. The run's loss falls to 77.9 (3.5e-4 of the
zero-solution value) while the error to u* goes 0.741 → 1.238; do not read it
as a training failure. **n=2.5 is resonant too (3²+4²=5²)** — when the k-sweep
data arrives treat its point the same way. n=2, 3, 3.5, 4, 6, 8 are not
resonant.

n=4 at 50k and n = 2, 2.5, 3, 3.5 at 50k are in the **ksweep head that was cut
from the pasted log**; n=6 was running (step 9,000, still 1.000 at capture).

### Interventions

| method | result |
|---|---|
| lr 5e-3 + cosine at n=4 | 1.000 |
| width 256 / depth 4 | 1.000 |
| residual normalisation | 1.000 |
| Fourier features | 1.232 (worse than zero) |
| warm start from n=2 | 0.506 |
| FBPINN n=4 S=2 / S=4 | 0.610 / 0.721 |
| FBPINN n=8 S=4 | 0.340 |
| **preconditioned recipe** | **n=4 0.0798 ± 0.0059; n=8 0.1018 ± 0.0018** |

Preconditioned recipe = first-layer scale 20 (n=4) / 40 (n=8) + Dirichlet
preconditioned residual (sine transform, weight 1/|λ−k0²|, ε=0.005) + 20 points/λ,
5,000 steps, grid sampling. Wall clock 78–81 s vs 345 s for the baseline's 30,000-step
run at n=4.

Ablation (ε=0.1, 20 pts/λ, 5,000 steps, **3 seeds per arm** now):
preconditioner only **1.000** (1.000/1.000/1.000), scale only
**0.607 ± 0.017** (0.619/0.588/0.615), both **0.087 ± 0.006**
(0.089/0.092/0.080), neither **1.000**.

### Diagnostics

- Grid 5 lr × 4 widths × 2 seeds = 40 runs per n. n=4: all 1.000. n=2: best 4.19e-3
  at lr 1e-3, width 150; width 50 never recovers.
- Helmholtz multipliers at n=4 on the 40×40 grid: target (8,8) μ=588, observed (2,8)
  μ≈16, closest (4,7) μ=4.2 → 141× cheaper.
- Preconditioned residual vs error: 44× too small on the 40 grid (10 pts/λ), 1.33×
  on 80 (20 pts/λ), 1.36× on 256.
- ε sweep at n=8: 0.1→0.1975, 0.05→0.1263, 0.02→0.1026, 0.01→0.1017, 0.005→0.0997;
  saturates below 0.02.
- NGD: n=2 1.78e-3→8.66e-4 in 100 steps (polish, 1.9 s/step). n=4 with m=400
  overfits (test error 0.734 min → 0.932); with m=1760 the line search accepts
  nothing (lr=0).

---

## 3. Claims status

**Valid:** everything in section 2.
**Retracted / do not use:**
- The "0.170 at n=2 vs 0.000 at n=4" cross-frequency reachability claim (m was not
  matched; NPU gives 0.099 vs 0.041 at 1e-8, no separation).
- Grid-sampling numbers as "the baseline" — they are ablations; the baseline is
  Hammersley.
- "n ≥ 4 does not train" without the "within the 5,000-step budget" qualifier.
**Pending:** the "≈10× per doubling" scaling claim (currently n=2 supervised proxy +
n=4 30k); ksweep replaces it with a measured curve.

---

## 4. What is done / what is missing

`receipt-from-trainning-pool/sweep-extra.txt` (17:11) is a **tail of the job log**
(the last ~32 KB). Already received and applied:

- (A) ablation seeds 1–2 → 3-seed arms in report §10.5 Table 13, fig_ablation,
  poster panel 3/5.
- (B) n=5 at 50k → resonant-frequency result in report §5.1 Table 5 + paragraph,
  poster panel 6.
- Audits #13 (local-GPU qualifier), #15 (≈80 s), #17 (timing caveat), #18
  (20×2 badge), #20 (3-seed ablation) — done.

**Still missing:**

1. **The k-sweep head**: n = 2, 2.5, 3, 3.5, 4 at 50k. Not in the pasted log
   (no `=== K-SWEEP END`). Get it by scp of
   `runs/n{2,2p5,3,3p5,4}_sin_ham_50k_seed0/{metrics.json,history.csv}` or the
   log head / `logs/ksweep_*.log`. **n=2.5 is resonant** (3²+4²=5²) — mark it;
   estimate the growth law only from non-resonant points (2, 3, 3.5, 4, 6, 8).
2. n=6 at 50k (at step 9,000, still 1.000 when the log was captured).
3. (C) n=4, 30 pts/λ, ε=0.005.
4. (D) FBPINN n=4 S=2 seeds 1–2.
5. (E) mode statistics on the 3 recipe checkpoints.

When the rest arrives:

- Report §5.1 / Table 5: add the k-sweep rows and the n=6 row; rewrite the
  "tenfold per doubling" sentence from the measured points (abstract, intro,
  §5.1, conclusion); keep n=2.5 / n=5 marked resonant.
- Report §10: 30 pts/λ row if it beats 0.0701 (and Table 1); §10.1 spurious range
  (was "35%" from one checkpoint); Limitations: FBPINN n=4 will have 3 seeds,
  n=8 stays one seed; Table 1.
- Poster: `figs_poster.py` `escape()` reads only `long2.txt` — make it read the
  ksweep log + sweep-extra.txt, plot every n to 50k on one axis; replace the
  scaling bullet in `build_poster.py`; re-render (section 7), copy the PDF;
  mode-stat range if it fits.
- `RESULTS.md` entry, commit, push.

---

## 5. Known audit items (apply with the new numbers)

| # | where | issue | status |
|---|---|---|---|
| 13 | report 3.3 | "official code reaches 1.15e-3" lacks the local-GPU qualifier | done |
| 14 | poster | "≈1.2k at n=2" is a supervised-fit proxy → replace with the PDE value | pending ksweep |
| 15 | report/poster | 81 s (ε=0.1) vs 78 s (ε=0.005) → write ≈80 s | done |
| 16 | report Table 1 | "best 0.0701" may be beaten by 30 pts/λ | pending (C) |
| 17 | poster | 81 s vs 345 s uses grid 20 pts/λ vs Hammersley 10 pts/λ → add a caveat | done (parenthetical) |
| 18 | poster badge | "40/40" is 20 settings × 2 seeds → say so | done (20×2) |
| 19 | report 10.1 | "35% spurious" was one checkpoint → use the 3-seed range | pending (E) |
| 20 | report/poster | ablation single seed → now 3 seeds | done |
| 21 | report Limitations | FBPINN n=8 remains single seed (only n=4 gets seeds) | pending (D) |

---

## 6. Cluster workflow

Upload (only this path; never touch other users' folders):

```powershell
cd D:\ME2603FinalProject\me2605-helmholtz-training
scp -r -P 22 ".\SLAI_260010268" s260010268@10.1.30.10:/mnt/model/NN_Training/260010268/
```

Submit on the SLAI website:

- Job name `SLAI_260010268-<tag>`, **1 card (2 dies)**.
- Startup: `cd /mnt/model/NN_Training/260010268/SLAI_260010268 && sed -i 's/\r$//' <script>.sh && bash <script>.sh`

**Environment**: `SLAI_260010268/env.sh` resolves the interpreter per node (one node,
10.1.30.16, cannot import torch from the 3.9 user-site). Every batch script starts with
`source ./env.sh || exit 1` and uses `"$PY"`. If a node still lacks torch, env.sh
prints the candidates and exits immediately.

All scripts are resume-safe: a step whose `runs/<name>/metrics.json` exists is skipped,
so a truncated job is restarted by resubmitting the same command.

---

## 7. Poster pipeline (HTML, outside the repo)

**The example file `D:\ME2603FinalProject\AI4CAE-Poster-A0.source.html` must never be
uploaded anywhere, including GitHub.** The working copy lives outside the repo:

```
D:\ME2603FinalProject\poster_html\
  _template.html     copy of the example (LOCAL ONLY, never commit)
  build_poster.py    extracts the example's CSS, writes poster.html with our content
  figs_poster.py     generates figs/{escape,recipe,mu,ablation,init}.png
  render.js          CDP renderer (paper 900×1200 mm)
  poster.html        generated
  poster_cdp.pdf     generated (1 page, 900×1200 mm)
```

Render (headless Edge):

1. Start Edge: `msedge.exe --headless --disable-gpu --remote-debugging-port=9334
   --user-data-dir=...\_edge_profileN file:///.../poster.html`
   (use old `--headless`; `--headless=new` once returned "Printing is not available".
   Port 9222 belongs to the user's normal Edge — do not use it.)
2. `POSTER_URL=file:///.../poster.html CDP_PORT=9334 node render.js poster_cdp.pdf`
3. `pdfinfo` should say 1 page, 2551.92 × 3402 pts.
4. Copy to `D:\ME2603FinalProject\ME2605_poster_helmholtz.pdf`.
5. Kill only the headless Edge with `--user-data-dir=*_edge_profileN*`.

The HTML poster is **not** in the repo; the user has not decided whether to add the
derived PDF. The old PPTX poster (`poster/`) is still in the repo and is superseded.

---

## 8. Report build

```
cd report && pdflatex report.tex && pdflatex report.tex
```

Figures: `report/figs/*.pdf` generated by `make_figs.py`, `fig_grid.py`, `fig_escape.py`,
`fig_mu.py`, `fig_ablation.py` from `../remote_runs` and the job logs. The report is
17 pages, 8 figures, 12 tables.

---

## 9. File map

- Local repo: `D:\ME2603FinalProject\me2605-helmholtz-training`
- Remote: `/mnt/model/NN_Training/260010268/SLAI_260010268`
- Results log: `SLAI_260010268/RESULTS.md` (every result, incl. retractions)
- Code: `train.py`, `fbpinn.py`, `ngd_finetune.py`, `mode_stats.py`, `verify_n4.py`
- Scripts: `env.sh`, `run_k_sweep.sh`, `run_extra.sh`, `run_all.sh`, `run_precond.sh`,
  `run_ablation.sh`, `run_eps*.sh`, `run_sweep_grid.sh`, `run_fbpinn.sh`, `run_long.sh`
- Report: `report/report.tex`, `report/report.pdf`
- Poster: `D:\ME2603FinalProject\poster_html\` (pipeline), deliverable at
  `D:\ME2603FinalProject\ME2605_poster_helmholtz.pdf`
- Job logs: `D:\ME2603FinalProject\receipt-from-trainning-pool\*.txt`
- Old proposal PDF: `D:\ME2603FinalProject\ME2605_proposal_helmholtz.pdf`

---

## 10. Lessons / rules

- Check the official sampler: DeepXDE uses **Hammersley**.
- Never claim a speed-up across hardware or sampling schemes without saying so.
- Keep grid/random runs labelled as ablations.
- Never upload the example poster HTML; never commit `poster_html/`.
- Every `.sh` must be LF; check before upload.
- The cluster nodes differ: always go through `env.sh`.
- Resume-safe scripts: resubmit rather than rewrite after a cut.
