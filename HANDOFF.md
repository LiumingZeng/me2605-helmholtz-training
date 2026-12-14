# ME2605 Helmholtz Project — Handoff / Status

**Last updated:** 2026-12-14 (late)  
**If you are Claude resuming after a context compaction: read this file first, then
`SLAI_260010268/RESULTS.md`.** The status below is the source of truth; do not re-derive
the baseline or reuse numbers from the chat.

---

## 0. Where we are, in one paragraph

The project is finished except for the last two experiment batches, which were
submitted and are running/awaiting a log. The **report is written and compiled**
(`report/report.pdf`, 17 pages), the **poster is built** from an HTML template
(`D:\ME2603FinalProject\ME2605_poster_helmholtz.pdf`, 900×1200 mm), and the repo is
pushed (`github.com/LiumingZeng/me2605-helmholtz-training`). What remains:
(1) paste in the ksweep + extra results, (2) update the affected numbers/claims in
report + poster, (3) re-render the poster, (4) commit.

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
| 8 | 50,000 | never | 1.000 |

n=4 at 50k, and n = 2, 2.5, 3, 3.5, 4, 5, 6 at 50k are being measured in **ksweep**.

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

Ablation (ε=0.1, 20 pts/λ, 5,000 steps): preconditioner only **1.000**, scale only
**0.620**, both **0.087** (3 seeds: 0.0803/0.0888/0.0923). Seeds 1–2 for the
single-ingredient arms are in the running **extra** batch.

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

## 4. What is running / what to do when the log arrives

Job `SLAI_260010268-sweep-extra` runs, in order:

1. `run_k_sweep.sh` — n = 2, 2.5, 3, 3.5, 4 at **50,000 steps** (n=8 already exists).
   Prints a table of "step where loss first < 1".
2. `run_extra.sh` — (A) ablation seeds 1–2 for base/scale/prec, (B) n=5, n=6 at 50k,
   (C) n=4 at 30 pts/λ with ε=0.005, (D) FBPINN n=4 S=2 seeds 1–2, (E) Fourier-mode
   statistics on the three recipe checkpoints.

When the log arrives:

1. Read the two summary tables at the end of the log.
2. **Report** updates:
   - Section 5.1 + Table 5: replace the escape times with the measured ksweep values
     for all n; state the fitted growth (do not assume 10×).
   - Section 8.1: "escapes at step 12,000" → keep, add 50k final for n=4.
   - Section 10: 30 pts/λ result if it beats 0.0701; ablation table + seeds.
   - Abstract/conclusion: the escape-time sentence.
3. **Poster** updates:
   - `poster_html/figs_poster.py`: escape figure → all curves at 50k, consistent axis;
     re-run it.
   - `poster_html/build_poster.py`: the scaling bullet, the ablation bar (0.087 vs
     0.080 note), "20 settings × 2 seeds", "≈80 s", wall-clock caveat, mode-stat
     range (e.g. "35–45% over 3 seeds" if that is what comes back).
   - Re-render (section 7), copy to `D:\ME2603FinalProject\ME2605_poster_helmholtz.pdf`.
4. Commit report + poster PDF/PPTX; push. `SLAI_260010268/RESULTS.md` gets a new entry.

---

## 5. Known audit items (apply with the new numbers)

| # | where | issue |
|---|---|---|
| 13 | report 3.3 | "official code reaches 1.15e-3" lacks the local-GPU qualifier |
| 14 | poster | "≈1.2k at n=2" is a supervised-fit proxy → replace with the PDE value |
| 15 | report/poster | 81 s (ε=0.1) vs 78 s (ε=0.005) → write ≈80 s |
| 16 | report Table 1 | "best 0.0701" may be beaten by 30 pts/λ |
| 17 | poster | 81 s vs 345 s uses grid 20 pts/λ vs Hammersley 10 pts/λ → add a caveat |
| 18 | poster badge | "40/40" is 20 settings × 2 seeds → say so |
| 19 | report 10.1 | "35% spurious" was one checkpoint → use the 3-seed range |
| 20 | report/poster | ablation single seed → now 3 seeds |
| 21 | report Limitations | FBPINN n=8 remains single seed (only n=4 gets seeds) |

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
