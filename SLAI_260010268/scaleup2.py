#!/usr/bin/env python
"""Scale-up follow-up (phase C) on the 4-card worker pool.

Probes opened by the first scale-up batch:
  - 3D n=4 recipe: first-layer scale 40 / 80, and smaller smoothing eps=0.002
    (scale 20 eps 0.005 gave 0.297 +/- 0.018)
  - 3D n=2: 15,000 steps baseline and recipe (5,000 steps gave 0.314 / 0.156)
  - n=16 on a 40 pts/lambda grid (640^2 = 409,600 points), 3 seeds
  - n=32 recipe: smoothing eps 0.002 / 0.001 at scale 160 (eps 0.005 gave 0.224)
"""

from __future__ import annotations

from scaleup import summarize, run_tasks, t2d, t3d, visible_slots


def tasks():
    out = []
    for s in (40, 80):
        out.append(t3d(f"su3d_n4_recipe_ppw20_s{s}_seed0", 4, s, 20))
    out.append(t3d("su3d_n4_recipe_ppw20_s20_eps0002_seed0", 4, 20, 20, eps=0.002))
    out.append(t3d("su3d_n2_base_ppw10_15k_seed0", 2, 1.0, 10,
                   precond=False, steps=15000))
    out.append(t3d("su3d_n2_recipe_ppw20_s10_15k_seed0", 2, 10, 20,
                   steps=15000))
    for seed in (0, 1, 2):
        out.append(t2d(f"su_n16_ppw40_eps0005_seed{seed}", 16, 160, 40,
                       seed=seed, eval_every=1000))
    out.append(t2d("su_n32_s160_eps0p002_seed0", 32, 160, 20, eps=0.002,
                   eval_every=1000))
    out.append(t2d("su_n32_s160_eps0p001_seed0", 32, 160, 20, eps=0.001,
                   eval_every=1000))
    return out


if __name__ == "__main__":
    slots = visible_slots()
    print("[env] slots:", slots, flush=True)
    run_tasks(tasks(), slots)
    summarize()
