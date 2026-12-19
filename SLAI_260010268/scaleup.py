#!/usr/bin/env python
"""Scale-up batch orchestrator (runs on the 4-card job via run_scaleup.sh).

Uses every visible device (ASCEND_RT_VISIBLE_DEVICES, one entry per die) as a
worker slot.  Each task is a separate subprocess with its own die, log and
output directory; a task whose metrics.json already exists is skipped, so the
whole batch is resume-safe.

Phases:
  A. fixed grid of scale-up runs:
       S1  frequency: recipe at n=16 and n=32 (20 pts/lambda), scale probes
       S2  grid:      n=4 and n=8 at 40 and 80 pts/lambda, 3 seeds; grid controls
       S3  3D:        n=2 / n=4 baseline and recipe on [0,1]^3 (train3d.py)
       S4  network:   width 256 depth 4 (n=4, n=8, 3 seeds), width 512 depth 3
  B. adaptive: seeds 1-2 for the best first-layer scale of n=16 and n=32, and
     seeds 1-2 for the 3D recipe (or a scale-40 probe if scale 20 fails);
     finally one optional n=64 probe (1.6M collocation points).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs" / "scaleup"
LOGS.mkdir(parents=True, exist_ok=True)


def t2d(name, n, scale, ppw, eps=0.005, seed=0, steps=5000, eval_every=500,
        precond=True, width=150, depth=3, sampling="grid", test_ppw=None):
    cmd = [sys.executable, "-u", "train.py",
           "--n", str(n), "--activation", "sin",
           "--width", str(width), "--depth", str(depth),
           "--steps", str(steps), "--seed", str(seed),
           "--sampling", sampling,
           "--train-per-wavelength", str(ppw),
           "--eval-every", str(eval_every),
           "--out", f"runs/{name}"]
    if precond:
        cmd += ["--precondition", "--precond-eps", str(eps)]
    if scale != 1.0:
        cmd += ["--first-layer-scale", str(scale)]
    if test_ppw is not None:
        cmd += ["--test-per-wavelength", str(test_ppw)]
    pts = (ppw * n) ** 2
    est = max(60.0, 0.0022 * pts) * (width / 150.0) ** 2 * (depth / 3.0)
    return {"name": name, "cmd": cmd, "out": f"runs/{name}", "est": est}


def t3d(name, n, scale, ppw, eps=0.005, seed=0, steps=5000, eval_every=1000,
        precond=True, width=150, depth=3, test_ppw=20):
    cmd = [sys.executable, "-u", "train3d.py",
           "--n", str(n), "--activation", "sin",
           "--width", str(width), "--depth", str(depth),
           "--steps", str(steps), "--seed", str(seed),
           "--sampling", "grid",
           "--train-per-wavelength", str(ppw),
           "--test-per-wavelength", str(test_ppw),
           "--eval-every", str(eval_every),
           "--out", f"runs3d/{name}"]
    if precond:
        cmd += ["--precondition", "--precond-eps", str(eps)]
    if scale != 1.0:
        cmd += ["--first-layer-scale", str(scale)]
    pts = (ppw * n) ** 3
    est = max(60.0, 0.0022 * pts) * (width / 150.0) ** 2 * (depth / 3.0)
    return {"name": name, "cmd": cmd, "out": f"runs3d/{name}", "est": est}


# ---------------------------------------------------------------------------
# Task lists
# ---------------------------------------------------------------------------


def phase_a():
    tasks = []

    # S1: frequency scale-up, n=16 and n=32, 20 pts/lambda, scale probes
    for s in (40, 80, 160):
        tasks.append(t2d(f"su_n16_s{s}_ppw20_eps0005_seed0", 16, s, 20,
                         eval_every=1000))
    for s in (80, 160, 320):
        tasks.append(t2d(f"su_n32_s{s}_ppw20_eps0005_seed0", 32, s, 20,
                         eval_every=1000))

    # S2: grid scale-up at fixed n
    for ppw in (40, 80):
        for seed in (0, 1, 2):
            tasks.append(t2d(f"su_n4_ppw{ppw}_eps0005_seed{seed}", 4, 20, ppw,
                             seed=seed))
    for ppw in (40, 80):
        for seed in (0, 1, 2):
            tasks.append(t2d(f"su_n8_ppw{ppw}_eps0005_seed{seed}", 8, 40, ppw,
                             seed=seed))
    # controls: larger grid without preconditioner / scaled init
    tasks.append(t2d("su_n4_ppw40_base_seed0", 4, 1.0, 40, precond=False))
    tasks.append(t2d("su_n8_ppw40_base_seed0", 8, 1.0, 40, precond=False))

    # S3: 3D Helmholtz
    tasks.append(t3d("su3d_n2_base_ppw10_seed0", 2, 1.0, 10, precond=False))
    tasks.append(t3d("su3d_n2_recipe_ppw20_s10_seed0", 2, 10, 20))
    tasks.append(t3d("su3d_n4_base_ppw10_seed0", 4, 1.0, 10, precond=False))
    tasks.append(t3d("su3d_n4_recipe_ppw20_s20_seed0", 4, 20, 20))

    # S4: network scale-up (width/depth) with the recipe
    for seed in (0, 1, 2):
        tasks.append(t2d(f"su_n4_w256_d4_ppw20_seed{seed}", 4, 20, 20,
                         seed=seed, width=256, depth=4))
    for seed in (0, 1, 2):
        tasks.append(t2d(f"su_n8_w256_d4_ppw20_seed{seed}", 8, 40, 20,
                         seed=seed, width=256, depth=4))
    tasks.append(t2d("su_n4_w512_d3_ppw20_seed0", 4, 20, 20, width=512, depth=3))
    tasks.append(t2d("su_n8_w512_d3_ppw20_seed0", 8, 40, 20, width=512, depth=3))
    return tasks


def _metrics(out: str):
    p = HERE / out / "metrics.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def phase_b():
    tasks = []

    # seeds for the best first-layer scale at n=16 and n=32
    for n, scales in ((16, (40, 80, 160)), (32, (80, 160, 320))):
        best = None
        for s in scales:
            m = _metrics(f"runs/su_n{n}_s{s}_ppw20_eps0005_seed0")
            if m is not None:
                v = float(m["final_rel_l2"])
                if best is None or v < best[1]:
                    best = (s, v)
        if best is not None:
            s = best[0]
            print(f"[phase B] n={n}: best probe scale={s} final={best[1]:.3e}",
                  flush=True)
            for seed in (1, 2):
                tasks.append(t2d(f"su_n{n}_s{s}_ppw20_eps0005_seed{seed}", n, s,
                                 20, seed=seed, eval_every=1000))

    # 3D recipe seeds if it trained, else a scale-40 probe
    m = _metrics("runs3d/su3d_n4_recipe_ppw20_s20_seed0")
    if m is not None:
        v = float(m["final_rel_l2"])
        if v < 0.9:
            for seed in (1, 2):
                tasks.append(t3d(f"su3d_n4_recipe_ppw20_s20_seed{seed}", 4, 20,
                                 20, seed=seed))
        else:
            tasks.append(t3d("su3d_n4_recipe_ppw20_s40_seed0", 4, 40, 20))

    # optional last: n=64 probe (1280^2 = 1.64M points) only if everything else
    # in phase B is already done
    tasks.append(t2d("su_n64_s320_ppw20_eps0005_seed0", 64, 320, 20,
                     eval_every=1000, test_ppw=20))
    return tasks


# ---------------------------------------------------------------------------
# Worker pool
# ---------------------------------------------------------------------------


def visible_slots():
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if not vis:
        return ["0"]
    return [s.strip() for s in vis.split(",") if s.strip()]


def run_tasks(tasks, slots):
    q = queue.Queue()
    for t in sorted(tasks, key=lambda t: -t.get("est", 0.0)):
        q.put(t)
    lock = threading.Lock()
    total = len(tasks)

    def worker(slot):
        while True:
            try:
                t = q.get_nowait()
            except queue.Empty:
                return
            name = t["name"]
            if _metrics(t["out"]) is not None:
                with lock:
                    print(f"[skip] {name} (metrics.json exists)", flush=True)
                continue
            env = os.environ.copy()
            env["ASCEND_RT_VISIBLE_DEVICES"] = str(slot)
            logf = LOGS / f"{name}.log"
            t0 = time.time()
            with open(logf, "w", encoding="utf-8", errors="replace") as f:
                rc = subprocess.run(t["cmd"], cwd=str(HERE), env=env,
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            dt = time.time() - t0
            with lock:
                tag = "ok" if rc == 0 else f"FAIL rc={rc}"
                print(f"[{tag}] {name} slot={slot} {dt:.0f}s", flush=True)

    threads = [threading.Thread(target=worker, args=(s,), daemon=True)
               for s in slots]
    print(f"[pool] {total} tasks on {len(slots)} slots: {slots}", flush=True)
    for th in threads:
        th.start()
    for th in threads:
        th.join()


def summarize():
    rows = []
    for base in ("runs", "runs3d"):
        for m in sorted((HERE / base).glob("su*/metrics.json")):
            d = json.loads(m.read_text())
            rows.append((m.parent.name, d.get("n"), d.get("final_rel_l2"),
                         d.get("total_time_s")))
    print("\n=== SCALEUP SUMMARY ===")
    print(f"{'run':<42}{'n':>6}{'final relL2':>14}{'time(s)':>10}")
    for name, n, v, tt in rows:
        print(f"{name:<42}{n!s:>6}{v:>14.4e}{tt:>10.0f}")
    print(f"completed: {len(rows)} runs with metrics.json")


def main():
    slots = visible_slots()
    print("[env] slots:", slots, flush=True)
    a = phase_a()
    run_tasks(a, slots)
    b = phase_b()
    run_tasks(b, slots)
    summarize()


if __name__ == "__main__":
    main()
