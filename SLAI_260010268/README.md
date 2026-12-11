# SLAI_260010268 job package

This folder is uploaded to the SLAI shared filesystem and run through the job
submission page. Everything is written under
`/mnt/model/NN_Training/260010268/` only.

The training nodes use **system Python 3.9.9 + torch 2.8.0+cpu** (no conda).
`torch_npu==2.8.0` is installed once from the bundled aarch64 wheel.

## 1. Upload

From the local repo directory (`D:\ME2603FinalProject\me2605-helmholtz-training`):

```powershell
scp -r -P 22 ".\SLAI_260010268" s260010268@10.1.30.10:/mnt/model/NN_Training/260010268/
```

This creates `/mnt/model/NN_Training/260010268/SLAI_260010268` (including
`wheels/torch_npu-2.8.0-cp39-cp39-manylinux_2_28_aarch64.whl`). Do not upload
to any other path.

## 2. Check the debug-pool environment

```bash
ssh SLAI_260010268
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268
python check_env.py
```

Paste the JSON output so we can confirm the visible devices and the CANN
installation. `check_env.py` disables torch's backend auto-load, so it can
report the system `torch` even if the debug pool's `torch_npu` is broken.

## 3. Install torch_npu (one setup job)

Use the **New training job** dialog:

- **Job name:** `SLAI_260010268-setup-torchnpu`
- **Physical cards:** `1 cards (2 die)`
- **Startup command:**

```bash
cd /mnt/model/NN_Training/260010268/SLAI_260010268
bash setup_torch_npu.sh
```

The script prints the CANN paths, installs the bundled cp39/aarch64
`torch_npu 2.8.0` wheel plus `importlib_metadata`/`zipp` with `pip install
--user`, and verifies `torch.npu.is_available()` / `torch.npu.device_count()`.
Paste the log.

## 4. Submit a training job (website form)

Use the **New training job** dialog:

- **Job name:** `SLAI_260010268-n2-sin`
- **Physical cards:** `1 cards (2 die)`
- **Startup command:**

```bash
cd /mnt/model/NN_Training/260010268/SLAI_260010268
bash run_train.sh --n 2 --activation sin --steps 5000 --seed 0
```

`run_train.sh` sources `/usr/local/Ascend/ascend-toolkit/set_env.sh` before
launching `train.py`.

Submit the job, open its log, and copy:

- the `[env]` JSON block,
- the per-100-step `step ... loss ... relL2 ...` lines,
- the final `[result]` JSON.

## 4b. Comparison and scale-up jobs

After the setup job succeeds, two batch scripts are available:

- `run_sweep.sh`: n=2/4, tanh/sin, 5000 steps, one job (~4 minutes).
  - Job name suggestion: `SLAI_260010268-sweep-n2n4`
  - Startup: `bash run_sweep.sh`
- `run_scaleup.sh`: n=8, width 256, depth 4, 10000 steps, tanh/sin.
  - Job name suggestion: `SLAI_260010268-scaleup-n8`
  - Startup: `bash run_scaleup.sh`

## 5. Outputs

`train.py` writes under `SLAI_260010268/runs/<name>/`:

```
metrics.json    final error, time-to-1e-2/1e-3, environment
history.csv     step, loss, rel_l2, time_s
```

The path is on the shared filesystem, so the results are visible after the job.

## 6. Notes

- `run_train.sh` sources `/usr/local/Ascend/ascend-toolkit/set_env.sh`, which
  adds the CANN runtime (including `libhccl.so`) to `LD_LIBRARY_PATH`.
- `train.py` sets `TORCH_DEVICE_BACKEND_AUTOLOAD=0` before importing torch, then
  imports `torch_npu` explicitly. This avoids a broken system auto-load and
  still uses the user-installed NPU backend.
- `train.py` auto-detects Ascend NPU (`torch_npu`), CUDA, or CPU. The scheduler
  sets `ASCEND_RT_VISIBLE_DEVICES`; do not hardcode `npu:0` across jobs.
- If `pip install --user` is blocked by an externally managed environment,
  create a venv under `/mnt/model/NN_Training/260010268/venv` with
  `--system-site-packages`, install the wheel there, and source it in the
  startup command.
- Keep all writes under `/mnt/model/NN_Training/260010268/`; do not touch other
  users' folders.
