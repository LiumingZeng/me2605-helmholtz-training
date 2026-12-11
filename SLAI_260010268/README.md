# SLAI_260010268 job package

This folder is uploaded to the SLAI shared filesystem and run through the job
submission page. Everything is written under
`/mnt/model/NN_Training/260010268/` only.

## 1. Upload

From the local repo directory (`D:\ME2603FinalProject\me2605-helmholtz-training`):

```powershell
scp -r -P 22 ".\SLAI_260010268" s260010268@10.1.30.10:/mnt/model/NN_Training/260010268/
```

This creates `/mnt/model/NN_Training/260010268/SLAI_260010268`. Do not upload to any
other path.

## 2. Check the debug-pool environment

```bash
ssh SLAI_260010268
source ~/anaconda3/etc/profile.d/conda.sh
conda activate myenv
cd /mnt/model/NN_Training/260010268/SLAI_260010268
python check_env.py
```

Paste the JSON output so we can confirm `torch` / `torch_npu`, the visible
devices, and the conda environment.

## 3. Submit a training job (website form)

Use the **New training job** dialog:

- **Job name:** `SLAI_260010268-n2-sin`
- **Physical cards:** `1 cards (2 die)`
- **Startup command:**

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate myenv
cd /mnt/model/NN_Training/260010268/SLAI_260010268
python train.py --n 2 --activation sin --steps 5000 --seed 0
```

Submit the job, open its log, and copy:

- the `[env]` JSON block,
- the per-100-step `step ... loss ... relL2 ...` lines,
- the final `[result]` JSON.

## 4. Outputs

`train.py` writes under `SLAI_260010268/runs/<name>/`:

```
metrics.json    final error, time-to-1e-2/1e-3, environment
history.csv     step, loss, rel_l2, time_s
```

The path is on the shared filesystem, so the results are visible after the job.

## 5. Notes

- `train.py` auto-detects Ascend NPU (`torch_npu`), CUDA, or CPU. The scheduler
  sets the visible devices; do not hardcode `npu:0` or `cuda:0`.
- `check_env.py` is read-only and safe to run in the debug pool.
- If `myenv` does not exist, activate the environment that the SLAI image
  provides and tell me its name; I will adjust the startup command.
- Keep all writes under `/mnt/model/NN_Training/260010268/`; do not touch other
  users' folders.
