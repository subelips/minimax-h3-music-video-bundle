# Step 2 - Environment check: GPUs, memory, disk
import shutil, subprocess, sys
from pathlib import Path
import psutil

ON_KAGGLE = Path("/kaggle").exists()
WORK_ROOT = Path("/kaggle/temp/ultra_fast_h3") if ON_KAGGLE else Path("./ultra_fast_h3").resolve()
COMFY_HOME = WORK_ROOT / "ComfyUI"
GEN_DIR, TMP_DIR = WORK_ROOT / "videos", WORK_ROOT / "tmp"
FINAL_DIR = Path("/kaggle/working") if ON_KAGGLE else WORK_ROOT / "dist"
LOG_FILE = WORK_ROOT / "comfyui.log"
for d in (WORK_ROOT, GEN_DIR, TMP_DIR, FINAL_DIR):
    d.mkdir(parents=True, exist_ok=True)
GIB = 1024 ** 3

gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                      capture_output=True, text=True).stdout.strip().splitlines()
for i, g in enumerate(gpus):
    print(f"GPU{i}: {g}")
if len(gpus) < 2 or not all("T4" in g for g in gpus):
    raise RuntimeError("This notebook needs Settings -> Accelerator -> GPU T4 x2")
print(f"RAM : {psutil.virtual_memory().total / GIB:.1f} GiB")
have = sum(f[4] for f in FILES if (COMFY_HOME / "models" / f[3] / Path(f[2]).name).exists())
need = (sum(f[4] for f in FILES) - have) / GIB + 6 + 0.6   # + the vocal splitter / transcript models
free = shutil.disk_usage(WORK_ROOT).free / GIB
print(f"Disk: {free:.0f} GiB free, about {need:.0f} GiB needed")
if free < need:
    raise RuntimeError("Not enough disk space. Start a new session.")
FFMPEG = shutil.which("ffmpeg")
if not FFMPEG:
    raise RuntimeError("ffmpeg is missing")
print("OK")