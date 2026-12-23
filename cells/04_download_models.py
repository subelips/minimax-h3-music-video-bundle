# Step 4 - Load models from mounted Kaggle Dataset (instant symlink) or fall back to Hugging Face download.
# Every file is checked by size and SHA256. If it stops, run it again: it resumes.
import hashlib, os
os.environ["HF_HOME"] = str(WORK_ROOT / "hf_cache")
from huggingface_hub import hf_hub_download
STAGE = WORK_ROOT / "dl_stage"

DATASET_SLUG = "minimax-h3-models"
DATASET_CANDIDATES = [
    Path(f"/kaggle/input/{DATASET_SLUG}"),
    Path(f"/kaggle/input/datasets/dangminhphuc/{DATASET_SLUG}"),
]

def find_in_dataset(filename, expected_size):
    for root in DATASET_CANDIDATES:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists() and direct.stat().st_size == expected_size:
            return direct
        for hit in root.rglob(filename):
            if hit.is_file() and hit.stat().st_size == expected_size:
                return hit
    return None

def sha256_of(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

for repo, rev, rel, sub, size, digest in FILES:
    name = Path(rel).name
    target = COMFY_HOME / "models" / sub / name
    target.parent.mkdir(parents=True, exist_ok=True)

    # 1. Fast path: mount/symlink directly from attached Kaggle Dataset
    ds_file = find_in_dataset(name, size)
    if ds_file is not None:
        if target.is_symlink() or target.exists():
            if target.resolve() == ds_file.resolve():
                print(f"OK (dataset mounted) {name}")
                continue
            target.unlink()
        target.symlink_to(ds_file)
        print(f"OK (symlinked from dataset) {name} -> {ds_file}")
        continue

    # 2. Fallback path: download from Hugging Face & verify SHA256
    if not (target.exists() and target.stat().st_size == size):
        print(f"Downloading {name} ({size / GIB:.1f} GiB)")
        got = Path(hf_hub_download(repo_id=repo, filename=rel, revision=rev, local_dir=STAGE))
        shutil.move(str(got), str(target))
    if target.stat().st_size != size or sha256_of(target) != digest:
        target.unlink()
        raise RuntimeError(f"{name}: size or SHA256 mismatch, file deleted. Run this cell again.")
    print("OK (downloaded)", name)
shutil.rmtree(STAGE, ignore_errors=True)