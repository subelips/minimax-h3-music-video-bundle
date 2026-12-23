# Step 4 - Download the models (about 42 GB) and check every file with SHA256. If it stops, run it again: it resumes.
import hashlib, os
os.environ["HF_HOME"] = str(WORK_ROOT / "hf_cache")
from huggingface_hub import hf_hub_download
STAGE = WORK_ROOT / "dl_stage"

def sha256_of(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

for repo, rev, rel, sub, size, digest in FILES:
    target = COMFY_HOME / "models" / sub / Path(rel).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not (target.exists() and target.stat().st_size == size):
        print(f"Downloading {target.name} ({size / GIB:.1f} GiB)")
        got = Path(hf_hub_download(repo_id=repo, filename=rel, revision=rev, local_dir=STAGE))
        shutil.move(str(got), str(target))
    if target.stat().st_size != size or sha256_of(target) != digest:
        target.unlink()
        raise RuntimeError(f"{target.name}: size or SHA256 mismatch, file deleted. Run this cell again.")
    print("OK", target.name)
shutil.rmtree(STAGE, ignore_errors=True)