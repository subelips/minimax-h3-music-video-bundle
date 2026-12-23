# Step 6 - Save your videos (stop Step 5 first)
VIDEOS_OUT = FINAL_DIR / "videos"
VIDEOS_OUT.mkdir(parents=True, exist_ok=True)
found = [p for p in GEN_DIR.rglob("*.mp4") if p.is_file()]
for f in found:
    shutil.copy2(f, VIDEOS_OUT / f.name)
print(f"OK {len(found)} video(s) copied to {VIDEOS_OUT}")
for f in sorted(VIDEOS_OUT.iterdir()):
    print(f"  {f.name}  {f.stat().st_size / 1024 ** 2:.1f} MiB")