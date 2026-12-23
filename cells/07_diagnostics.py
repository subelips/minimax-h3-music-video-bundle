# Step 7 - Diagnostics (stop Step 5 first). The password is never in this output.
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print(f"RAM in use: {psutil.virtual_memory().used / GIB:.1f} of {psutil.virtual_memory().total / GIB:.1f} GiB")
print(f"Disk free : {shutil.disk_usage(WORK_ROOT).free / GIB:.0f} GiB")
print(globals().get("TORCH_INFO", "Step 3 has not run in this session"))
if LOG_FILE.exists():
    keep = ("[TBA engine]", "[TheBuildAI]", "Error", "error", "Traceback", "out of memory", "Prompt executed")
    lines = [l for l in LOG_FILE.read_text(errors="replace").splitlines() if any(k in l for k in keep)]
    print("\n".join(lines[-60:]) or "(nothing notable in the log)")
    print("\n--- last 40 lines of the ComfyUI log ---")
    print("\n".join(LOG_FILE.read_text(errors="replace").splitlines()[-40:]))
else:
    print("No ComfyUI log yet (Step 5 has not run).")