# Step 5 - Start Ultra Fast H3 Music Video Studio and open a public Pinggy tunnel (no session authentication)
# While this cell runs, the studio is open. Stop it with the square button to shut everything down.
# Order: ComfyUI starts (private, 127.0.0.1) -> the studio page starts directly without login -> the public link opens.
# ComfyUI itself is never exposed directly.
import asyncio
import asyncio.runners
import hashlib
import json
import os
import random
import re
import secrets
import signal
import threading
import time
import urllib.request
import uuid

import requests

try:
    import nest_asyncio
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nest_asyncio"], check=True)
    import nest_asyncio
nest_asyncio.apply()
_true_run, _patched_run = asyncio.runners.run, asyncio.run      # keep asyncio.run working with nest_asyncio
def _compat_run(main, *, debug=False, **kwargs):
    if threading.current_thread() is not threading.main_thread():
        return _true_run(main, debug=debug, **kwargs)
    return _patched_run(main, debug=debug)
asyncio.run = _compat_run

import gradio as gr
import gradio.route_utils as _gr_route_utils

async def _upload_is_tracked(self, upload_id):   # no asyncio.Event: nothing can bind to another loop
    while upload_id not in self._statuses:
        await asyncio.sleep(0.05)
    return True

_gr_route_utils.FileUploadProgress.is_tracked = _upload_is_tracked
from IPython.display import HTML, clear_output, display
from PIL import Image, ImageOps

BASE_URL, UI_URL = f"http://127.0.0.1:{PORT}", f"http://127.0.0.1:{UI_PORT}"
INPUT_DIR = COMFY_HOME / "input"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
# Session authentication disabled: direct tunnel access without login.

try:
    gr.close_all()                               # this cell was re-run: close the old page
except Exception:
    pass
for old in ("server.pid", "tunnel.pid"):         # ...and stop the old processes
    pf = WORK_ROOT / old
    if pf.exists():
        try:
            os.kill(int(pf.read_text()), signal.SIGTERM)
            time.sleep(3)
        except Exception:
            pass
        pf.unlink(missing_ok=True)

def log_tail(n=60):
    try:
        return "\n".join(LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except Exception:
        return "(no log)"

# ---------------------------------------------------------------- ComfyUI (private)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TBA_H3_FP16="1",
           HF_HOME=str(WORK_ROOT / "hf_cache"))
args = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT), "--preview-method", "none",
        "--disable-api-nodes", "--disable-auto-launch", "--use-ck-attention",
        "--disable-comfy-compiler",   # its allocation recorder cost ~15 s per step after the engine blocks
        "--output-directory", str(GEN_DIR), "--temp-directory", str(TMP_DIR)]
log_fp = open(LOG_FILE, "w", encoding="utf-8")
SERVER = subprocess.Popen(args, cwd=COMFY_HOME, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
(WORK_ROOT / "server.pid").write_text(str(SERVER.pid))
TUNNEL = None

def stop_all():
    for proc in (TUNNEL, SERVER):
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()

t0 = time.time()
while True:
    if SERVER.poll() is not None:
        raise RuntimeError("ComfyUI exited right after starting:\n" + log_tail(100))
    try:
        if requests.get(BASE_URL + "/system_stats", timeout=10).status_code == 200:
            break
    except Exception:
        pass
    if time.time() - t0 > 600:
        stop_all()
        raise RuntimeError("ComfyUI was not ready after 10 minutes:\n" + log_tail(100))
    time.sleep(2)
print(f"ComfyUI is ready ({time.time() - t0:.0f} s)")

OBJECT_INFO = requests.get(BASE_URL + "/object_info", timeout=180).json()
NEEDED = ["UNETLoader", "CLIPLoader", "VAELoader", "LoadImage", "Load LakonLab Adapter", "MiniMaxH3SigmaShift",
          "MiniMaxH3ImageToVideo", "TBA H3 Engine", "pi-Flow Scheduler", "BasicGuider", "KSamplerSelect", "RandomNoise",
          "SamplerCustomAdvanced", "DWD Decode", "VAEDecodeAudio", "TBA Audio Guard", "CreateVideo", "TBA Fast Save Video",
          "LoadAudio", "MiniMaxH3AddGuide", "TBA Story Writer"]
missing = [n for n in NEEDED if n not in OBJECT_INFO]
if missing:
    stop_all()
    raise RuntimeError("ComfyUI does not know these nodes: " + ", ".join(missing) + "\nEnd of the log:\n" + log_tail(80))
STEPS_READY = [s for s in (2, 4) if (COMFY_HOME / "models" / "loras" / ADAPTERS[s]).exists()]
if 2 not in STEPS_READY:
    stop_all()
    raise RuntimeError("The 2-step pi-H3 adapter is missing. Run Step 4 again.")
print("OK nodes found | steps ready:", STEPS_READY)

# ---------------------------------------------------------------- the generation graph
def fill_defaults(graph):
    """Adds required inputs this notebook does not set, with the node's own default."""
    def fill(node, specs, prefix=""):
        for name, spec in specs.items():
            key = prefix + name
            kind, meta = spec[0], (spec[1] if len(spec) > 1 else {})
            options = meta.get("options") or []
            if key not in node["inputs"]:
                if "default" in meta:
                    node["inputs"][key] = meta["default"]
                elif isinstance(kind, list) and kind:
                    node["inputs"][key] = kind[0]
                elif options:
                    node["inputs"][key] = options[0].get("key") if isinstance(options[0], dict) else options[0]
                else:
                    raise RuntimeError(f"{node['class_type']}: required input '{key}' has no default")
            for option in options:          # dynamic combos (SaveVideo.format) carry inputs of their own
                if isinstance(option, dict) and option.get("key") == node["inputs"][key]:
                    fill(node, option.get("inputs", {}).get("required", {}), key + ".")
    for node in graph.values():
        fill(node, OBJECT_INFO[node["class_type"]]["input"].get("required", {}))
    return graph

def build_graph(prompt, width, height, frames, steps, seed, first=None, last=None, attention="int8",
                prefix="ultra_fast_h3/video", audio=None):
    """The pi-H3 authors' DWD workflow (2 or 4 steps), with the TheBuildAI two-GPU engine after the model patches."""
    cond = {"clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt, "width": int(width), "height": int(height),
            "length": int(frames)}
    g = {
        "unet": ("UNETLoader", {"unet_name": DIT, "weight_dtype": "default"}),
        "clip": ("CLIPLoader", {"clip_name": TEXT_ENCODER, "type": "minimax"}),
        "vae": ("VAELoader", {"vae_name": VIDEO_VAE}),
        "avae": ("VAELoader", {"vae_name": AUDIO_VAE}),
        "adapter": ("Load LakonLab Adapter", {"model": ["unet", 0], "adapter_name": ADAPTERS[steps], "adapter_strength": 1.0}),
        "shift": ("MiniMaxH3SigmaShift", {"model": ["adapter", 0], "shift_video": 12.0, "shift_audio": 3.0}),
        "engine": ("TBA H3 Engine", {"model": ["shift", 0], "unet_name": DIT, "fp16_guard": True,
                                     "gpu0_heads": GPU0_HEADS, "gpu0_ffn": GPU0_FFN, "attention": attention}),
    }
    if first:
        g["first"] = ("LoadImage", {"image": first})
        cond["first_frame"] = ["first", 0]
    if last:
        g["last"] = ("LoadImage", {"image": last})
        cond["last_frame"] = ["last", 0]
    g.update({
        "cond": ("MiniMaxH3ImageToVideo", cond),
        "sigmas": ("pi-Flow Scheduler", {"model": ["engine", 0], "steps": int(steps), "min_raw_t": 0.0,
                                         "max_raw_t": MAX_RAW_T[steps], "final_step_size_scale": FINAL_STEP_SIZE_SCALE}),
        "guider": ("BasicGuider", {"model": ["engine", 0], "conditioning": ["cond", 0]}),
        "sampler": ("KSamplerSelect", {"sampler_name": "euler"}),
        "noise": ("RandomNoise", {"noise_seed": int(seed)}),
        "sample": ("SamplerCustomAdvanced", {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                                             "sigmas": ["sigmas", 0], "latent_image": ["cond", 1]}),
        "frames": ("DWD Decode", {"samples": ["sample", 0]}),
        "audio": ("VAEDecodeAudio", {"samples": ["sample", 0], "vae": ["avae", 0]}),
        "aguard": ("TBA Audio Guard", {"audio": ["audio", 0]}),
        "video": ("CreateVideo", {"images": ["frames", 0], "audio": ["aguard", 0], "fps": 24.0}),
        "save": ("TBA Fast Save Video", {"video": ["video", 0], "filename_prefix": prefix, "preset": "veryfast"}),
    })
    if audio:   # lip sync: the voice is anchored on the soundtrack from frame 0 (ComfyUI's MiniMaxH3AddGuide)
        g["guide_audio"] = ("LoadAudio", {"audio": audio})
        g["guide"] = ("MiniMaxH3AddGuide", {"positive": ["cond", 0], "latent": ["cond", 1], "audio_vae": ["avae", 0],
                                             "audio": ["guide_audio", 0], "frame_idx": 0})
        g["guider"] = ("BasicGuider", {"model": ["engine", 0], "conditioning": ["guide", 0]})
    return fill_defaults({k: {"class_type": c, "inputs": dict(i)} for k, (c, i) in g.items()})

# ---------------------------------------------------------------- choices, time estimate, the shot list (shared)
# ---------------------------------------------------------------- choices, time estimate, the shot list
import math
import wave

import numpy as np

RESOLUTIONS = {
    "480p · fastest": {"16:9": (864, 480), "9:16": (480, 864), "1:1": (640, 640)},
    "720p · sharper, shorter parts": {"16:9": (1280, 704), "9:16": (704, 1280), "1:1": (960, 960)},
}
ASPECTS = ["9:16", "16:9", "1:1"]
STEP_CHOICES = {"⚡ 2 steps (fastest)": 2, "💎 4 steps (more detail)": 4}
STEP_CHOICES = {k: v for k, v in STEP_CHOICES.items() if v in STEPS_READY}
ATTENTION_CHOICES = {"⚡ Fast (INT8)": "int8", "🎯 Exact (FP16, slower)": "exact"}
FRAME_GRID = [n for n in range(124, 363) if n % 17 == 5]   # H3's lengths (17k + 5 frames), trained range ~124-362

def audio_rows(frames):
    """The anchored voice: 2 rows per audio latent frame, 40 latent frames per second."""
    return 2 * round(frames / 24 * 40)

def tokens_for(width, height, frames, keyframes=0, voice=False):
    """Rows the model sees: video, audio, text, one latent frame per keyframe, and the anchored voice."""
    grid = (width // 32) * (height // 32)
    return grid * frames / 4 + 22 * frames + 300 + grid * keyframes + (audio_rows(frames) if voice else 0)

def estimate_seconds(width, height, frames, steps, keyframes=0, voice=False):
    """The video notebook's measurement on Kaggle T4 x2 (480p: 5.2 s -> 22 s per step, 14.4 s -> 82 s), applied to the
    rows of a lip sync part."""
    k = tokens_for(width, height, frames, keyframes, voice) / 1000
    per_step = 1.13 * k + 0.0187 * k * k
    return steps * per_step + 0.12 * frames * (width * height) / (864 * 480) + 15

def fmt_secs(s):
    s = int(round(s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"

def fitting_lengths(width, height):
    fits = [n for n in FRAME_GRID if tokens_for(width, height, n, 1, True) <= LIPSYNC_TOKEN_LIMIT]
    if not fits:
        raise ValueError(f"{width}×{height} does not fit in the T4s' memory for lip sync: pick 480p.")
    return fits

# A shot is one H3 video: n frames starting at global frame g (24 fps). It starts from a photo (first = photo index)
# or from the last frame of the shot before (first = "chain"; that repeated frame is dropped: drop = 1). Frames
# [g + drop, end) of the timeline are kept. The voice of [g, end) is anchored, padded with silence to n frames.

def segment_shots(a, b, fits, first, tag=0):
    """Frames [a, b) as one shot, or as a chain of equal shots when they do not fit in one."""
    length = b - a
    if length <= fits[-1]:
        return [dict(g=a, n=next(n for n in fits if n >= length), drop=0, end=b, first=first, tag=tag)]
    parts = 1
    while parts * fits[-1] - (parts - 1) < length:
        parts += 1
    n = next(n for n in fits if parts * n - (parts - 1) >= length)      # equal shots, as short as possible
    return [dict(g=a + k * (n - 1), n=n, drop=1 if k else 0, end=min(a + k * (n - 1) + n, b),
                 first=first if k == 0 else "chain", tag=tag) for k in range(parts)]

def snap_to_pause(frame, words, lo, hi, reach=3.0):
    """The middle of a pause between two words near `frame` (within `reach` seconds, inside [lo, hi]). Longer pauses
    win (the end of a sentence beats a breath inside one); among similar pauses, the nearer one."""
    best, score = frame, None
    for (_, e0, _), (s1, _, _) in zip(words, words[1:]):
        mid = round((e0 + s1) / 2 * 24)
        if lo <= mid <= hi and abs(mid - frame) <= reach * 24:
            s = (s1 - e0) - 0.04 * abs(mid - frame) / 24
            if score is None or s > score:
                best, score = mid, s
    return best

def plan_time(shots, width, height, steps):
    return sum(estimate_seconds(width, height, s["n"], steps, 1, True) for s in shots)

# ---------------------------------------------------------------- audio
STATE = {"ready": False}          # True after the first finished video (the engine weights are prepared)

def wav_seconds(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())

AUDIO_CACHE = {}

def prepare_audio(path, mono16k=False):
    """Any audio or video file -> 48 kHz stereo WAV (at most LIPSYNC_MAX_SECONDS) and its length in seconds.
    mono16k: a 16 kHz mono copy for analysis."""
    key = (str(path), os.path.getmtime(path), mono16k)
    if key not in AUDIO_CACHE:
        out = TMP_DIR / f"voice_{uuid.uuid4().hex[:8]}.wav"
        fmt = ["-ac", "1", "-ar", "16000"] if mono16k else ["-ac", "2", "-ar", "48000"]
        ffmpeg(["-i", path, "-vn", *fmt, "-c:a", "pcm_s16le", "-t", LIPSYNC_MAX_SECONDS, out])
        AUDIO_CACHE[key] = (str(out), wav_seconds(out))
    return AUDIO_CACHE[key]

def read_mono(path):
    with wave.open(str(path), "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return data, w.getframerate()

# ---------------------------------------------------------------- estimates shown on the page
def _notes(attention_label):
    notes = []
    if ATTENTION_CHOICES[attention_label] == "exact":
        notes.append("exact attention is slower (not measured yet)")
    if not STATE["ready"]:
        notes.append("the engine is not prepared yet: about +2 min the first time")
    return "" if not notes else " · " + " · ".join(notes)

def _cut_note(seconds):
    return " (cut to the first %d s)" % LIPSYNC_MAX_SECONDS if seconds >= LIPSYNC_MAX_SECONDS - 0.05 else ""

# ---------------------------------------------------------------- prompts
def build_prompt(scene, sound="", music=""):
    return (f"integrated_multimodal_description: [Shot 1] {scene.strip()}\n\n"
            f"overall_soundscape: {(sound or '').strip() or 'N/A'}\n\n"
            f"non_diegetic_music: {(music or '').strip() or 'N/A'}")

GENERIC_SOUND = "Natural, clearly audible sound that matches what is happening in the scene."

def is_formatted(text):
    return "overall_soundscape" in text or "integrated_multimodal_description" in text

def normalize_prompt(text, sound=""):
    """H3 makes its sound from the soundscape section and the spoken <d>...</d> lines. Plain text has no soundscape,
    which can give a silent video, so plain text is put into the sections with a sound line. Returns (prompt, note)."""
    if is_formatted(text):
        return text, ""
    if (sound or "").strip():
        return build_prompt(text, sound), ""
    return (build_prompt(text, GENERIC_SOUND),
            "\nℹ️ Plain text: it was put into H3's sections with a generic sound line. For better sound, add an "
            "overall_soundscape: section (see the examples).")

EXAMPLES = [
    build_prompt("Live-action, cinematic. A slow push-in on a street food cook in a crowded night market, tossing noodles "
                 "in a flaming wok under warm neon light, steam rising, shallow depth of field. The cook (S1) grins at the "
                 "camera and says: <d>[English] Fresh and hot, just for you!</d>",
                 "A roaring gas burner, a metal spatula scraping the wok, sizzling oil and a busy crowd in the distance."),
    build_prompt("Live-action, golden hour. A barista (S1) in a small Istanbul coffee shop slides a cup of Turkish coffee "
                 "across the wooden counter, looks up and smiles: <d>[Turkish] Buyurun, kahveniz hazır!</d> "
                 "The camera holds a medium close-up, steam curls from the cup.",
                 "Cups clinking, a coffee grinder, soft chatter and a tram bell outside.",
                 "Soft acoustic guitar, warm and slow."),
    build_prompt("3D animated, Pixar-like style. A tiny orange robot rolls across a moonlit rooftop, stops at the edge and "
                 "looks up as fireworks burst over the city skyline. The camera slowly cranes up behind it.",
                 "Wind on the rooftop, the robot's small servo whirs, distant fireworks popping and echoing.",
                 "A gentle, hopeful orchestral theme that swells with the fireworks."),
]

PROMPT_TIPS = """💡 MiniMax H3 reads three sections: `integrated_multimodal_description:` (what we see, the camera, spoken lines written as
`(S1) ... <d>[English] Hello!</d>`), `overall_soundscape:` (every sound) and `non_diegetic_music:` (music, or N/A).
**Plain text also works:** it is put into these sections with a generic sound line, but the sound is much better when you describe it.
With pictures, describe the video that starts / ends on them. Click an example below to see the full format."""

def save_keyframe(path, width, height, tag):
    """Upload -> exactly the video's size (center crop, no stretching) -> ComfyUI's input folder."""
    if not path:
        return None
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img = ImageOps.fit(img, (int(width), int(height)), Image.LANCZOS)
    name = f"ufh3_{tag}_{uuid.uuid4().hex[:8]}.png"
    img.save(INPUT_DIR / name)
    return name

def ffmpeg(args, timeout=900):
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-600:])

def last_frame_of(video, width, height):
    out = TMP_DIR / f"last_{uuid.uuid4().hex[:8]}.png"
    ffmpeg(["-sseof", "-0.5", "-i", video, "-update", "1", "-q:v", "1", out])
    return save_keyframe(str(out), width, height, "chain")

def join_scenes(paths, out_path):
    """Scenes 2..n start on the previous scene's last frame: drop that one repeated frame, then join picture and sound."""
    inputs, parts = [], []
    for i, p in enumerate(paths):
        inputs += ["-i", p]
        cut = 1 if i else 0
        parts.append(f"[{i}:v]trim=start_frame={cut},setpts=PTS-STARTPTS[v{i}];"
                     f"[{i}:a]atrim=start={cut / 24:.6f},asetpts=PTS-STARTPTS[a{i}]")
    chain = "".join(f"[v{i}][a{i}]" for i in range(len(paths)))
    graph = ";".join(parts) + f";{chain}concat=n={len(paths)}:v=1:a=1[v][a]"
    ffmpeg([*inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out_path])
    return out_path

def log_since(start):
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(start)
            return f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""

def sound_report(text):
    """What the audio check inside ComfyUI found for this video."""
    found = re.findall(r"\[TheBuildAI\] audio: (\d+) of (\d+) samples non-finite, largest finite ([\d.]+)", text)
    if not found:
        return ""
    bad, total, peak = int(found[-1][0]), int(found[-1][1]), float(found[-1][2])
    if bad:
        return (f"\n⚠️ Sound: {100 * bad / max(total, 1):.0f}% of the audio was invalid (a number overflow) and was "
                "replaced with silence. Please report this with the prompt.")
    if peak < 0.02:
        return "\n🔇 Sound: the model made (almost) silent audio. Describe the sounds in overall_soundscape:."
    return f"\n🔊 Sound level: peak {peak:.2f} (this checks the level, not whether it sounds right)"

STAGE_OF = {"cond": "prompt", "first": "prompt", "last": "prompt", "guide": "prompt", "guide_audio": "prompt", "clip": "loading", "vae": "loading", "avae": "loading",
            "unet": "loading", "adapter": "loading", "shift": "loading", "engine": "loading", "sigmas": "loading",
            "guider": "loading", "sampler": "loading", "noise": "loading", "sample": "denoising",
            "frames": "frames", "audio": "sound", "aguard": "sound", "video": "saving", "save": "saving"}

class NodeTimer:
    """Listens to ComfyUI's websocket: it announces each node it starts ('executing'), so the time between two
    announcements is the time of a node. Optional: without the websocket the report falls back to the engine log."""

    def __init__(self, client_id):
        self.events, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self._run, args=(client_id,), daemon=True)
        self.ready = threading.Event()
        self.thread.start()
        self.ready.wait(5)

    def _run(self, client_id):
        try:
            import websocket
            ws = websocket.create_connection(f"ws://127.0.0.1:{PORT}/ws?clientId={client_id}", timeout=5)
            ws.settimeout(1.0)
        except Exception:
            self.ready.set()
            return
        self.ready.set()
        while not self.stop.is_set():
            try:
                msg = ws.recv()
            except Exception as exc:
                if "timed out" in str(exc).lower() or type(exc).__name__ == "WebSocketTimeoutException":
                    continue
                break
            if not isinstance(msg, str):
                continue                      # binary messages are previews
            try:
                m = json.loads(msg)
            except ValueError:
                continue
            if m.get("type") == "executing":
                d = m.get("data") or {}
                self.events.append((time.time(), d.get("prompt_id"), d.get("node")))
        try:
            ws.close()
        except Exception:
            pass

    def stages(self, pid, t_end):
        ev = [(t, node) for t, p, node in self.events if p == pid]
        out = {}
        for (t, node), nxt in zip(ev, ev[1:] + [(t_end, None)]):
            if node is None:
                continue
            stage = STAGE_OF.get(node, "other")
            out[stage] = out.get(stage, 0.0) + max(0.0, nxt[0] - t)
        return out

    def close(self):
        self.stop.set()


def engine_detail(text, steps, denoise):
    """Inside the denoising: the engine's blocks, the waits between the GPUs, and what ComfyUI does around them."""
    if not steps or not DEBUG_DETAILS:
        return ""
    waits = re.findall(r"\[TBA engine\] step \d+:.*?waiting for the other GPU ([\d.]+)/([\d.]+) s", text)
    calls = re.findall(r"\[TBA engine\] model call: ([\d.]+) s in all \| before the blocks ([\d.]+) s \(freeing other "
                       r"models ([\d.]+) s\) \| blocks ([\d.]+) s \| after the blocks ([\d.]+) s", text)
    mode = re.findall(r"\[TBA engine\] step \d+:.*?\| (FP\d+ residual, \w+ exchange)", text)
    out = f"\n🔍 blocks {sum(steps):.0f}s" + (f" [{mode[-1]}]" if mode else "")
    if waits:
        out += f" (GPUs waiting for each other {sum(float(a) for a, _ in waits):.0f}s / {sum(float(b) for _, b in waits):.0f}s)"
    if calls:
        c = [sum(float(x[i]) for x in calls) for i in range(5)]
        out += (f" · before the blocks {c[1]:.0f}s · freeing other models {c[2]:.0f}s · after the blocks {c[4]:.0f}s"
                f" · model calls {len(calls)}")
        if denoise:
            out += f" · sampler outside the model {max(0.0, denoise - c[0]):.0f}s"
    detail = re.findall(r"detail: leaving the engine ([\d.]+) s, rest of the block loop ([\d.]+) s, output layer ([\d.]+) s", text)
    if detail:
        d = [sum(float(x[i]) for x in detail) for i in range(3)]
        out += f"\n🔍 after the blocks: leaving the engine {d[0]:.0f}s · rest of the block loop {d[1]:.0f}s · output layer {d[2]:.0f}s"
    ol = re.findall(r"output layer: ([\d.]+) s in the final layer, ([\d.]+) s after it \| releasing the cache ([\d.]+) s \| "
                    r"GPU 0 after the blocks: ([\d.]+) GiB allocated, ([\d.]+) GiB reserved, ([\d.]+) GiB free after release \| "
                    r"final layer weights on (\S+)", text)
    if ol:
        o = ol[-1]
        out += (f"\n🔍 output: final layer {sum(float(x[0]) for x in ol):.0f}s · after it {sum(float(x[1]) for x in ol):.0f}s"
                f" · cache release {sum(float(x[2]) for x in ol):.0f}s · GPU 0: {o[3]} GiB used, {o[4]} GiB reserved,"
                f" {o[5]} GiB free · weights on {o[6]}")
    gap = re.findall(r"between the block loop and the final layer ([\d.]+) s", text)
    if gap:
        out += f" · block loop → final layer {sum(float(g) for g in gap):.0f}s"
    if "[TBA engine] GPU memory ran out" in text:
        out += "\n⚠️ GPU 0 ran out of memory with the balanced split: the engine went back to 26 heads (once per session)"
    where = re.findall(r"the main thread was in: (.+)", text)
    if where:
        out += "\n🔍 where: " + where[-1].strip()[:400]
    peaks = re.findall(r"\[TBA engine\] step \d+:.*?peak ([\d.]+)/([\d.]+) GiB", text)
    if peaks:
        out += f" · GPU memory peak {max(float(a) for a, _ in peaks):.1f} / {max(float(b) for _, b in peaks):.1f} GiB"
    return out


def timing_report(text, total, stages=None):
    """Where the time went: ComfyUI's node timings when available, the engine's own step lines for the denoising."""
    steps = [float(x) for x in re.findall(r"\[TBA engine\] step \d+: \d+ tokens x \d+ blocks in ([\d.]+) s", text)]
    per_step = f" ({sum(steps) / len(steps):.1f}s/step)" if steps else ""
    if stages:
        order = ["prompt", "denoising", "frames", "sound", "saving", "loading", "other"]
        names = {"prompt": "prompt", "denoising": "denoising", "frames": "frames (DWD)", "sound": "sound",
                 "saving": "saving", "loading": "loading", "other": "other"}
        parts = [f"{names[k]} {stages[k]:.0f}s" + (per_step if k == "denoising" else "") for k in order
                 if stages.get(k, 0) >= 0.5]
        return ("\n⏱️ " + " · ".join(parts) if parts else "") + engine_detail(text, steps, stages.get("denoising"))
    if not steps:
        return ""
    den = sum(steps)
    return f"\n⏱️ denoising {den:.0f}s{per_step} · everything else {max(0.0, total - den):.0f}s"

# ---------------------------------------------------------------- background jobs (the page polls them)
JOB = {"running": False, "cancel": False, "status": "Ready.", "version": 0, "kind": None, "video": None}
JOB_LOCK = threading.Lock()

def progress_from_log(text):
    writer = re.findall(r"\[TheBuildAI\] story writer: (.+)", text)
    if writer:
        return writer[-1].strip()
    done = len(re.findall(r"\[TBA engine\] step \d+:", text))
    if done:
        return f"denoising: {done} step(s) done"
    if "[TBA engine] self-check" in text:
        return "preparing the engine weights (first video only, about 1-2 min)"
    if "[TBA engine] installed" in text or "Requested to load" in text:
        return "loading / encoding the prompt"
    return "encoding the prompt"

def run_graph(graph, label, output="save"):
    start = LOG_FILE.stat().st_size
    client_id = uuid.uuid4().hex
    timer = NodeTimer(client_id)
    r = requests.post(BASE_URL + "/prompt", json={"prompt": graph, "client_id": client_id}, timeout=60)
    if r.status_code != 200:
        timer.close()
        raise RuntimeError("ComfyUI rejected the job: " + r.text[:1500])
    pid = r.json()["prompt_id"]
    t0 = time.time()
    while True:
        if JOB["cancel"]:
            requests.post(BASE_URL + "/interrupt", timeout=10)
        try:
            hist = requests.get(f"{BASE_URL}/history/{pid}", timeout=60).json()
        except requests.RequestException:
            hist = {}
        if pid in hist:
            break
        if SERVER.poll() is not None:
            raise RuntimeError("ComfyUI stopped (probably out of memory). End of the log:\n" + log_tail(30))
        JOB["status"] = f"⏳ {label} · {fmt_secs(time.time() - t0)} · {progress_from_log(log_since(start))}"
        time.sleep(2)
    t_end = time.time()
    timer.close()
    status = hist[pid].get("status", {})
    if status.get("status_str") != "success":
        for name, data in status.get("messages", []):
            if name == "execution_interrupted":
                raise RuntimeError("Stopped.")
            if name == "execution_error":
                raise RuntimeError(f"{data.get('node_type', '?')}: {data.get('exception_message', '?')}".strip())
        raise RuntimeError("The job failed. End of the log:\n" + log_tail(30))
    if output != "save":
        return hist[pid]["outputs"].get(output, {})
    items = hist[pid]["outputs"]["save"]
    item = (items.get("images") or items.get("videos"))[0]
    path = GEN_DIR / item.get("subfolder", "") / item["filename"]
    if not path.exists():
        raise RuntimeError(f"Video not found: {path}")
    text = log_since(start)
    return str(path), sound_report(text) + timing_report(text, t_end - t0, timer.stages(pid, t_end))

def tg_notify(text):
    token = globals().get("TELEGRAM_BOT_TOKEN", "")
    chat_id = globals().get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": str(text)[:4000]},
            timeout=20,
        )
        return r.ok
    except Exception as _tg_err:
        print("Telegram sendMessage failed:", _tg_err)
        return False

def tg_send_video(video_path, caption=""):
    token = globals().get("TELEGRAM_BOT_TOKEN", "")
    chat_id = globals().get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id or not video_path:
        return False
    p = Path(video_path)
    if not p.exists():
        return False
    size_mb = p.stat().st_size / (1024 * 1024)
    if size_mb > 49.0:
        return tg_notify(f"{caption}\n\nVideo quá lớn ({size_mb:.1f} MB > 50 MB giới hạn Telegram Bot API). Vui lòng tải trực tiếp từ Kaggle Output.")
    try:
        with p.open("rb") as fh:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendVideo",
                data={"chat_id": chat_id, "caption": str(caption)[:1000], "supports_streaming": "true"},
                files={"video": (p.name, fh, "video/mp4")},
                timeout=180,
            )
        if not r.ok:
            print("Telegram sendVideo HTTP", r.status_code, r.text[:200])
        return r.ok
    except Exception as _tg_err:
        print("Telegram sendVideo failed:", _tg_err)
        return False

def _finish(kind, video=None, status="Ready."):
    with JOB_LOCK:
        JOB.update(running=False, cancel=False, status=status, kind=kind, video=video, version=JOB["version"] + 1)
    if kind != "analyze":
        if video and Path(video).exists():
            tg_send_video(video, f"🎬 MiniMax H3 Music Video\n{status}")
        elif status and status.startswith("❌"):
            tg_notify(f"❌ MiniMax H3 Music Video lỗi ({kind}):\n{status}")

def _start(kind, target, *args):
    with JOB_LOCK:
        if JOB["running"]:
            return False
        JOB.update(running=True, cancel=False, kind=kind, status="⏳ Starting...")
    threading.Thread(target=target, args=args, daemon=True).start()
    return True

# ---------------------------------------------------------------- shared: prompts, audio slices, joining, helper processes
# ---------------------------------------------------------------- lip sync
def _seed(seed):
    return random.randint(0, 2**31 - 1) if seed is None or int(seed) < 0 else int(seed)

LANGUAGES = {"English": "en", "Turkish": "tr", "Spanish": "es", "Portuguese": "pt", "French": "fr", "German": "de",
             "Italian": "it", "Arabic": "ar", "Hindi": "hi", "Russian": "ru", "Japanese": "ja", "Korean": "ko",
             "Chinese": "zh", "Indonesian": "id", "Vietnamese": "vi", "Thai": "th", "Polish": "pl", "Dutch": "nl"}
MODES = {"🗣️ Talking": "talk", "🎵 Singing": "sing"}
SOUNDTRACKS = {"🎙️ My original audio (recommended)": "original", "🤖 H3's own sound": "h3"}
DEFAULT_SCENE = ("Live-action, cinematic, soft natural light. A medium close-up of the person facing the camera, "
                 "a softly blurred background. Static camera.")

def lipsync_prompt(scene, mode, transcript, language):
    """H3's sections for a talking / singing clip. A full H3 prompt (with its sections) is used as it is."""
    scene = (scene or "").strip() or DEFAULT_SCENE
    if is_formatted(scene):
        return scene
    words = re.sub(r"[<>]", "", (transcript or "").strip())
    if mode == "sing":
        action = ("The person (S1) sings with emotion to the camera, the mouth opening wide on long notes, the lips "
                  "following every word.")
        line = f" (S1) sings: <d>[{language}] {words}</d>" if words else ""
        return build_prompt(f"{scene} {action}{line}", "A clear singing voice, close to the microphone.",
                            "The music of the song.")
    action = ("The person (S1) talks to the camera with natural expressions and small head movements, the lips "
              "following every word.")
    line = f" (S1) says: <d>[{language}] {words}</d>" if words else ""
    return build_prompt(f"{scene} {action}{line}", "A clear voice speaking close to the microphone, a quiet room.")

def cut_audio(wav, start, take, length, tag):
    """`take` seconds of the WAV from `start`, padded with silence to `length` -> ComfyUI's input folder."""
    name = f"ufh3_voice_{tag}_{uuid.uuid4().hex[:8]}.wav"
    # -ss / -t on the input: the padding filter then counts from the start of the part
    ffmpeg(["-ss", f"{start:.6f}", "-t", f"{take:.6f}", "-i", wav, "-af", f"apad=whole_dur={length:.6f}",
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", INPUT_DIR / name])
    return name

def words_in(words, a, b):
    """The words that fall in [a, b) seconds. A word is placed by a point near its end: Whisper often starts a word
    early (in the pause before it), which would hand the first word of a turn to the speaker before."""
    return " ".join(w for s, e, w in words if a <= 0.25 * s + 0.75 * e < b)

def typed_words(text, seconds):
    """Typed words (e.g. song lyrics) spread evenly over the audio, line by line, when there is no transcript with
    times: every line gets an equal slot. Good enough to give each part roughly its own lines."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip() and not re.match(r"^\[.*\]$", l.strip())]
    out, slot = [], seconds / max(1, len(lines))
    for i, line in enumerate(lines):
        ws = line.split()
        for j, w in enumerate(ws):
            t = (i + (j + 0.5) / len(ws)) * slot
            out.append((t, t, w))
    return out

def join_shots(shots, out_path, seconds, voice_wav=None):
    """Keeps frames [drop, end - g) of every shot (a chained shot's first frame repeats the shot before), joins them,
    and puts the original voice (voice_wav) or H3's own sound under them, cut to the audio's length."""
    inputs, parts = [], []
    for i, s in enumerate(shots):
        inputs += ["-i", s["path"]]
        a, b = s["drop"], s["end"] - s["g"]
        parts.append(f"[{i}:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{i}]")
        if voice_wav is None:
            parts.append(f"[{i}:a]atrim=start={a / 24:.6f}:end={b / 24:.6f},asetpts=PTS-STARTPTS[a{i}]")
    n = len(shots)
    if voice_wav is None:
        graph = ";".join(parts) + ";" + "".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        inputs += ["-i", voice_wav]
        graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
        maps = ["-map", "[v]", "-map", f"{n}:a"]
    ffmpeg([*inputs, "-filter_complex", graph, *maps, "-t", f"{seconds:.3f}", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out_path])
    return out_path
WHISPER_DIR = COMFY_HOME / "models" / "STT" / "faster-whisper-small"

def model_files(folder, repo, rev, files, what):
    """Downloads pinned files once and checks the large ones with SHA256 (a marker remembers the check)."""
    marker = folder / (".verified_" + rev)
    if marker.exists():
        return
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        if not (folder / name).exists():
            JOB["status"] = f"⏳ Downloading the {what}, once: {name}..."
            hf_hub_download(repo, name, revision=rev, local_dir=str(folder))
    JOB["status"] = f"⏳ Checking the {what} (SHA256)..."
    for name, digest in files.items():
        if digest and sha256_of(folder / name) != digest:
            (folder / name).unlink()
            raise RuntimeError(f"{name} does not match its SHA256; it was deleted, try again.")
    marker.write_text("ok")

def run_helper(script, job, env_extra, label):
    """Runs a helper script in its own process; it prints PROGRESS / RESULT / ERROR lines. Stops it on Stop."""
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", **env_extra}
    proc = subprocess.Popen([sys.executable, str(script), json.dumps(job, ensure_ascii=False)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail, found = [], {}

    def read():
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("PROGRESS "):
                JOB["status"] = f"⏳ {label} · {fmt_secs(time.time() - t0)} · {line[9:]}"
            elif line.startswith("RESULT "):
                found["result"] = json.loads(line[7:])
            elif line:
                tail.append(line)
                del tail[:-40]

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            if JOB["cancel"]:
                raise RuntimeError("Stopped.")
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    reader.join(timeout=10)
    if proc.returncode != 0 or "result" not in found:
        msg = next((l[6:] for l in reversed(tail) if l.startswith("ERROR ")), None)
        raise RuntimeError(f"{label}: " + (msg or "the process failed:\n" + "\n".join(tail[-15:])))
    return found["result"]

WORDS_CACHE = {}

def transcribe(wav, language, vad=False, clips=None):
    """[(start, end, word)] of the WAV, with faster-whisper on the CPU (the GPUs keep the engine). clips: listen only
    inside these (start, end) seconds; vad: Whisper's own voice detector instead."""
    clips = [round(x, 2) for s, e in (clips or []) for x in (s, e)]
    key = (wav, language, vad, tuple(clips))
    if key not in WORDS_CACHE:
        model_files(WHISPER_DIR, WHISPER_REPO, WHISPER_REV, WHISPER_FILES, "transcript model (461 MB)")
        mono, _ = prepare_audio(wav, mono16k=True)           # Whisper listens at 16 kHz mono
        res = run_helper(WHISPER_SCRIPT, {"dir": str(WHISPER_DIR), "audio": mono, "language": LANGUAGES.get(language),
                                          "threads": os.cpu_count(), "vad": bool(vad), "clips": clips},
                         {"CUDA_VISIBLE_DEVICES": ""}, "Transcript")
        WORDS_CACHE[key] = [tuple(x) for x in res["words"]]
    return WORDS_CACHE[key]

def stop_job():
    if JOB["running"]:
        JOB["cancel"] = True
        try:
            requests.post(BASE_URL + "/interrupt", timeout=10)
        except Exception:
            pass
        return "Stopping..."
    return "Nothing is running."

def recent_files():
    files = [p for p in GEN_DIR.rglob("*") if p.suffix in (".mp4", ".wav") and p.is_file()
             and "warmup" not in str(p) and "/part" not in p.as_posix() and "/shot" not in p.as_posix()]
    return [str(p) for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:12]]

def ram_note():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"RAM {vm.used / 2**30:.1f}/{vm.total / 2**30:.0f} GiB"
    except Exception:
        return ""

def restart_comfy():
    """ComfyUI was killed (almost always: the system RAM ran out). Starts it again with the same settings; the engine
    loads its weights again on the next video (about 1-2 min)."""
    global SERVER, log_fp
    try:
        log_fp.close()
    except Exception:
        pass
    log_fp = open(LOG_FILE, "a", encoding="utf-8")
    SERVER = subprocess.Popen(args, cwd=COMFY_HOME, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
    (WORK_ROOT / "server.pid").write_text(str(SERVER.pid))
    t0 = time.time()
    while time.time() - t0 < 600:
        if SERVER.poll() is not None:
            raise RuntimeError("ComfyUI did not start again:\n" + log_tail(30))
        try:
            if requests.get(BASE_URL + "/system_stats", timeout=10).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("ComfyUI was not ready 10 minutes after the restart:\n" + log_tail(30))

def run_shot(graph, label):
    """run_graph, plus one automatic restart of ComfyUI if it is killed during a shot; the shot is then made again and
    the shots already made are kept."""
    try:
        return run_graph(graph, f"{label} · {ram_note()}")
    except RuntimeError as exc:
        if "ComfyUI stopped" not in str(exc) or JOB["cancel"]:
            raise
        died = "ComfyUI was killed during this shot" + (f" ({ram_note()} after it)." if ram_note() else ".")
        JOB["status"] = f"⚠️ {died} Starting it again, the finished shots are kept..."
        print(died, "Restarting it. End of its log:\n" + log_tail(12))
        restart_comfy()
        try:
            return run_graph(graph, f"{label} · made again after a restart · {ram_note()}")
        except RuntimeError as exc2:
            raise RuntimeError(f"{exc2}\n\nIt was killed twice in a row on this shot ({ram_note()}): try a smaller "
                               "resolution or shorter shots.") from None

# ---------------------------------------------------------------- music video: song analysis
MIXES = {"🎤 Mostly singing": 0, "⚖️ Balanced (every 3rd singing shot becomes a story shot)": 3,
         "🎞️ More story (every 2nd singing shot becomes a story shot)": 2}
DEMUCS_DIR = COMFY_HOME / "models" / "demucs" / "htdemucs"
DEFAULT_WORLD = ("Live-action, cinematic music video, a neon-lit city at night, moody pink and cyan light, light haze, "
                 "shallow depth of field.")
FRAMINGS = [("Close-up of the singer", "slow push-in"), ("Medium shot of the singer", "slow orbit around her"),
            ("Medium close-up of the singer from a slightly low angle", "static camera"),
            ("Wide shot of the singer in the place", "slow crane up")]
BROLL = ["The singer walks through the place, not singing, looking around, hair moving.",
         "Atmospheric details of the place: lights, reflections and textures, the camera glides slowly, no people in focus.",
         "The singer turns toward the camera and smiles, not singing.",
         "Wide establishing shot of the place, slow aerial camera move.",
         "The singer dances freely to the music, not singing, energetic handheld camera."]
MV = {"analysis": None, "render": None}     # the last song analysis, the last rendered shots

def separate(wav):
    """The song -> (vocals, music) as 48 kHz stereo WAVs, with Demucs on the CPU."""
    model_files(DEMUCS_DIR, DEMUCS_REPO, DEMUCS_REV, DEMUCS_FILES, "vocal splitter (80 MB)")
    tag = uuid.uuid4().hex[:8]
    src44, v44, m44 = (str(TMP_DIR / f"{n}_{tag}.wav") for n in ("song44", "vocals44", "music44"))
    ffmpeg(["-i", wav, "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", src44])
    run_helper(SEPARATE_SCRIPT, {"dir": str(DEMUCS_DIR), "audio": src44, "vocals": v44, "music": m44,
                                 "threads": os.cpu_count()}, {"CUDA_VISIBLE_DEVICES": ""}, "Vocals")
    out = []
    for src, name in ((v44, "vocals"), (m44, "music")):
        dst = str(TMP_DIR / f"{name}_{tag}.wav")
        ffmpeg(["-i", src, "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", dst])
        out.append(dst)
    return out[0], out[1]

def beat_times(wav):
    """(tempo, [beat times in seconds]) with librosa."""
    import librosa
    y, sr = librosa.load(wav, sr=22050, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return float(np.atleast_1d(tempo)[0]), [float(b) for b in beats]

def vocal_regions(vocals, window=0.1):
    """Where the singing is: the vocal track's loudness in 0.1 s steps; gaps under 0.7 s are joined."""
    x, sr = read_mono(prepare_audio(vocals, mono16k=True)[0])
    n = int(sr * window)
    if len(x) < n:
        return []
    rms = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(axis=1))
    on = rms > 0.12 * max(float(np.percentile(rms, 95)), 1e-6)
    regions, start = [], None
    for i, active in enumerate(on):
        if active and start is None:
            start = i * window
        elif not active and start is not None:
            regions.append([start, i * window])
            start = None
    if start is not None:
        regions.append([start, len(on) * window])
    joined = []
    for s, e in regions:
        if joined and s - joined[-1][1] < 0.7:
            joined[-1][1] = e
        else:
            joined.append([s, e])
    return [(s, e) for s, e in joined if e - s >= 0.4]

def coverage(a, b, regions):
    return sum(max(0.0, min(b, e) - max(a, s)) for s, e in regions) / max(b - a, 1e-6)

def lyrics_over(text, regions):
    """Typed lyrics spread over the singing only (not over intros and breaks), when the transcript heard nothing."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip() and not re.match(r"^\[.*\]$", l.strip())]
    total = sum(e - s for s, e in regions)
    if not lines or total <= 0:
        return []
    out = []
    for i, line in enumerate(lines):
        ws = line.split()
        for j, w in enumerate(ws):
            pos = (i + (j + 0.5) / len(ws)) / len(lines) * total     # position inside the singing time
            for s, e in regions:
                if pos <= e - s:
                    out.append((s + pos, s + pos, w))
                    break
                pos -= e - s
    return out

def plan_mv(seconds, beats, regions, words, mix_every):
    """The song cut into shots: every cut on a beat, a pause between words or the start / end of a sung phrase,
    MV_SHOT_MIN-MV_SHOT_MAX s apart. Shots with singing are A-roll (lip sync), the others B-roll."""
    bars = {round(b, 3) for i, b in enumerate(beats) if i % 4 == 0}
    edges = []
    for s, e in regions:    # a sung phrase starts just before its first word and ends just after its last one
        first = [ws for ws, _, _ in words if s - 1.0 <= ws <= s + 0.5]
        last = [we for _, we, _ in words if e - 0.5 <= we <= e + 1.0]
        edges += [max(0.0, min([s] + first) - 0.1), min(seconds, max([e] + last) + 0.1)]
    cands = sorted({round(b, 3) for b in beats} | {round(x, 3) for x in edges})
    cuts, t = [0.0], 0.0
    while seconds - t > MV_SHOT_MAX:
        best = None
        for c in cands:
            length = c - t
            if not MV_SHOT_MIN <= length <= MV_SHOT_MAX:
                continue
            score = -abs(length - MV_SHOT_TARGET) / 2
            if any(ws < c < we for ws, we, _ in words):
                score -= 6                                   # never inside a word
            if any(abs(c - x) < 0.25 for x in edges):
                score += 2.5                                 # a sung phrase starts or ends here
            if c in bars:
                score += 1                                   # the first beat of a bar
            for (_, e0, _), (s1, _, _) in zip(words, words[1:]):
                if e0 <= c <= s1:
                    score += 2 * min(s1 - e0, 1.0)           # a breath between two words
                    break
            if best is None or score > best[0]:
                best = (score, c)
        t = best[1] if best else t + MV_SHOT_TARGET
        cuts.append(t)
    if seconds - cuts[-1] < MV_SHOT_MIN and len(cuts) > 1:
        cuts.pop()                                           # a short last shot joins the one before
    cuts.append(seconds)
    rows, singing = [], 0
    for a, b in zip(cuts, cuts[1:]):
        kind = "A" if coverage(a, b, regions) >= 0.35 else "B"
        if kind == "A":
            singing += 1
            if mix_every and singing % mix_every == 0:
                kind = "B"
        rows.append([a, kind])
    return rows

def fmt_time(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"

SHOTLIST_HELP = ("# start | type | photo | scene      type: A = singing (lip sync), B = story shot (no singing)\n"
                 "# photo: 1-3 = singer photo, b1-b3 = story photo, - = none (made from the text only)\n")

def shotlist_text(rows, n_singer, n_broll):
    lines, a_i, b_i = [], 0, 0
    for start, kind in rows:
        if kind == "A":
            framing, camera = FRAMINGS[a_i % len(FRAMINGS)]
            photo = str(a_i % n_singer + 1) if n_singer else "-"
            scene = f"{framing}, {camera}."
            a_i += 1
        else:   # story shots go round the story photos, then the singer photos (the singer not singing)
            pool = [f"b{i + 1}" for i in range(n_broll)] + [str(i + 1) for i in range(n_singer)]
            photo = pool[b_i % len(pool)] if pool else "-"
            scene = BROLL[b_i % len(BROLL)]
            b_i += 1
        lines.append(f"{fmt_time(start)} | {kind} | {photo} | {scene}")
    return SHOTLIST_HELP + "\n".join(lines)

def parse_time(text):
    m = re.match(r"^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$", text)
    if not m:
        raise ValueError(f"'{text}' is not a time (write it like 0:12.5)")
    return (int(m.group(1)) * 60 if m.group(1) else 0) + float(m.group(2))

def parse_shotlist(text, seconds):
    """-> [(start, end, kind, photo, scene)] covering the whole song."""
    rows = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|", 3)]
        if len(parts) != 4:
            raise ValueError(f"Shot line needs 4 parts 'start | type | photo | scene': '{line[:60]}'")
        start, kind, photo, scene = parse_time(parts[0]), parts[1].upper(), parts[2].lower(), parts[3]
        if kind not in ("A", "B"):
            raise ValueError(f"Shot type must be A or B: '{line[:60]}'")
        if not re.match(r"^(-|[123]|b[123])$", photo):
            raise ValueError(f"Photo must be 1, 2, 3, b1, b2, b3 or -: '{line[:60]}'")
        if start < seconds:
            rows.append((start, kind, photo, scene))
    if not rows:
        raise ValueError("The shot list is empty: press 🔍 Analyze the song first.")
    rows.sort(key=lambda r: r[0])
    rows[0] = (0.0,) + rows[0][1:]
    out = []
    for i, (start, kind, photo, scene) in enumerate(rows):
        end = rows[i + 1][0] if i + 1 < len(rows) else seconds
        if end - start >= 0.2:
            out.append((start, end, kind, photo, scene))
    return out

def same_song(song):
    an = MV["analysis"]
    return an is not None and song and an["key"] == (str(song), os.path.getmtime(song))

def analyze(song, lyrics, language, mix_label, n_singer, n_broll):
    if not song:
        raise ValueError("Add the song first.")
    t0 = time.time()
    JOB["status"] = "⏳ Preparing the song..."
    wav, seconds = prepare_audio(song)
    vocals, music = separate(wav)
    JOB["status"] = "⏳ Finding the beats and the singing..."
    tempo, beats = beat_times(wav)
    regions = vocal_regions(vocals)
    # Whisper listens only where the singing is (with a little margin): no words invented in the intro or the breaks
    words = transcribe(vocals, language, clips=[(max(0.0, s - 0.4), min(seconds, e + 0.4)) for s, e in regions])
    typed = not words and bool((lyrics or "").strip())
    if typed:
        words = lyrics_over(lyrics, regions)
    rows = plan_mv(seconds, beats, regions, words, MIXES[mix_label])
    MV["analysis"] = dict(key=(str(song), os.path.getmtime(song)), wav=wav, seconds=seconds, vocals=vocals, music=music,
                          words=words, tempo=tempo, beats=beats, regions=regions, typed=typed)
    sung = sum(e - s for s, e in regions) / max(seconds, 1e-6)
    n_a = sum(1 for r in rows if r[1] == "A")
    summary = (f"✅ Analyzed in {fmt_secs(time.time() - t0)}: {seconds:.1f} s{_cut_note(seconds)} · {tempo:.0f} BPM · "
               f"singing {100 * sung:.0f}% of the song · {len(rows)} shots ({n_a} singing, {len(rows) - n_a} story) · "
               + ("lyrics: typed, spread over the singing" if typed else f"transcript: {len(words)} words")
               + "\nCheck the shot list, change any scene or photo, then press 🎬 Make the music video.")
    return shotlist_text(rows, n_singer, n_broll), summary

# ---------------------------------------------------------------- music video: shots, rendering
def mv_shots(rows, seconds, w, h):
    """Each shot list row -> one H3 shot, or a chain of shots if it is longer than the T4s can make at once."""
    fits = fitting_lengths(w, h)
    total = max(1, math.ceil(seconds * 24))
    shots = []
    for k, (start, end, kind, photo, scene) in enumerate(rows):
        a, b = min(total - 1, round(start * 24)), (total if k == len(rows) - 1 else round(end * 24))
        for s in segment_shots(a, b, fits, photo, tag=k):
            s.update(kind=kind, scene=scene)
            shots.append(s)
    return shots

def mv_estimate(shotlist, res, aspect, steps_label, attention_label):
    an = MV["analysis"]
    if an is None:
        return "ℹ️ Add the song and press 🔍 Analyze the song: the plan and the time show up here."
    try:
        w, h = RESOLUTIONS[res][aspect]
        shots = mv_shots(parse_shotlist(shotlist, an["seconds"]), an["seconds"], w, h)
    except Exception as exc:
        return f"⚠️ {str(exc)[:300]}"
    t = plan_time(shots, w, h, STEP_CHOICES[steps_label])
    return (f"ℹ️ {an['seconds']:.1f} s → {w}×{h}, {len({s['tag'] for s in shots})} shots ({len(shots)} H3 videos): "
            f"about **{fmt_secs(t)}**" + _notes(attention_label))

def shot_prompt(s, an, world, language):
    a, b = (s["g"] + s["drop"]) / 24, s["end"] / 24
    scene = f"{(world or DEFAULT_WORLD).strip()} {s['scene']}".strip()
    if s["kind"] == "A":
        return lipsync_prompt(scene, "sing", words_in(an["words"], a, b), language)
    if is_formatted(s["scene"]):
        return s["scene"]
    return build_prompt(scene, "The ambient sound of the place.")

def render_mv(shots, an, photos, world, language, w, h, steps, seed, attention, music_guide, only=None):
    """Makes the shots (all, or only those of the rows in `only`, keeping the others' videos)."""
    keyframes = {}
    for key, p in photos.items():
        if p:
            keyframes[key] = save_keyframe(p, w, h, f"photo_{key}")
    todo = [s for s in shots if only is None or s["tag"] in only]
    reports, prev = [], None
    for i, s in enumerate(shots):
        if only is not None and s["tag"] not in only:
            prev = s
            continue
        if JOB["cancel"]:
            raise RuntimeError("Stopped.")
        if s["first"] == "chain":
            key = last_frame_of(prev["path"], w, h)
        else:
            if s["first"] != "-" and s["first"] not in keyframes:
                raise ValueError(f"Shot {s['tag'] + 1} uses photo {s['first']}, but that photo is empty.")
            key = keyframes.get(s["first"])
        stem = an["vocals"] if s["kind"] == "A" else (an["music"] if music_guide else None)
        voice = cut_audio(stem, s["g"] / 24, (s["end"] - s["g"]) / 24, s["n"] / 24, f"shot{i + 1}") if stem else None
        graph = build_graph(shot_prompt(s, an, world, language), w, h, s["n"], steps, seed + i, key, None, attention,
                            prefix=f"ultra_fast_h3_mv/shot{i + 1}", audio=voice)
        n = todo.index(s) + 1
        path, report = run_shot(graph, f"Shot {s['tag'] + 1} ({'singing' if s['kind'] == 'A' else 'story'}) · "
                                        f"video {n} of {len(todo)}")
        s["path"] = path
        STATE["ready"] = True
        if report.strip():
            reports.append(f"shot {s['tag'] + 1}: " + report.strip().splitlines()[-1])
        prev = s
    return reports

def mv_worker(song, lyrics, language, mix_label, p1, p2, p3, b1, b2, b3, world, shotlist, music_guide, res, aspect,
              steps_label, seed, attention_label):
    t0 = time.time()
    try:
        photos = {"1": p1, "2": p2, "3": p3, "b1": b1, "b2": b2, "b3": b3}
        if not same_song(song):          # a new song (or none analyzed yet): analyze it, its own shot list is used
            shotlist, _ = analyze(song, lyrics, language, mix_label, len([p for p in (p1, p2, p3) if p]),
                                  len([p for p in (b1, b2, b3) if p]))
            JOB["shotlist"] = shotlist
        an = MV["analysis"]
        w, h = RESOLUTIONS[res][aspect]
        steps, attention = STEP_CHOICES[steps_label], ATTENTION_CHOICES[attention_label]
        rows = parse_shotlist(shotlist, an["seconds"])
        shots = mv_shots(rows, an["seconds"], w, h)
        seed = _seed(seed)
        reports = render_mv(shots, an, photos, world, language, w, h, steps, seed, attention, music_guide)
        JOB["status"] = "⏳ Putting the song under the video..."
        out = str(GEN_DIR / f"music_video_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        join_shots(shots, out, an["seconds"], an["wav"])
        MV["render"] = dict(shots=shots, rows=rows, seed=seed, settings=(w, h, steps, attention, music_guide),
                            photos=photos, world=world, language=language)
        _finish("mv", out, f"✅ Music video done in {fmt_secs(time.time() - t0)} · {w}×{h} · {an['seconds']:.1f} s · "
                           f"{len(rows)} shots · {steps} steps · seed {seed}\n"
                           "Not happy with one shot? Put its number below and press 🔁 Remake this shot.\n"
                           + "".join(r + "\n" for r in reports) + out)
    except Exception as exc:
        _finish("mv", None, f"❌ {str(exc)[:1500]}")

def remake_worker(number, shotlist, world):
    t0 = time.time()
    try:
        last, an = MV["render"], MV["analysis"]
        if not last:
            raise ValueError("Make the music video first.")
        k = int(number or 0) - 1
        if not 0 <= k < len(last["rows"]):
            raise ValueError(f"Pick a shot number from 1 to {len(last['rows'])}.")
        rows = parse_shotlist(shotlist, an["seconds"])
        if len(rows) != len(last["rows"]) or rows[k][:2] != last["rows"][k][:2]:
            raise ValueError("The shot list changed its times since the video was made: make the whole video again.")
        w, h, steps, attention, music_guide = last["settings"]
        for s in last["shots"]:
            if s["tag"] == k:
                s.update(kind=rows[k][2], scene=rows[k][4], first=rows[k][3] if s["first"] != "chain" else "chain")
        last["seed"] += 1000 + random.randint(0, 99999)                 # a new take of this shot
        reports = render_mv(last["shots"], an, last["photos"], world or last["world"], last["language"], w, h, steps,
                            last["seed"], attention, music_guide, only={k})
        JOB["status"] = "⏳ Putting the song under the video..."
        out = str(GEN_DIR / f"music_video_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        join_shots(last["shots"], out, an["seconds"], an["wav"])
        _finish("mv", out, f"✅ Shot {k + 1} made again in {fmt_secs(time.time() - t0)} (new seed), the video is joined again.\n"
                           + "".join(r + "\n" for r in reports) + out)
    except Exception as exc:
        _finish("mv", None, f"❌ {str(exc)[:1500]}")

def analyze_worker(song, lyrics, language, mix_label, p1, p2, p3, b1, b2, b3):
    try:
        text, summary = analyze(song, lyrics, language, mix_label, len([p for p in (p1, p2, p3) if p]),
                                len([p for p in (b1, b2, b3) if p]))
        JOB["shotlist"] = text
        _finish("analyze", None, summary)
    except Exception as exc:
        _finish("analyze", None, f"❌ {str(exc)[:1500]}")

# ---------------------------------------------------------------- the AI director (Qwen3-4B, the video notebook's scene writer)
def writer_brief(rows, an, world):
    lines = []
    for k, (start, end, kind, photo, scene) in enumerate(rows):
        if kind == "A":
            sung = words_in(an["words"], start, end)
            what = "A-roll, the singer sings to the camera" + (f' (she sings: "{sung}")' if sung else "")
        else:
            what = "B-roll, the singer does NOT sing (or no people at all)"
        lines.append(f"Shot {k + 1}, {start:.1f}-{end:.1f} s: {what}.")
    return ("You are the director of a music video. Every shot is generated by a video model from your text, starting "
            "from a photo of the singer.\n"
            f"World and style of the whole video: {(world or DEFAULT_WORLD).strip()}\n"
            f"The song is already cut into {len(rows)} shots, in this order:\n" + "\n".join(lines) + "\n\n"
            "For every shot write one \"picture\": 25-45 words in English, present tense: the shot size (close-up, "
            "medium, wide), the camera movement, the light, and what happens. Vary the shot size and the camera from shot "
            "to shot and follow the mood of the words. Keep the same place style and the same singer look in every shot. "
            "A-roll: she sings to the camera, her mouth clearly visible. B-roll: she does not sing: she walks, dances, "
            "looks around, or show details of the place. Do not repeat the world description and do not write the lyrics. "
            "No text on screen, no real or famous people.\n"
            'Answer with JSON only: {"title": "...", "scenes": [{"picture": "..."}]} with exactly '
            f"{len(rows)} scenes, in order.")

def write_worker(shotlist, world, seed):
    t0 = time.time()
    try:
        an = MV["analysis"]
        if an is None:
            raise ValueError("Press 🔍 Analyze the song first.")
        rows = parse_shotlist(shotlist, an["seconds"])
        graph = {"w": {"class_type": "TBA Story Writer", "inputs": {
            "idea": (world or DEFAULT_WORLD).strip(), "scenes": len(rows), "seconds": 6.0, "language": "none",
            "seed": _seed(seed), "brief": writer_brief(rows, an, world)}}}
        out = run_graph(graph, "The AI director is writing the shots", output="w")
        data = json.loads((out.get("text") or [""])[0])
        pictures = [str(sc.get("picture", "")).strip().replace("|", "/").replace("\n", " ") for sc in data["scenes"]]
        if len(pictures) < len(rows):
            raise RuntimeError(f"The writer wrote {len(pictures)} shots for {len(rows)}: press the button again.")
        JOB["shotlist"] = SHOTLIST_HELP + "\n".join(
            f"{fmt_time(start)} | {kind} | {photo} | {pictures[k] or scene}"
            for k, (start, end, kind, photo, scene) in enumerate(rows))
        _finish("write", None, f"✅ {len(rows)} shots written in {fmt_secs(time.time() - t0)}"
                               + (f": {data.get('title')}" if data.get("title") else "")
                               + ". Read them, change anything, then press 🎬 Make the music video.")
    except Exception as exc:
        _finish("write", None, f"❌ {str(exc)[:1500]}")

def start_job(kind, target):
    def start(*args):
        ok = _start(kind, target, *args)
        return "⏳ Started." if ok else "A job is already running. Wait for it or press Stop."
    return start

def poll(seen):
    """Every 2 s: the status line, and a finished video / shot list once (the page never waits on a long request)."""
    seen = seen or 0
    video = shotlist = files = gr.update()
    if JOB["version"] != seen and not JOB["running"]:
        seen = JOB["version"]
        text = JOB.pop("shotlist", None)
        if text:
            shotlist = text
        if JOB["kind"] == "mv" and JOB["video"]:
            video = JOB["video"]
        files = recent_files()
    elif JOB["running"] and JOB.get("shotlist"):
        shotlist = JOB.pop("shotlist")                # the analysis inside 🎬 Make shows its shot list right away
    return (JOB["status"], video, shotlist, files, seen)

# ---------------------------------------------------------------- the page
BADGES_HTML = """<a href="https://www.youtube.com/@thebuildai?sub_confirmation=1" target="_blank"><img alt="YouTube" src="https://img.shields.io/badge/YouTube-SUBSCRIBE-red?style=for-the-badge&logo=youtube&logoColor=white"></a>
  <a href="https://www.instagram.com/thebuildai/" target="_blank"><img alt="Instagram" src="https://img.shields.io/badge/Instagram-FOLLOW-E4405F?style=for-the-badge&logo=instagram&logoColor=white"></a>
  <a href="https://www.tiktok.com/@the.build.ai" target="_blank"><img alt="TikTok" src="https://img.shields.io/badge/TikTok-FOLLOW-000000?style=for-the-badge&logo=tiktok&logoColor=white"></a>
  <a href="https://github.com/cafermutluozkan/free-ai-notebooks" target="_blank"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-free--ai--notebooks-181717?style=for-the-badge&logo=github&logoColor=white"></a>"""

HEADER_HTML = """<div style="text-align:center;padding:22px 16px;background:linear-gradient(135deg,#0f0c29 0%,#302b63 50%,#24243e 100%);
border-radius:14px;margin:4px 0 8px 0;box-shadow:0 8px 24px rgba(0,0,0,.25)">
  <div style="color:#fff;font-size:2em;font-weight:700;margin:0 0 4px 0">🎬 Ultra Fast H3 Music Video Studio</div>
  <div style="color:#c0c0ff;font-size:1.05em;margin:0 0 6px 0">by <b>TheBuildAI</b> · free on Kaggle 2× T4</div>
  <div style="color:#aaa;font-size:.9em;margin:0 0 12px 0">song → lip-synced singing + story shots, cut on the beat · Demucs · Whisper · an AI director · Powered by MiniMax H3</div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center">""" + BADGES_HTML + """</div>
</div>"""

FOOTER_HTML = """<div style="text-align:center;padding:18px 12px;margin-top:10px;border-top:1px solid rgba(128,128,128,.3)">
  <div style="font-size:1.15em;font-weight:600;margin-bottom:4px">🎉 Enjoying the studio?</div>
  <div style="opacity:.8;margin-bottom:12px">Subscribe to <b>TheBuildAI</b> for more free AI notebooks, and upvote the notebook on Kaggle!</div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-bottom:10px">""" + BADGES_HTML + """</div>
  <div style="opacity:.65;font-size:.85em">🎬 Ultra Fast H3 Music Video · built by <a href="https://www.thebuildai.tech/" target="_blank"><b>TheBuildAI</b></a> ·
  <b>Powered by MiniMax H3</b> · vocals by Demucs · transcripts by Whisper · label AI videos as AI-generated</div>
</div>"""

HELP_MD = f"""
### How it works
1. **The song** (up to {LIPSYNC_MAX_SECONDS} s) and **a photo of the singer** (up to 3: other angles or places of the
   same singer). Optional: story photos for the B-roll, and the lyrics.
2. **🔍 Analyze the song** (about a minute, on the CPU):
   - **Demucs** splits the vocals from the music. The clean vocals drive the lips (instruments would confuse them);
     the full song plays under the finished video.
   - **Whisper** writes down the sung words with their times (it skips the silent parts, so it does not invent words
     in the intro).
   - **librosa** finds the beats; the loudness of the vocals shows where the singing is.
   - The song is cut into **shots of {MV_SHOT_MIN:.0f}-{MV_SHOT_MAX:.1f} s**: every cut lands on a beat, a breath or the
     start of a sung line, never inside a word. Shots with singing become **A-roll** (lip sync), the intro, the
     breaks and the outro become **B-roll** (story shots). *Balanced* also turns every 3rd singing shot into a story shot.
3. **The shot list** is yours: change the type (A / B), the photo (1-3, b1-b3, or - for none) or the scene of any shot.
   The **world** box is added to every shot. **✍️ Write the scenes with AI** lets Qwen3-4B direct every shot from the
   lyrics and the world (downloaded once, 8 GB).
4. **🎬 Make the music video.** Then, if one shot is not right, **🔁 Remake this shot** makes only that one again
   with a new seed and joins the video again.

### Tips
- A singing photo with the **mouth visible** (microphone below the chin) gives the best lip sync.
- Photos 2 and 3 of the **same singer** in other places make the video feel edited.
- 480p is the tested sweet spot; 720p shots are shorter, so long singing shots are made in parts.
- The first video of a session also prepares the engine (about 3 extra minutes).
- *Story shots move with the music* anchors the music (without the vocals) on story shots; it is an experiment.

### Use responsibly
Use songs you own or may use. **Only animate your own face or people who gave you their consent.**
Label AI videos as AI-generated. Follow the MiniMax H3 license: it is **not valid in the EU, the UK, South Korea and
the USA** (model and outputs). **Powered by MiniMax H3.** Vocals: Demucs (MIT). Transcripts: faster-whisper (MIT).
"""

# ---------------------------------------------------------------- warm-up: the engine is ready before the link opens
# A tiny 2-step clip loads the text encoder, prepares the engine's weights on both GPUs, runs its self-check and every
# kernel once, so your first video is as fast as the next ones.
if WARM_UP:
    print("Warming up: loading the models and preparing the engine on both GPUs (about 3-4 minutes, once per session)...")
    t_warm = time.time()
    warm_graph = build_graph(build_prompt("A calm sea at sunset, slow waves.", "Gentle waves and a light breeze."),
                             512, 288, 22, 2, 0, prefix="ultra_fast_h3_warmup/clip")
    try:
        warm_path, _ = run_graph(warm_graph, "Warm-up")
    except Exception as exc:
        stop_all()
        engine_lines = "\n".join(l for l in log_since(0).splitlines() if "[TBA engine]" in l or "[TheBuildAI]" in l)
        raise RuntimeError(f"The warm-up failed: {exc}\n\nEngine log (please send this):\n{engine_lines}\n\n"
                           "End of the ComfyUI log:\n" + log_tail(25))
    shutil.rmtree(GEN_DIR / "ultra_fast_h3_warmup", ignore_errors=True)
    for line in log_since(0).splitlines():
        if any(k in line for k in ("[TBA engine] weights ready", "[TBA engine] self-check", "[TBA engine] using", "[TBA engine] pipelined exchange test",
                                     "[TBA engine] GPU memory ran out")):
            print(" ", line.split("[TBA engine]")[-1].strip())
    STATE["ready"] = True
    JOB["status"] = "Ready."
    print(f"OK warm-up done in {fmt_secs(time.time() - t_warm)}")

res_names, step_names, att_names = list(RESOLUTIONS), list(STEP_CHOICES), list(ATTENTION_CHOICES)

if UI_MODE == "gradio":
    with gr.Blocks(title="Ultra Fast H3 Music Video", theme=gr.themes.Soft()) as demo:
        gr.HTML(HEADER_HTML)
        seen = gr.State(0)
        with gr.Tabs():
            with gr.Tab("🎬 Music Video"):
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Row():
                            song = gr.Audio(type="filepath", sources=["upload"], label="🎵 The song (up to %d s)" % LIPSYNC_MAX_SECONDS)
                            lyrics = gr.Textbox(label="📝 Lyrics (optional: used only if the transcript hears nothing)", lines=5)
                        gr.Markdown("**🎤 The singer** (photo 1 is used most; 2 and 3 are other angles or places of the same singer)")
                        with gr.Row():
                            p1 = gr.Image(type="filepath", sources=["upload"], label="Singer photo 1")
                            p2 = gr.Image(type="filepath", sources=["upload"], label="Singer photo 2 (optional)")
                            p3 = gr.Image(type="filepath", sources=["upload"], label="Singer photo 3 (optional)")
                        with gr.Accordion("🎞️ Story photos for the B-roll (optional: places, the singer walking, details)", open=False):
                            with gr.Row():
                                b1 = gr.Image(type="filepath", sources=["upload"], label="Story photo b1")
                                b2 = gr.Image(type="filepath", sources=["upload"], label="Story photo b2")
                                b3 = gr.Image(type="filepath", sources=["upload"], label="Story photo b3")
                        world = gr.Textbox(label="🌍 World and style of the whole video (added to every shot)", lines=2,
                                           value=DEFAULT_WORLD)
                        with gr.Row():
                            mix = gr.Radio(list(MIXES), value=list(MIXES)[1], label="🎭 Singing and story shots")
                            language = gr.Dropdown(list(LANGUAGES), value="English", label="🗣️ Language of the song")
                        analyze_btn = gr.Button("🔍 1. Analyze the song (vocals, beats, shots)", variant="secondary")
                        shotlist = gr.Textbox(label="🎬 Shot list (edit anything: type A/B, photo, scene)", lines=14,
                                              placeholder="Press 🔍 Analyze the song: the shots appear here.")
                        with gr.Row():
                            write_btn = gr.Button("✍️ 2. Write the scenes with AI (optional)")
                            music_guide = gr.Checkbox(value=False, label="🧪 Story shots move with the music (experimental)")
                    with gr.Column(scale=4):
                        steps = gr.Radio(step_names, value=step_names[0], label="🚀 Steps",
                                         info="4 steps draw more detail and take about twice as long")
                        res = gr.Dropdown(res_names, value=res_names[0], label="📐 Resolution")
                        aspect = gr.Dropdown(ASPECTS, value=ASPECTS[0], label="Aspect ratio (use the photos' shape)")
                        estimate = gr.Markdown(mv_estimate("", res_names[0], ASPECTS[0], step_names[0], att_names[0]))
                        seed = gr.Number(value=-1, precision=0, label="🎲 Seed (-1 = random)")
                        attention = gr.Radio(att_names, value=att_names[0], label="⚡ Attention",
                                             info="Fast: Comfy Kitchen INT8 attention on the T4's tensor cores. Exact: FP16, slower.")
                        with gr.Row():
                            go_btn = gr.Button("🎬 3. Make the music video", variant="primary", size="lg")
                            stop_btn = gr.Button("⏹ Stop")
                        with gr.Row():
                            remake_no = gr.Number(value=1, precision=0, label="Shot number", scale=1)
                            remake_btn = gr.Button("🔁 Remake this shot (new seed)", scale=2)
                with gr.Row():
                    with gr.Column(scale=6):
                        out_video = gr.Video(label="Music video", interactive=False)
                    with gr.Column(scale=4):
                        status = gr.Textbox(label="Status", interactive=False, lines=9)
                        files = gr.File(label="Your videos (newest first) · download them before the session ends",
                                        file_count="multiple", interactive=False, value=recent_files())
                est_inputs = [shotlist, res, aspect, steps, attention]
                for comp in est_inputs:
                    comp.change(mv_estimate, est_inputs, estimate)
                analyze_btn.click(start_job("analyze", analyze_worker), [song, lyrics, language, mix, p1, p2, p3, b1, b2, b3],
                                  status)
                write_btn.click(start_job("write", write_worker), [shotlist, world, seed], status)
                go_btn.click(start_job("mv", mv_worker), [song, lyrics, language, mix, p1, p2, p3, b1, b2, b3, world, shotlist,
                                                          music_guide, res, aspect, steps, seed, attention], status)
                remake_btn.click(start_job("mv", remake_worker), [remake_no, shotlist, world], status)
                stop_btn.click(stop_job, None, status)
            with gr.Tab("❓ Help"):
                gr.Markdown(HELP_MD)
        gr.HTML(FOOTER_HTML)
        timer = gr.Timer(2.0)
        timer.tick(poll, [seen], [status, out_video, shotlist, files, seen])

    demo.queue(default_concurrency_limit=4)
    demo.launch(server_name="127.0.0.1", server_port=UI_PORT,
                share=False, inline=False, prevent_thread_lock=True, show_error=True, quiet=True,
                allowed_paths=[str(GEN_DIR)])

    time.sleep(2)
    try:
        ui_code = requests.get(UI_URL + "/config", timeout=15).status_code
        print(f"OK Gradio studio ready without authentication (HTTP {ui_code}).")
    except requests.RequestException as e:
        demo.close()
        stop_all()
        raise RuntimeError(f"Gradio studio failed to answer locally: {e}")

    # ---- Pinggy SSH tunnel (replaces Cloudflare Tunnel) ----
    if not shutil.which("ssh"):
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=True)
    tunnel_log = WORK_ROOT / "pinggy.log"
    pinggy_token = globals().get("PINGGY_TOKEN", "").strip()
    pinggy_host = globals().get("PINGGY_HOST", "free.pinggy.io").strip()
    pinggy_port = int(globals().get("PINGGY_PORT", 443))
    ssh_user = f"{pinggy_token}+http" if pinggy_token else "free"
    PUBLIC_URL, TUNNEL_WAITS = None, [0, 10, 20, 40, 60]
    for attempt, wait in enumerate(TUNNEL_WAITS, start=1):
        if wait:
            print(f"Pinggy could not get an address (attempt {attempt - 1} of {len(TUNNEL_WAITS)}); trying again in {wait} s...")
            time.sleep(wait)
        TUNNEL = subprocess.Popen(
            [
                "ssh",
                "-p", str(pinggy_port),
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
                "-o", "ExitOnForwardFailure=yes",
                "-R", f"0:127.0.0.1:{UI_PORT}",
                "-T",
                f"{ssh_user}@{pinggy_host}",
            ],
            stdout=open(tunnel_log, "w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        (WORK_ROOT / "tunnel.pid").write_text(str(TUNNEL.pid))
        t0 = time.time()
        while time.time() - t0 < 60 and not PUBLIC_URL and TUNNEL.poll() is None:
            time.sleep(2)
            raw_log = tunnel_log.read_text(errors="replace")
            clean_log = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw_log)
            found = re.findall(r"https://[\w.-]+\.pinggy\.(?:link|io|online)", clean_log)
            PUBLIC_URL = found[0] if found else None
        if PUBLIC_URL and TUNNEL.poll() is None:
            break
        PUBLIC_URL = None
        if TUNNEL.poll() is None:
            TUNNEL.terminate()
            try:
                TUNNEL.wait(timeout=10)
            except subprocess.TimeoutExpired:
                TUNNEL.kill()
    if not PUBLIC_URL:
        demo.close()
        stop_all()
        raise RuntimeError("Pinggy could not get a public address after several tries. Last log:\n"
                           + tunnel_log.read_text(errors="replace")[-600:])
    # Wait briefly until the new Pinggy URL answers.
    print("Waiting for the public link to come online...", end="", flush=True)
    link_ok, t0 = False, time.time()
    while time.time() - t0 < 120 and not link_ok:
        try:
            link_ok = requests.get(PUBLIC_URL, timeout=10, allow_redirects=False).status_code in (200, 302, 401, 403)
        except requests.RequestException:
            pass
        if not link_ok:
            print(".", end="", flush=True)
            time.sleep(5)
    print(" online." if link_ok else " not answering yet; it usually works a minute later.")

    # Save active tunnel metadata for Web UI / API status checks
    try:
        out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else WORK_ROOT
        (out_dir / "tunnel_url.txt").write_text(PUBLIC_URL + "\n", encoding="utf-8")
        (out_dir / "studio_status.json").write_text(json.dumps({
            "status": "online" if link_ok else "starting",
            "public_url": PUBLIC_URL,
            "auth_required": False,
            "run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive"),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2), encoding="utf-8")
    except Exception as _meta_err:
        print("Could not write tunnel metadata:", _meta_err)

    print(f"\nPUBLIC_URL={PUBLIC_URL}")
    tg_notify(f"🎬 H3 Music Video Studio đã sẵn sàng!\nTunnel URL: {PUBLIC_URL}\n(Không cần đăng nhập phiên)")
    display(HTML(f"""
    <div style="border:2px solid #e8a84b;border-left:10px solid #e8a84b;border-radius:12px;padding:18px 24px;margin:14px 0;
                background:rgba(232,168,75,.10);font-family:system-ui,'Segoe UI',sans-serif;">
      <div style="font-size:20px;font-weight:800;">Ultra Fast H3 Music Video Studio is ready</div>
      <div style="margin-top:8px;font-size:16px;"><a href="{PUBLIC_URL}" target="_blank"><b>Open the studio</b></a>
        <span style="opacity:.7">(no password required — paste this URL into your static Web UI)</span></div>
      <div style="margin-top:8px;">Tunnel URL: <code>{PUBLIC_URL}</code></div>
      <div style="margin-top:8px;opacity:.8;">When you are done, <b>download your videos</b> first, then stop this session.</div>
    </div>"""))

    print("Studio is open (no session auth). Stop this cell/session to shut it down.")
    try:
        while TUNNEL.poll() is None and (SERVER.poll() is None or JOB["running"]):   # a job restarts ComfyUI
            time.sleep(30)
        print("\nA process exited unexpectedly. End of the ComfyUI log:")
        print(log_tail(80))
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        try:
            demo.close()
        except Exception:
            pass
        stop_all()
        for old in ("server.pid", "tunnel.pid"):
            (WORK_ROOT / old).unlink(missing_ok=True)
        log_fp.flush()
        tg_notify("🛑 H3 Music Video Studio đã dừng. Link tunnel không còn hoạt động.")
        print("Stopped. The link no longer works. Videos are in:", GEN_DIR)
        print("To keep them, run the next cell (Step 6).")
