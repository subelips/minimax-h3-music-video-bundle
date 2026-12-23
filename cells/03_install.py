# Step 3 - Install: ComfyUI + pi-H3 nodes (pinned commits), the TheBuildAI engine, PyTorch CUDA 13, the studio page, the song analysis
import json
def sh(cmd, cwd=None):
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)

def checkout(folder, repo, commit):
    if not (folder / ".git").exists():
        folder.mkdir(parents=True, exist_ok=True)
        sh(["git", "init", "--quiet", folder])
    sh(["git", "-C", folder, "fetch", "--quiet", "--depth", "1", repo, commit])
    sh(["git", "-C", folder, "checkout", "--quiet", "--detach", commit])
    head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError(f"{folder.name}: commit mismatch {head} != {commit}")

checkout(COMFY_HOME, COMFYUI_REPO, COMFYUI_COMMIT)
for name, repo, commit in CUSTOM_NODES:
    checkout(COMFY_HOME / "custom_nodes" / name, repo, commit)
# TheBuildAI's own small add-on (written here, not downloaded). Everything is switched by environment variables, so a test
# without them runs plain ComfyUI.
#   TBA_H3_FP16=1   ComfyUI lists only BF16 / FP32 for H3 and the T4 ends up in FP32; this puts FP16 first.
#   TBA_H3_GUARD=1  after each residual add, clip values beyond FP16's range (ComfyUI does the same for Flux in FP16).
#   TBA_H3_DIAG=1   log the largest values and the first non-finite value in the residual stream.
# It also adds the node "TBA Audio Guard": reports non-finite audio samples and replaces them with silence.
# And "TBA Fast Save Video": the same H.264 MP4 as Save Video, encoded with the faster x264 preset "veryfast".
FP16_ADDON = """import logging, math, os
import torch
import comfy.supported_models
import comfy.ldm.minimax.model as h3

FP16, GUARD, DIAG = (os.environ.get(k) == "1" for k in ("TBA_H3_FP16", "TBA_H3_GUARD", "TBA_H3_DIAG"))
LIMIT = 65504.0
STATS = {}

if FP16:
    comfy.supported_models.MiniMaxH3.supported_inference_dtypes = [torch.float16, torch.bfloat16, torch.float32]
    logging.info("[TheBuildAI] MiniMax H3: FP16 compute enabled")

def _largest(t):
    v = t.abs().amax().item()
    return v if math.isfinite(v) else float("inf")

if FP16 and (GUARD or DIAG):
    _original_gate = h3._mod_gate

    def _mod_gate(x, gate, other, segments):
        if x.dtype != torch.float16:
            return _original_gate(x, gate, other, segments)
        st = STATS.setdefault(str(x.device), {"calls": 0, "x": 0.0, "out": 0.0, "first": None})
        st["calls"] += 1
        if DIAG:
            o = _largest(other)
            st["out"] = max(st["out"], o)
            if o == float("inf") and st["first"] is None:
                st["first"] = "call %d: attention/FFN output" % st["calls"]
        x = _original_gate(x, gate, other, segments)
        if DIAG:
            v = _largest(x)
            st["x"] = max(st["x"], v)
            if v == float("inf") and st["first"] is None:
                st["first"] = "call %d: residual stream after the add" % st["calls"]
            if st["calls"] % 100 == 0:   # 50 blocks x 2 adds = one step on this GPU
                logging.info("[TheBuildAI] fp16 check %s: after %d adds, largest residual %.0f, largest block output %.0f, "
                             "first non-finite: %s" % (x.device, st["calls"], st["x"], st["out"], st["first"] or "none"))
        if GUARD:
            torch.nan_to_num(x, nan=0.0, posinf=LIMIT, neginf=-LIMIT, out=x)
        return x

    h3._mod_gate = _mod_gate
    logging.info("[TheBuildAI] residual stream: %s" % ", ".join(n for n, on in (("overflow guard", GUARD), ("overflow detector", DIAG)) if on))

class TBAAudioGuard:
    CATEGORY = "TheBuildAI"
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",)}}

    def run(self, audio):
        w = audio["waveform"]
        bad = int((~torch.isfinite(w)).sum())
        finite = torch.nan_to_num(w.float(), nan=0.0, posinf=0.0, neginf=0.0)
        logging.info("[TheBuildAI] audio: %d of %d samples non-finite, largest finite %.3f" % (bad, w.numel(), float(finite.abs().max())))
        return ({**audio, "waveform": finite.clamp(-1.0, 1.0)},)

class TBAFastSaveVideo:
    # Saves an MP4 like ComfyUI's Save Video (H.264, same quality setting CRF 18) with the x264 preset "veryfast"
    # instead of the default "medium": several times faster on Kaggle's CPUs, the file is a little larger.
    CATEGORY = "TheBuildAI"
    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",), "filename_prefix": ("STRING", {"default": "video/ComfyUI"}),
                             "preset": (["veryfast", "faster", "fast", "medium"], {"default": "veryfast"})}}

    def run(self, video, filename_prefix, preset):
        import time, folder_paths
        from comfy_api.latest import Types
        t0 = time.time()
        w, h = video.get_dimensions()
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), w, h)
        file = "%s_%05d_.mp4" % (name, counter)
        video.save_to(os.path.join(folder, file), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, crf=18, preset=preset)
        logging.info("[TheBuildAI] video saved in %.1f s (x264 %s)" % (time.time() - t0, preset))
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}], "animated": (True,)}}

NODE_CLASS_MAPPINGS = {"TBA Audio Guard": TBAAudioGuard, "TBA Fast Save Video": TBAFastSaveVideo}
"""
engine_dir = COMFY_HOME / "custom_nodes" / "thebuildai_h3_engine"
engine_dir.mkdir(parents=True, exist_ok=True)
(engine_dir / "__init__.py").write_text(ENGINE_SOURCE)   # Step 3a
addon = COMFY_HOME / "custom_nodes" / "thebuildai_h3_fp16"
addon.mkdir(parents=True, exist_ok=True)
(addon / "__init__.py").write_text(FP16_ADDON)
# The story mode scene writer (its model is downloaded the first time it is used, see Step 1)
WRITER_ADDON = r'''# TheBuildAI story writer for ComfyUI: turns one story idea into consecutive MiniMax H3 scene prompts.
# Model: Qwen3-4B-Instruct-2507 (Apache-2.0), downloaded once at a pinned revision and checked with SHA256.
# The node runs the model in a separate Python process on GPU 1 (this same file, see the bottom). When that process ends,
# every byte of GPU memory it used is free again, so the video engine gets all of its memory back.
import gc, hashlib, json, logging, os, re, subprocess, sys, threading, time
from pathlib import Path

import torch

HERE = Path(__file__).parent
CONF = json.loads((HERE / "writer_config.json").read_text(encoding="utf-8"))

SYSTEM = """You write scene prompts for MiniMax H3, a model that makes short videos WITH sound from text.
The user gives a story idea. Split it into exactly {n} consecutive scenes of about {sec:.0f} seconds each that tell the
whole story: a clear beginning, a middle with the main event, and an ending. Each scene starts on the last frame of the
scene before, so the scenes must flow on continuously (same place or a natural continuation, no sudden jumps).

Answer with JSON only, no other text:
{{"title": "...",
  "style": "the visual style, the same for all scenes, e.g. 'Anime style, vibrant colors, soft cinematic lighting'",
  "characters": "one fixed description of every recurring character and of the place: looks, clothes, colors",
  "scenes": [{{"picture": "...", "sound": "...", "music": "..."}}]}}

Rules for every scene:
- "picture": 70-120 words in English, present tense. Begin with the style. Describe every character who appears with
  the SAME words as in "characters" (the video model does not remember earlier scenes). Then the action in 2-3 clear
  beats that fit {sec:.0f} seconds, and the camera (shot size and movement).
- {speech}
- "sound": every sound we hear (place, actions, creatures), one or two sentences in English.
- "music": the music of the scene in English, or "N/A".
- Nothing on screen as text, no real or famous people, nothing gory or sexual."""

SPEECH = {
    "none": "No spoken lines at all.",
    "default": ("At most 1-2 short spoken lines per scene, written inside the picture text exactly like: "
                "(S1) says: <d>[{lang}] the line</d>. Use S1, S2... for the same characters in every scene. "
                "Creatures that do not talk make sounds instead. Spoken lines are in {lang}; everything else in English."),
}


def log(msg):
    if __name__ == "__main__":
        print("PROGRESS " + msg, flush=True)       # the node reads these lines and logs them
    else:
        logging.info("[TheBuildAI] story writer: " + msg)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_files():
    """Downloads the pinned files once and checks the large ones with SHA256 (a marker file remembers the check)."""
    from huggingface_hub import hf_hub_download
    folder = Path(CONF["dir"])
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / (".verified_" + CONF["rev"])
    if marker.exists():
        return folder
    t0 = time.time()
    for name, digest in CONF["files"].items():
        if not (folder / name).exists():
            log(f"downloading {name} (once)...")
            hf_hub_download(CONF["repo"], name, revision=CONF["rev"], local_dir=str(folder))
    log("checking the files (SHA256)...")
    for name, digest in CONF["files"].items():
        if digest and sha256_of(folder / name) != digest:
            (folder / name).unlink()
            raise RuntimeError(f"story writer: {name} does not match its SHA256; it was deleted, press the button again")
    marker.write_text("ok")
    log(f"files ready in {time.time() - t0:.0f} s")
    return folder


def extract_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    depth, end = 0, None
    for i in range(start, len(text)) if start >= 0 else ():
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if start < 0 or end is None:
        raise ValueError("no JSON object in the answer")
    data = json.loads(text[start:end])
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes or not all(isinstance(s, dict) and s.get("picture") for s in scenes):
        raise ValueError("the answer has no scenes")
    return data


class TBAStoryWriter:
    CATEGORY = "TheBuildAI"
    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "idea": ("STRING", {"multiline": True, "default": ""}),
            "scenes": ("INT", {"default": 3, "min": 2, "max": 40}),
            "seconds": ("FLOAT", {"default": 14.4, "min": 3.0, "max": 20.0}),
            "language": ("STRING", {"default": "English"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
        }, "optional": {"brief": ("STRING", {"multiline": True, "default": ""})}}

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")      # always write again (a new idea, or the same idea once more)

    def run(self, idea, scenes, seconds, language, seed, brief=""):
        import comfy.model_management as mm
        if not idea.strip():
            raise ValueError("write a story idea first")
        folder = ensure_files()
        gpu = torch.cuda.device_count() - 1          # GPU 1: the GPU with more free memory
        gc.collect()
        for d in range(torch.cuda.device_count()):   # hand ComfyUI's cached (unused) GPU memory back to the driver
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(gpu)[0] / 2**30
        if free < 3.2:
            raise RuntimeError(f"story writer: only {free:.1f} GiB free on GPU {gpu}, it needs about 3.2 GiB")
        t0 = time.time()
        log(f"starting Qwen3-4B (4-bit) on GPU {gpu}, {free:.1f} GiB free...")
        job = json.dumps({"dir": str(folder), "idea": idea.strip(), "scenes": int(scenes), "seconds": float(seconds),
                          "language": language, "seed": int(seed), "brief": brief})
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), job], env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        result, tail = None, []
        reader = threading.Thread(target=self._read, args=(proc, tail), daemon=True)
        reader.start()
        while proc.poll() is None:
            if mm.processing_interrupted():          # the Stop button
                proc.kill()
                proc.wait()
                mm.throw_exception_if_processing_interrupted()
            time.sleep(0.5)
        reader.join(timeout=10)
        for line in tail:
            if line.startswith("RESULT "):
                result = json.loads(line[7:])
        if proc.returncode != 0 or result is None:
            msg = next((l[6:] for l in reversed(tail) if l.startswith("ERROR ")), None)
            raise RuntimeError("story writer: " + (msg or "the writer process failed:\n" + "\n".join(tail[-15:])))
        log(f"done: {len(result['scenes'])} scenes in {time.time() - t0:.0f} s, the writer process ended (GPU memory free)")
        return {"ui": {"text": [json.dumps(result, ensure_ascii=False)]}}

    @staticmethod
    def _read(proc, tail):
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("PROGRESS "):
                log(line[9:])
            elif line:
                tail.append(line)
                del tail[:-60]


NODE_CLASS_MAPPINGS = {"TBA Story Writer": TBAStoryWriter}


def write(job):
    """Runs in the writer process: loads the model, writes the scenes, returns the parsed JSON."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    dev = torch.device("cuda", 0)
    t0 = time.time()
    log("loading Qwen3-4B in 4-bit...")
    tok = AutoTokenizer.from_pretrained(job["dir"])
    model = AutoModelForCausalLM.from_pretrained(
        job["dir"], device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    log(f"loaded in {time.time() - t0:.0f} s")
    scenes, language = int(job["scenes"]), job["language"]
    speech = SPEECH["none"] if language.lower() in ("none", "no dialogue") else SPEECH["default"].format(lang=language)
    # a brief from the studio (the music video director) replaces the story prompt
    system = job.get("brief") or SYSTEM.format(n=scenes, sec=float(job["seconds"]), speech=speech)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": job["idea"]}]
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    last_err = None
    for attempt, temp in enumerate((0.7, 0.4)):
        log(f"writing {scenes} scenes" + (" (second try)" if attempt else "") + "...")
        torch.manual_seed(int(job["seed"]) + attempt)
        t1 = time.time()
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=(300 + 150 * scenes) if job.get("brief") else (400 + 260 * scenes), do_sample=True,
                                 temperature=temp, top_p=0.9, top_k=40, repetition_penalty=1.05,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        log(f"{out.shape[1] - ids.shape[1]} tokens in {time.time() - t1:.0f} s")
        try:
            data = extract_json(text)
            data["scenes"] = data["scenes"][:scenes]
            return data
        except Exception as e:
            last_err = e
            log(f"the answer was not valid JSON ({e})")
    raise RuntimeError(f"no usable answer ({last_err})")


if __name__ == "__main__":
    try:
        print("RESULT " + json.dumps(write(json.loads(sys.argv[1])), ensure_ascii=False), flush=True)
    except Exception as exc:
        print("ERROR " + f"{type(exc).__name__}: {exc}".replace("\n", " ")[:1200], flush=True)
        sys.exit(1)
'''
writer_dir = COMFY_HOME / "custom_nodes" / "thebuildai_story_writer"
writer_dir.mkdir(parents=True, exist_ok=True)
(writer_dir / "__init__.py").write_text(WRITER_ADDON)
(writer_dir / "writer_config.json").write_text(json.dumps({
    "repo": WRITER_REPO, "rev": WRITER_REV, "files": WRITER_FILES,
    "dir": str(COMFY_HOME / "models" / "LLM" / "qwen3-4b-instruct-2507")}))
sh([sys.executable, "-m", "pip", "install", "-q", "-r", COMFY_HOME / "requirements.txt"])
sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=1.5,<2.0", "requests", "psutil", "pillow",
    "nest_asyncio", "websocket-client", "fastapi", "uvicorn", "python-multipart", f"gradio=={GRADIO_VERSION}"])

def torch_info():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__ + '|' + str(torch.version.cuda))"],
                       capture_output=True, text=True, timeout=180)
    return tuple(r.stdout.strip().split("|")) if r.returncode == 0 and "|" in r.stdout else ("?", "?")

driver = int(subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).split(".")[0])
ver, cuda = torch_info()
print(f"Driver {driver} | torch {ver} (CUDA {cuda})")
if not cuda.startswith("13."):
    if driver < 580:
        print("WARNING: driver < 580, CUDA 13 not usable. The numbers will be slower than they could be.")
    else:
        from importlib.metadata import version as pkg_version
        kitchen = pkg_version("comfy-kitchen")      # the version ComfyUI's requirements chose; keep exactly this one
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"], capture_output=True)
        sh([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--index-url",
            "https://download.pytorch.org/whl/cu130", "torch==2.11.0", "torchvision", "torchaudio"])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", "--no-cache-dir",
                        f"comfy-kitchen=={kitchen}"], capture_output=True)
        ver, cuda = torch_info()
# the scene writer: Qwen3 needs transformers 4.51+, 4-bit weights need bitsandbytes (installed after torch)
sh([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.3", "accelerate>=1.0",
    f"bitsandbytes=={BITSANDBYTES_VERSION}"])
# the song analysis: librosa (beats), faster-whisper (the sung words), Demucs (the vocals)
sh([sys.executable, "-m", "pip", "install", "-q", "librosa", "soundfile", f"faster-whisper=={FASTER_WHISPER_VERSION}",
    f"demucs=={DEMUCS_VERSION}"])
r = subprocess.run([sys.executable, "-c", "import librosa, faster_whisper, demucs.hf, demucs.apply"],
                   capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    raise RuntimeError("the song analysis tools do not import:\n" + r.stderr[-1500:])
# The transcript maker: faster-whisper on the CPU (word timestamps), in its own process.
WHISPER_SCRIPT = WORK_ROOT / "tba_whisper.py"
WHISPER_SCRIPT.write_text(r'''# TheBuildAI transcript maker: audio -> words with their times, faster-whisper (MIT) on the CPU.
import json, os, sys, time


def read_wav16k(path):
    """A 16 kHz mono 16-bit WAV (the studio makes it with ffmpeg) -> float32 samples. Read here instead of by
    faster-whisper's own decoder, which passes an argument newer PyAV versions no longer accept."""
    import wave
    import numpy as np
    with wave.open(path, "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("expected 16 kHz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def main(job):
    from faster_whisper import WhisperModel
    t0 = time.time()
    print("PROGRESS loading Whisper...", flush=True)
    model = WhisperModel(job["dir"], device="cpu", compute_type="int8", cpu_threads=int(job.get("threads") or 0))
    print("PROGRESS listening...", flush=True)
    # clips: listen only inside these [start, end, start, end...] seconds (the sung parts of a separated vocal track;
    # in the silence between them Whisper would invent words). vad: Whisper's own voice detector instead.
    extra = {"clip_timestamps": job["clips"]} if job.get("clips") else {"vad_filter": bool(job.get("vad"))}
    segments, info = model.transcribe(read_wav16k(job["audio"]), language=job.get("language") or None, word_timestamps=True,
                                      beam_size=5, condition_on_previous_text=False, **extra)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            if w.word.strip():
                words.append([round(float(w.start), 3), round(float(w.end), 3), w.word.strip()])
        print("PROGRESS heard %.0f s" % seg.end, flush=True)
    return {"language": info.language, "words": words, "time": time.time() - t0}


if __name__ == "__main__":
    try:
        print("RESULT " + json.dumps(main(json.loads(sys.argv[1])), ensure_ascii=False), flush=True)
    except Exception as exc:
        print("ERROR " + ("%s: %s" % (type(exc).__name__, exc)).replace("\n", " ")[:1200], flush=True)
        sys.exit(1)
''', encoding="utf-8")
# The vocal splitter: Demucs (htdemucs, MIT) on the CPU, in its own process: song -> vocals + music (everything else).
# The vocals drive the lips (a clean voice, no instruments), the transcript listens to them; the full song plays at the end.
SEPARATE_SCRIPT = WORK_ROOT / "tba_separate.py"
SEPARATE_SCRIPT.write_text(r'''# TheBuildAI vocal splitter: Demucs htdemucs (MIT), safetensors weights from a pinned folder, on the CPU.
import json, sys, time, wave


def read_wav(path):
    import numpy as np
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected a 16-bit WAV")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return x.reshape(-1, w.getnchannels()).T, w.getframerate()


def write_wav(path, x, sr):
    import numpy as np
    x = np.clip(x.T, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767.0).astype(np.int16).tobytes())


def main(job):
    import os
    import torch
    import yaml
    from demucs.apply import BagOfModels, apply_model
    from demucs.hf import load_safetensors_model
    t0 = time.time()
    if job.get("threads"):
        torch.set_num_threads(int(job["threads"]))
    print("PROGRESS loading Demucs...", flush=True)
    with open(os.path.join(job["dir"], "htdemucs.yaml")) as f:
        bag = yaml.safe_load(f)
    models = [load_safetensors_model(os.path.join(job["dir"], sig + ".safetensors")) for sig in bag["models"]]
    model = BagOfModels(models, bag.get("weights"), bag.get("segment"))
    model.eval()
    x, sr = read_wav(job["audio"])
    if sr != model.samplerate or x.shape[0] != model.audio_channels:
        raise ValueError("expected %d Hz, %d channels" % (model.samplerate, model.audio_channels))
    wav = torch.from_numpy(x)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    print("PROGRESS splitting the vocals from the music (%.0f s of audio)..." % (x.shape[1] / sr), flush=True)
    with torch.inference_mode():
        out = apply_model(model, ((wav - mean) / std)[None], device=job.get("device", "cpu"), shifts=1, split=True, overlap=0.25,
                          progress=False, num_workers=0)[0]
    out = out * std + mean
    vocals = out[model.sources.index("vocals")]
    music = out.sum(0) - vocals
    write_wav(job["vocals"], vocals.numpy(), sr)
    write_wav(job["music"], music.numpy(), sr)
    return {"time": time.time() - t0, "sources": list(model.sources)}


if __name__ == "__main__":
    try:
        print("RESULT " + json.dumps(main(json.loads(sys.argv[1]))), flush=True)
    except Exception as exc:
        print("ERROR " + ("%s: %s" % (type(exc).__name__, exc)).replace("\n", " ")[:1200], flush=True)
        sys.exit(1)
''')
subprocess.run([sys.executable, "-m", "pip", "cache", "purge"], capture_output=True)
TORCH_INFO = f"torch {ver} (CUDA {cuda})"
print("Using", TORCH_INFO)