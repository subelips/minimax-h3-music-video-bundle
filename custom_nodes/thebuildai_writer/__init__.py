# TheBuildAI story writer for ComfyUI: turns one story idea into consecutive MiniMax H3 scene prompts.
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
