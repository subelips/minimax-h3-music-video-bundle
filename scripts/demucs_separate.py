# TheBuildAI vocal splitter: Demucs htdemucs (MIT), safetensors weights from a pinned folder, on the CPU.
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
