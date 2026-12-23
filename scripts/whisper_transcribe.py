# TheBuildAI transcript maker: audio -> words with their times, faster-whisper (MIT) on the CPU.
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
