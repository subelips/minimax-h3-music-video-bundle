import logging, math, os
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
