# Step 1 - Settings. You normally do not need to change anything here.
# Every source is pinned to one commit / revision / version, and every downloaded file is checked with SHA256.
import os
# Kaggle's "Save & Run All" executes the notebook in Batch mode.
# Default: skip heavy cells when there is no active request so GPU quota is not wasted.
# On-demand request: set RUN_ON_DEMAND=1 (or toggle True when triggered via API/Actions) to execute in Batch mode.
KAGGLE_SAVE_RUN = os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch"
RUN_ON_DEMAND = os.environ.get("RUN_ON_DEMAND", "0").strip().lower() in ("1", "true", "yes")
if KAGGLE_SAVE_RUN and not RUN_ON_DEMAND:
    get_ipython().input_transformers_cleanup.append(lambda lines: ["pass\n"])
    print("Kaggle Save & Run All: idle (no active request). Set RUN_ON_DEMAND=1 to run the studio.")
elif KAGGLE_SAVE_RUN and RUN_ON_DEMAND:
    print("Kaggle Save & Run All: on-demand request detected (RUN_ON_DEMAND=1). Starting studio...")

# Optional Telegram Bot notifications & video delivery (NEVER hardcode tokens in git).
# Configure via environment variables or Kaggle Secrets: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
def _get_secret(name, default=""):
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception:
        return default

TELEGRAM_BOT_TOKEN = _get_secret("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = _get_secret("TELEGRAM_CHAT_ID")
UI_MODE = os.environ.get("UI_MODE", "fastapi").strip().lower()   # "fastapi" (default) or "gradio"
COMFYUI_REPO, COMFYUI_COMMIT = "https://github.com/comfy-org/ComfyUI.git", "a277b5bf213e8a44fa34817b7770b54f86ef4cea"   # v0.46.0
CUSTOM_NODES = [   # (folder, repo, commit)
    ("ComfyUI-piFlow", "https://github.com/Lakonik/ComfyUI-piFlow.git", "4355cc47944e3dbfb175d5f4be3f5af0cfdc08f1"),   # Apache-2.0
]
GRADIO_VERSION = "5.50.0"
# Pinggy SSH tunnel settings (no binary download needed; uses built-in ssh client)
PINGGY_HOST = os.environ.get("PINGGY_HOST", "free.pinggy.io").strip()
PINGGY_PORT = int(os.environ.get("PINGGY_PORT", "443"))
PINGGY_TOKEN = _get_secret("PINGGY_TOKEN")   # optional: set in Kaggle Secrets/env for longer/persistent tunnel

COMFY_REPO_REV = "4b53a35191437de05370da548e59aeabe2a5a09a"   # Comfy-Org/MiniMax-H3
PIH3_REV = "4a864589b0fac3d14768f932c930c4dcf1a17b56"         # Lakonik/pi-H3
DIT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
ADAPTERS = {2: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors",    # fastest
            4: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors"}    # more detail
DOWNLOAD_4STEP = True          # False saves 2 GB of download if you only want 2 steps
FILES = [   # (repo, revision, path in repo, models/ subfolder, size, SHA256)
    ("Comfy-Org/MiniMax-H3", COMFY_REPO_REV, "diffusion_models/" + DIT, "diffusion_models", 20970379616,
     "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
    ("Comfy-Org/MiniMax-H3", COMFY_REPO_REV, "text_encoders/" + TEXT_ENCODER, "text_encoders", 15687142551,
     "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
    ("Comfy-Org/MiniMax-H3", COMFY_REPO_REV, "vae/" + VIDEO_VAE, "vae", 2811065184,
     "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"),
    ("Comfy-Org/MiniMax-H3", COMFY_REPO_REV, "vae/" + AUDIO_VAE, "vae", 605254808,
     "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    ("Lakonik/pi-H3", PIH3_REV, ADAPTERS[2], "loras", 2192176240,
     "ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739"),
] + ([("Lakonik/pi-H3", PIH3_REV, ADAPTERS[4], "loras", 2192176240,
       "a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d")] if DOWNLOAD_4STEP else [])

# pi-H3 sampler settings from the pi-H3 authors (docs/piH3.md of ComfyUI-piFlow)
MAX_RAW_T = {2: 0.93, 4: 0.96}
FINAL_STEP_SIZE_SCALE = 0.6
GPU0_HEADS = 26                # TheBuildAI engine: attention heads (of 56) on GPU 0
GPU0_FFN = 0                   # FFN units (of 56) on GPU 0, 0 = same as the heads (30/22 ran out of memory on GPU 0)
                               # (if GPU 0 runs out of memory, the engine goes back to 26 heads / 26 FFN units by itself)
PORT, UI_PORT = 8188, 7860     # ComfyUI (private) and the studio page (behind the password)
WARM_UP = True                 # prepare the engine before the link opens, so the first video is not slower
DEBUG_DETAILS = False          # True: the status also shows the engine's detailed timings (the 🔍 lines)

# Story mode scene writer: Qwen3-4B-Instruct-2507 (Apache-2.0), loaded in 4-bit on GPU 1 only while it writes.
# It is downloaded (8 GB) the first time you press "Write the scenes", not before.
WRITER_REPO, WRITER_REV = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
WRITER_FILES = {   # path in repo: SHA256 (None = small file, pinned by the revision)
    "config.json": None, "generation_config.json": None, "merges.txt": None, "vocab.json": None,
    "tokenizer_config.json": None, "model.safetensors.index.json": None,
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
}
BITSANDBYTES_VERSION = "0.50.0"   # 4-bit weights; CUDA 13 builds include the T4 (sm75)

# ---- Music video (this notebook) ----
# Singing shots (A-roll) anchor the separated vocals on H3's soundtrack (ComfyUI's MiniMaxH3AddGuide), with the same FL2VA
# model, so pi-H3's 2 / 4 steps and the two-GPU engine work unchanged. The full song plays under the finished video.
LIPSYNC_MAX_SECONDS = 90       # longest song used (the rest is cut); 60 s makes about 10 shots
LIPSYNC_TOKEN_LIMIT = 42000    # rows per shot, a little under MAX_TOKENS of the video notebook (the voice adds 3.3 rows per frame)
MV_SHOT_MIN, MV_SHOT_MAX = 3.0, 8.5   # seconds per shot; every cut lands on a beat, a pause in the singing or a vocal entry
MV_SHOT_TARGET = 6.0                  # the preferred length inside that range

# Vocal splitter: Demucs htdemucs (MIT), safetensors weights pinned and checked with SHA256, run on the CPU.
DEMUCS_VERSION = "4.1.0"
DEMUCS_REPO, DEMUCS_REV = "adefossez/HTDemucs", "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
DEMUCS_FILES = {"htdemucs.yaml": None,
                "955717e8.safetensors": "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"}

# Transcript of the vocals: faster-whisper (MIT) on the CPU, with voice activity detection (no words invented in silence).
WHISPER_REPO, WHISPER_REV = "Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120"   # MIT, 461 MB
WHISPER_FILES = {"config.json": None, "tokenizer.json": None, "vocabulary.txt": None,
                 "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"}
FASTER_WHISPER_VERSION = "1.2.1"
