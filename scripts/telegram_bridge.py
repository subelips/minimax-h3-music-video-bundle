#!/usr/bin/env python3
"""Telegram Bot remote controller for Kaggle MiniMax H3 FastAPI Studio.

Allows turning the Kaggle GPU backend ON and OFF directly from Telegram
without keeping a paid server running (works standalone 24/7 or with --once
inside GitHub Actions cron).

Required environment variables (NEVER hardcode secrets in git):
  TELEGRAM_BOT_TOKEN
  TELEGRAM_CHAT_ID
Optional:
  KAGGLE_API_TOKEN   (required for /on, /off, /status)
  KAGGLE_SLUG        (default: dangminhphuc/ultra-fast-minimax-h3-music-video)
  NOTEBOOK_PATH      (default: ultra-fast-minimax-h3-music-video-free-ai-music-kaggle-t4x2.ipynb)
  UI_MODE            (default: fastapi)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
ALLOWED_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
KAGGLE_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "").strip()
KAGGLE_SLUG = os.environ.get("KAGGLE_SLUG", "dangminhphuc/ultra-fast-minimax-h3-music-video").strip()
NOTEBOOK_PATH = Path(
    os.environ.get(
        "NOTEBOOK_PATH",
        "ultra-fast-minimax-h3-music-video-free-ai-music-kaggle-t4x2.ipynb",
    )
)
UI_MODE = os.environ.get("UI_MODE", "fastapi").strip().lower()
STATE_FILE = Path(os.environ.get("BRIDGE_STATE_FILE", ".tg_bridge_state.json"))

WEB_UI_URL = os.environ.get("WEB_UI_URL", "https://subelips.github.io/minimax-h3-music-video-bundle/").strip()

MENU_MARKUP = {
    "inline_keyboard": [
        [
            {"text": "🚀 Bật Studio (Kaggle)", "callback_data": "on"},
            {"text": "🛑 Tắt Studio", "callback_data": "off"},
        ],
        [
            {"text": "🌐 Mở Web UI", "url": WEB_UI_URL},
            {"text": "📊 Trạng thái", "callback_data": "status"},
        ],
        [
            {"text": "❓ Hướng dẫn", "callback_data": "help"},
        ],
    ]
}

# Persistent menu pinned at the bottom of the Telegram chat screen
REPLY_KEYBOARD_MARKUP = {
    "keyboard": [
        [{"text": "🚀 Bật Studio"}, {"text": "🛑 Tắt Studio"}],
        [{"text": "📊 Trạng thái"}, {"text": "🌐 Mở Web UI"}],
        [{"text": "❓ Hướng dẫn"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
    "input_field_placeholder": "Chọn thao tác điều khiển Studio...",
}

BUTTON_ACTIONS = {
    "🚀 bật studio": "on",
    "🛑 tắt studio": "off",
    "📊 trạng thái": "status",
    "🌐 mở web ui": "webui",
    "❓ hướng dẫn": "help",
}

BOT_COMMANDS = [
    {"command": "on", "description": "Bật Kaggle GPU & mở FastAPI Studio"},
    {"command": "off", "description": "Tắt Studio & đẩy bản idle"},
    {"command": "status", "description": "Kiểm tra trạng thái Kaggle kernel"},
    {"command": "url", "description": "Lấy link Web UI"},
    {"command": "menu", "description": "Hiện lại menu điều khiển"},
    {"command": "help", "description": "Hướng dẫn sử dụng"},
]


def tg_call(method, data=None, timeout=30):
    url = f"https://api.telegram.org/bot{TG_TOKEN}/{method}"
    payload = None
    headers = {}
    if data is not None:
        payload = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST" if payload else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tg_send(text, with_menu=False):
    body = {"chat_id": ALLOWED_CHAT, "text": text}
    if with_menu:
        body["reply_markup"] = MENU_MARKUP
    try:
        tg_call("sendMessage", body, timeout=20)
    except Exception as exc:
        print(f"[tg_send error] {exc}", file=sys.stderr, flush=True)


def kaggle_get(path):
    req = urllib.request.Request(
        f"https://www.kaggle.com/api/v1/{path}",
        headers={"Authorization": f"Bearer {KAGGLE_TOKEN}"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def kaggle_push(run_on_demand: bool):
    if not KAGGLE_TOKEN:
        raise RuntimeError("Thiếu biến môi trường KAGGLE_API_TOKEN.")
    if not NOTEBOOK_PATH.exists():
        raise RuntimeError(f"Không tìm thấy notebook: {NOTEBOOK_PATH}")

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell_lines = nb["cells"][2]["source"]
    updated = []
    for line in cell_lines:
        if line.startswith("RUN_ON_DEMAND ="):
            updated.append(f"RUN_ON_DEMAND = {run_on_demand}\n")
        elif line.startswith("UI_MODE ="):
            updated.append(f'UI_MODE = "{UI_MODE}"\n')
        else:
            updated.append(line)
    nb["cells"][2]["source"] = updated

    if TG_TOKEN and ALLOWED_CHAT and run_on_demand:
        nb["cells"][2]["source"].extend([
            f"\nif not TELEGRAM_BOT_TOKEN: TELEGRAM_BOT_TOKEN = {json.dumps(TG_TOKEN)}\n",
            f"if not TELEGRAM_CHAT_ID: TELEGRAM_CHAT_ID = {json.dumps(ALLOWED_CHAT)}\n",
        ])

    meta = nb.setdefault("metadata", {})
    kmeta = meta.get("kaggle", {}) if isinstance(meta.get("kaggle"), dict) else {}
    kmeta.pop("dockerImageVersionId", None)
    kmeta["accelerator"] = "nvidiaTeslaT4"
    kmeta["isGpuEnabled"] = True
    kmeta["isInternetEnabled"] = True
    meta["kaggle"] = kmeta

    payload = {
        "slug": KAGGLE_SLUG,
        "newTitle": "Ultra Fast MiniMax H3 Music Video",
        "text": json.dumps(nb),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": False,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": "NvidiaTeslaT4",
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
    }
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {KAGGLE_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def register_commands():
    try:
        tg_call("setMyCommands", {"commands": BOT_COMMANDS}, timeout=15)
    except Exception as exc:
        print(f"[setMyCommands warning] {exc}", file=sys.stderr, flush=True)


def send_pinned_keyboard():
    body = {
        "chat_id": ALLOWED_CHAT,
        "text": "📌 Đã ghim menu điều khiển ở đáy màn hình.",
        "reply_markup": REPLY_KEYBOARD_MARKUP,
    }
    try:
        tg_call("sendMessage", body, timeout=20)
    except Exception as exc:
        print(f"[send_pinned_keyboard error] {exc}", file=sys.stderr, flush=True)


def handle_action(action: str):
    owner, kernel = KAGGLE_SLUG.split("/", 1)
    if action in ("menu", "help", "start"):
        send_pinned_keyboard()
        tg_send(
            "🎬 Bảng điều khiển MiniMax H3 FastAPI Studio\n"
            "Chọn nút bên dưới hoặc gửi lệnh:\n"
            "• /on — Bật Kaggle GPU & mở FastAPI Studio\n"
            "• /off — Tắt Studio (đẩy bản idle & giải phóng GPU)\n"
            "• /status — Xem trạng thái Kaggle kernel\n"
            "• /url — Lấy link Web UI",
            with_menu=True,
        )
    elif action in ("webui", "url"):
        tg_send(f"🌐 Web UI:\n{WEB_UI_URL}", with_menu=True)
    elif action in ("status",):
        if not KAGGLE_TOKEN:
            tg_send("⚠️ Chưa cấu hình KAGGLE_API_TOKEN.")
            return
        st = kaggle_get(f"kernels/status?userName={owner}&kernelSlug={kernel}")
        tg_send(
            f"📊 Trạng thái Kaggle ({KAGGLE_SLUG})\n"
            f"Status: {st.get('status')}\n"
            f"Failure: {st.get('failureMessage') or 'none'}\n"
            f"https://www.kaggle.com/code/{KAGGLE_SLUG}",
            with_menu=True,
        )
    elif action in ("on", "start_gpu"):
        tg_send("⏳ Đang gửi lệnh BẬT Kaggle GPU T4 x2 (Save & Run All)...")
        res = kaggle_push(run_on_demand=True)
        tg_send(
            f"🚀 Đã kích hoạt Kaggle Studio!\n"
            f"Version: {res.get('versionNumber')} | UI: {UI_MODE}\n"
            f"Link kernel: {res.get('url', f'https://www.kaggle.com/code/{KAGGLE_SLUG}')}\n"
            "Link FastAPI Web UI sẽ tự gửi về đây khi khởi động xong (~8–12 phút).",
            with_menu=True,
        )
    elif action in ("off", "stop", "stop_gpu"):
        tg_send("⏳ Đang gửi lệnh TẮT Kaggle Studio...")
        res = kaggle_push(run_on_demand=False)
        tg_send(
            f"🛑 Đã đẩy phiên bản idle (RUN_ON_DEMAND=False, Version {res.get('versionNumber')}).\n"
            "Nếu phiên cũ vẫn còn chạy, gửi /stop trực tiếp khi Studio đang online hoặc nhấn nút Tắt server trên Web UI.",
            with_menu=True,
        )


def load_offset():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text()).get("offset")
        except Exception:
            return None
    return None


def save_offset(offset):
    if offset is not None:
        STATE_FILE.write_text(json.dumps({"offset": offset}))


def poll_once(timeout=1):
    offset = load_offset()
    params = {"timeout": timeout}
    if offset is not None:
        params["offset"] = offset
    resp = tg_call("getUpdates?" + urllib.parse.urlencode(params), timeout=timeout + 15)
    updates = resp.get("result", [])
    for upd in updates:
        offset = upd["update_id"] + 1
        try:
            if "callback_query" in upd:
                cb = upd["callback_query"]
                chat_id = str((cb.get("message") or {}).get("chat", {}).get("id", ""))
                if chat_id != ALLOWED_CHAT:
                    continue
                try:
                    tg_call("answerCallbackQuery", {"callback_query_id": cb["id"]}, timeout=10)
                except Exception:
                    pass
                action = (cb.get("data") or "").strip().lower()
                handle_action(action)
            elif "message" in upd:
                msg = upd["message"]
                chat_id = str((msg.get("chat") or {}).get("id", ""))
                if chat_id != ALLOWED_CHAT:
                    continue
                text = (msg.get("text") or "").strip()
                low = text.lower()
                if low in BUTTON_ACTIONS:
                    handle_action(BUTTON_ACTIONS[low])
                    continue
                if not text.startswith("/"):
                    continue
                cmd = text.split()[0].lstrip("/").split("@")[0].lower()
                if cmd in ("on", "off", "stop", "stop_gpu", "start_gpu", "status", "menu", "help", "start", "url", "webui"):
                    handle_action(cmd)
        except Exception as exc:
            tg_send(f"❌ Lỗi xử lý lệnh: {exc}", with_menu=True)
    save_offset(offset)
    return len(updates)


def main():
    if not TG_TOKEN or not ALLOWED_CHAT:
        raise SystemExit("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Poll pending updates once and exit (for cron/Actions)")
    parser.add_argument("--send-menu", action="store_true", help="Pin bottom keyboard, set commands, and send inline menu")
    args = parser.parse_args()

    if args.send_menu:
        register_commands()
        handle_action("menu")
        if args.once:
            return

    if args.once:
        n = poll_once(timeout=1)
        print(f"Processed {n} update(s).")
        return

    print(f"Telegram bridge running for chat {ALLOWED_CHAT} -> {KAGGLE_SLUG} (Ctrl+C to stop)")
    register_commands()
    handle_action("menu")
    while True:
        try:
            poll_once(timeout=25)
        except KeyboardInterrupt:
            print("\nStopped.")
            break
        except Exception as exc:
            print(f"[poll error] {exc}", file=sys.stderr, flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
