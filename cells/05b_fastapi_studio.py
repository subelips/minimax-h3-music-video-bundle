# Step 5b - MiniMax H3 Music Video Studio Web UI + Telegram Remote Control (runs directly inside the notebook)
# Activated when UI_MODE == "fastapi" (default). Uses Pinggy SSH tunnel, no session auth.
if UI_MODE == "fastapi":
    import hashlib
    import json
    import os
    import re
    import shutil
    import subprocess
    import threading
    import time
    import urllib.request
    from pathlib import Path
    from typing import Optional

    import requests
    import uvicorn
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse

    FASTAPI_START_TS = time.time()
    SHUTDOWN_EVENT = threading.Event()
    UPLOAD_DIR = WORK_ROOT / "api_uploads"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_URL = None

    FASTAPI_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MiniMax H3 Music Video Studio</title>
  <style>
    :root { --bg:#0c0d10; --card:#14161b; --in:#0f1115; --bd:rgba(255,255,255,.09); --tx:#f3f4f6; --mut:#98a0ad; --ac:#e8a84b; --ok:#38c172; --err:#ef6161; }
    * { box-sizing: border-box; }
    body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--tx); line-height:1.5; }
    .wrap { max-width:1060px; margin:0 auto; padding:24px 18px 48px; }
    header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:22px; padding-bottom:14px; border-bottom:1px solid var(--bd); }
    h1 { margin:0; font-size:22px; }
    h2 { margin:0 0 12px; font-size:17px; }
    .pill { font-size:12.5px; padding:5px 11px; border-radius:999px; border:1px solid var(--bd); background:var(--card); color:var(--mut); }
    .pill.ok { color:#b7f0cc; border-color:rgba(56,193,114,.35); }
    .pill.warn { color:#f8dfb5; border-color:rgba(232,168,75,.35); }
    .grid { display:grid; grid-template-columns:1.25fr 0.9fr; gap:18px; }
    @media(max-width:860px){ .grid{ grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:18px; }
    label { display:block; font-size:13px; color:var(--mut); margin:10px 0 4px; }
    input, select, textarea { width:100%; background:var(--in); border:1px solid var(--bd); border-radius:7px; color:var(--tx); padding:9px 11px; font-size:13.5px; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    .btns { display:flex; gap:10px; flex-wrap:wrap; margin-top:16px; }
    button { border:0; border-radius:7px; padding:10px 16px; font-weight:600; cursor:pointer; font-size:13.5px; }
    .primary { background:var(--ac); color:#16120b; }
    .secondary { background:#232730; color:var(--tx); border:1px solid var(--bd); }
    .danger { background:rgba(239,97,97,.15); color:#ffb3b3; border:1px solid rgba(239,97,97,.35); }
    pre { margin:0; white-space:pre-wrap; word-break:break-word; background:var(--in); border:1px solid var(--bd); border-radius:8px; padding:12px; font-size:12.5px; max-height:240px; overflow:auto; }
    video { width:100%; border-radius:8px; background:#000; margin-top:12px; }
    .vlist { list-style:none; padding:0; margin:8px 0 0; display:grid; gap:6px; }
    .vlist a { color:var(--ac); text-decoration:none; font-size:13px; word-break:break-all; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>MiniMax H3 Music Video Studio</h1>
        <small style="color:var(--mut)">Chạy trực tiếp trong Kaggle notebook · Không xác thực phiên · Điều khiển qua Telegram</small>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        <span id="statusPill" class="pill">Đang tải...</span>
        <button class="danger" id="shutdownBtn" type="button">Tắt server</button>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>Tạo Music Video</h2>
        <form id="genForm">
          <label>Bài hát (audio, bắt buộc)</label>
          <input type="file" name="song" accept="audio/*" required />

          <div class="row">
            <div><label>Ảnh ca sĩ chính (p1, bắt buộc)</label><input type="file" name="p1" accept="image/*" required /></div>
            <div><label>Ảnh ca sĩ 2 (p2, tùy chọn)</label><input type="file" name="p2" accept="image/*" /></div>
          </div>
          <div class="row">
            <div><label>Ảnh ngoại cảnh / B-roll 1 (b1)</label><input type="file" name="b1" accept="image/*" /></div>
            <div><label>Ảnh ngoại cảnh / B-roll 2 (b2)</label><input type="file" name="b2" accept="image/*" /></div>
          </div>

          <div class="row">
            <div><label>Ngôn ngữ</label><select name="language" id="language"></select></div>
            <div><label>Chế độ xen cảnh</label><select name="mix_label" id="mix_label"></select></div>
          </div>
          <div class="row">
            <div><label>Độ phân giải</label><select name="res" id="res"></select></div>
            <div><label>Tỷ lệ khung hình</label><select name="aspect" id="aspect"></select></div>
          </div>
          <div class="row">
            <div><label>Số bước (Steps)</label><select name="steps_label" id="steps_label"></select></div>
            <div><label>Attention</label><select name="attention_label" id="attention_label"></select></div>
          </div>
          <div class="row">
            <div><label>Seed (-1 = ngẫu nhiên)</label><input type="number" name="seed" value="42" /></div>
            <div><label>Music guide B-roll</label><select name="music_guide"><option value="false">Tắt</option><option value="true">Bật</option></select></div>
          </div>

          <label>Bối cảnh chung (world, tùy chọn)</label>
          <textarea name="world" rows="2" placeholder="Ví dụ: Live-action cinematic rock ballad, moody rain night lights..."></textarea>

          <label>Lời bài hát (lyrics, tùy chọn)</label>
          <textarea name="lyrics" rows="2" placeholder="Chỉ dùng nếu Whisper không nghe rõ lời..."></textarea>

          <label>Shotlist tùy chỉnh (tùy chọn)</label>
          <textarea name="shotlist" rows="3" placeholder="# start | type | photo | scene"></textarea>

          <label style="display:flex;align-items:center;gap:8px;margin-top:12px;color:var(--tx);cursor:pointer">
            <input type="checkbox" name="notify_telegram" value="true" checked style="width:auto" />
            <span>Chạy ngầm &amp; tự gửi video kết quả về Telegram Bot khi xong</span>
          </label>

          <div class="btns">
            <button class="primary" type="submit" id="submitBtn">Gửi tác vụ chạy ngầm</button>
            <button class="secondary" type="button" id="refreshBtn">Làm mới trạng thái</button>
          </div>
          <div id="bgBanner" style="display:none;margin-top:12px;padding:10px 12px;border-radius:8px;background:rgba(56,193,114,.12);border:1px solid rgba(56,193,114,.35);color:#b7f0cc;font-size:13px"></div>
        </form>
      </section>

      <section class="card">
        <h2>Trạng thái &amp; Kết quả</h2>
        <pre id="jobLog">Đang chờ tác vụ...</pre>
        <video id="preview" controls hidden></video>
        <h2 style="margin-top:18px">Lịch sử tác vụ chạy ngầm</h2>
        <ul class="vlist" id="historyList"></ul>
        <h2 style="margin-top:18px">Video đã tạo</h2>
        <ul class="vlist" id="videoList"></ul>
      </section>
    </div>
  </div>
  <script>
    const $ = id => document.getElementById(id);
    function fill(id, items, def) {
      const el = $(id); el.innerHTML = "";
      for (const v of items) {
        const o = document.createElement("option");
        o.value = v; o.textContent = v; if (v === def) o.selected = true;
        el.appendChild(o);
      }
    }
    async function loadOptions() {
      const r = await fetch("/api/options"); const d = await r.json();
      fill("language", d.languages, d.languages.includes("Vietnamese") ? "Vietnamese" : d.languages[0]);
      fill("mix_label", d.mixes, d.mixes[0]);
      fill("res", d.resolutions, d.resolutions[0]);
      fill("aspect", d.aspects, d.aspects.includes("16:9") ? "16:9" : d.aspects[0]);
      fill("steps_label", d.steps, d.steps[0]);
      fill("attention_label", d.attention, d.attention[0]);
    }
    async function poll() {
      try {
        const [jr, vr, hr] = await Promise.all([fetch("/api/job"), fetch("/api/videos"), fetch("/api/history")]);
        const j = await jr.json(); const v = await vr.json(); const h = await hr.json();
        const pill = $("statusPill");
        pill.textContent = j.running ? "Đang chạy ngầm..." : (j.ready ? "Sẵn sàng" : "Đang khởi động");
        pill.className = "pill " + (j.running ? "warn" : (j.ready ? "ok" : ""));
        $("submitBtn").disabled = Boolean(j.running);
        $("jobLog").textContent = (j.job_id ? `[#${j.job_id}] ` : "") + (j.status || "Ready.") + (j.shotlist ? "\n\n--- SHOTLIST ---\n" + j.shotlist : "");
        if (j.video_url) {
          const pv = $("preview");
          if (pv.getAttribute("data-src") !== j.video_url) {
            pv.src = j.video_url; pv.setAttribute("data-src", j.video_url); pv.hidden = false;
          }
        }
        const hl = $("historyList"); hl.innerHTML = "";
        for (const item of h.jobs || []) {
          const li = document.createElement("li");
          li.style.fontSize = "12.5px";
          li.style.color = "var(--mut)";
          li.textContent = `#${item.job_id} · ${item.status} · ${item.created_at}` + (item.telegram_sent ? " · TG ✓" : "");
          hl.appendChild(li);
        }
        const ul = $("videoList"); ul.innerHTML = "";
        for (const item of v.videos || []) {
          const li = document.createElement("li");
          const a = document.createElement("a");
          a.href = item.url; a.target = "_blank";
          a.textContent = `${item.name} (${item.size_mb.toFixed(1)} MB)`;
          li.appendChild(a); ul.appendChild(li);
        }
      } catch (e) { $("statusPill").textContent = "Mất kết nối"; }
    }
    $("genForm").addEventListener("submit", async e => {
      e.preventDefault();
      $("submitBtn").disabled = true;
      const fd = new FormData(e.target);
      if (!e.target.notify_telegram.checked) fd.set("notify_telegram", "false");
      const r = await fetch("/api/generate", { method:"POST", body:fd });
      const d = await r.json();
      if (!r.ok) {
        alert(d.detail || "Không thể bắt đầu render");
        $("submitBtn").disabled = false;
      } else {
        const b = $("bgBanner");
        b.style.display = "block";
        b.textContent = `✅ Đã nhận tác vụ chạy ngầm #${d.job_id}. Bạn có thể đóng tab/trình duyệt ngay — kết quả sẽ tự gửi về Telegram Bot khi hoàn tất.`;
      }
      poll();
    });
    $("refreshBtn").addEventListener("click", poll);
    $("shutdownBtn").addEventListener("click", async () => {
      if (!confirm("Dừng hẳn Studio, ComfyUI và giải phóng GPU Kaggle?")) return;
      await fetch("/api/shutdown", { method:"POST" });
      $("statusPill").textContent = "Đã gửi lệnh tắt";
    });
    loadOptions().then(poll);
    setInterval(poll, 3000);
  </script>
</body>
</html>
"""

    api = FastAPI(title="MiniMax H3 Music Video Studio", version="1.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _save_upload(up: Optional[UploadFile], prefix: str) -> Optional[str]:
        if up is None or not up.filename:
            return None
        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", up.filename)
        dest = UPLOAD_DIR / f"{int(time.time())}_{prefix}_{safe}"
        with dest.open("wb") as out:
            shutil.copyfileobj(up.file, out)
        return str(dest)

    @api.get("/", response_class=HTMLResponse)
    def index():
        return FASTAPI_HTML

    @api.get("/api/health")
    def health():
        return {
            "status": "ok",
            "ready": bool(STATE.get("ready")),
            "running": bool(JOB.get("running")),
            "uptime_sec": round(time.time() - FASTAPI_START_TS, 1),
            "public_url": PUBLIC_URL,
            "ui_mode": "fastapi",
        }

    @api.get("/api/options")
    def options():
        return {
            "languages": list(LANGUAGES),
            "mixes": list(MIXES),
            "resolutions": list(RESOLUTIONS),
            "aspects": list(ASPECTS),
            "steps": list(STEP_CHOICES),
            "attention": list(ATTENTION_CHOICES),
            "max_seconds": LIPSYNC_MAX_SECONDS,
        }

    HISTORY_FILE = WORK_ROOT / "job_history.json"
    JOB_HISTORY = []
    if HISTORY_FILE.exists():
        try:
            JOB_HISTORY = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            JOB_HISTORY = []
    CURRENT_JOB_ID = {"id": None}

    def _save_history():
        try:
            HISTORY_FILE.write_text(json.dumps(JOB_HISTORY[:30], ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @api.get("/api/history")
    def get_history():
        return {"jobs": JOB_HISTORY[:30]}

    @api.get("/api/job")
    def get_job():
        video_path = JOB.get("video")
        video_url = None
        if video_path and Path(video_path).exists():
            video_url = f"/api/videos/{Path(video_path).name}"
        return {
            "job_id": CURRENT_JOB_ID["id"],
            "ready": bool(STATE.get("ready")),
            "running": bool(JOB.get("running")),
            "kind": JOB.get("kind"),
            "status": JOB.get("status"),
            "shotlist": JOB.get("shotlist", ""),
            "video_url": video_url,
            "version": JOB.get("version", 0),
        }

    @api.get("/api/videos")
    def list_videos():
        items = []
        if GEN_DIR.exists():
            for p in sorted(GEN_DIR.rglob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
                items.append({
                    "name": p.name,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "url": f"/api/videos/{p.name}",
                })
        return {"videos": items}

    @api.get("/api/videos/{filename}")
    def get_video(filename: str):
        safe = Path(filename).name
        for p in GEN_DIR.rglob(safe):
            if p.is_file():
                return FileResponse(str(p), media_type="video/mp4", filename=safe)
        raise HTTPException(status_code=404, detail="Video not found")

    @api.post("/api/generate")
    def api_generate(
        song: UploadFile = File(...),
        p1: UploadFile = File(...),
        p2: Optional[UploadFile] = File(None),
        p3: Optional[UploadFile] = File(None),
        b1: Optional[UploadFile] = File(None),
        b2: Optional[UploadFile] = File(None),
        b3: Optional[UploadFile] = File(None),
        lyrics: str = Form(""),
        language: str = Form("Vietnamese"),
        mix_label: str = Form(list(MIXES)[0]),
        world: str = Form(""),
        shotlist: str = Form(""),
        music_guide: bool = Form(False),
        res: str = Form(list(RESOLUTIONS)[0]),
        aspect: str = Form("16:9"),
        steps_label: str = Form(list(STEP_CHOICES)[0]),
        seed: int = Form(42),
        attention_label: str = Form(list(ATTENTION_CHOICES)[0]),
        notify_telegram: bool = Form(True),
    ):
        if JOB.get("running"):
            raise HTTPException(status_code=409, detail="Đang có tác vụ render khác chạy.")
        song_path = _save_upload(song, "song")
        p1_path = _save_upload(p1, "p1")
        p2_path = _save_upload(p2, "p2")
        p3_path = _save_upload(p3, "p3")
        b1_path = _save_upload(b1, "b1")
        b2_path = _save_upload(b2, "b2")
        b3_path = _save_upload(b3, "b3")

        job_id = time.strftime("%H%M%S")
        CURRENT_JOB_ID["id"] = job_id
        entry = {
            "job_id": job_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "status": "Đang chạy ngầm",
            "settings": f"{res} · {aspect} · {steps_label} · {language}",
            "notify_telegram": bool(notify_telegram),
            "telegram_sent": False,
            "video_url": None,
        }
        JOB_HISTORY.insert(0, entry)
        _save_history()

        def _bg_runner(*args):
            try:
                mv_worker(*args)
                vp = JOB.get("video")
                if vp and Path(vp).exists():
                    entry["video_url"] = f"/api/videos/{Path(vp).name}"
                    entry["status"] = "Hoàn tất"
                    if notify_telegram and globals().get("TELEGRAM_BOT_TOKEN") and globals().get("TELEGRAM_CHAT_ID"):
                        entry["telegram_sent"] = True
                else:
                    entry["status"] = str(JOB.get("status", "Lỗi"))[:120]
            except Exception as exc:
                entry["status"] = f"Lỗi: {exc}"[:120]
            finally:
                _save_history()

        started = _start(
            "mv",
            _bg_runner,
            song_path, lyrics, language, mix_label,
            p1_path, p2_path, p3_path, b1_path, b2_path, b3_path,
            world, shotlist, bool(music_guide), res, aspect, steps_label, seed, attention_label,
        )
        if not started:
            JOB_HISTORY.pop(0)
            _save_history()
            raise HTTPException(status_code=409, detail="Không thể khởi chạy tác vụ mới.")
        if notify_telegram:
            tg_notify(
                f"▶️ Đã nhận tác vụ chạy ngầm #{job_id}\n"
                f"{res} · {aspect} · {steps_label} · {language}\n"
                "Bạn có thể đóng Web UI — kết quả sẽ tự gửi về đây khi xong."
            )
        return {
            "ok": True,
            "job_id": job_id,
            "background": True,
            "notify_telegram": bool(notify_telegram),
            "message": f"Đã nhận tác vụ chạy ngầm #{job_id}. Bạn có thể đóng trình duyệt ngay.",
        }

    @api.post("/api/shutdown")
    def api_shutdown():
        SHUTDOWN_EVENT.set()
        return {"ok": True, "message": "Đang tắt server..."}

    # ---- Launch uvicorn in background thread ----
    uvi_config = uvicorn.Config(api, host="127.0.0.1", port=UI_PORT, log_level="warning")
    uvi_server = uvicorn.Server(uvi_config)
    threading.Thread(target=uvi_server.run, daemon=True).start()

    time.sleep(2)
    health_ok = requests.get(UI_URL + "/api/health", timeout=15).status_code == 200
    if not health_ok:
        stop_all()
        raise RuntimeError("Studio server failed to respond locally.")
    print(f"OK Studio listening locally on {UI_URL}")

    # ---- Pinggy SSH tunnel (replaces Cloudflare Tunnel) ----
    if not shutil.which("ssh"):
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "openssh-client"], check=True)
    tunnel_log = WORK_ROOT / "pinggy.log"
    pinggy_token = globals().get("PINGGY_TOKEN", "").strip()
    pinggy_host = globals().get("PINGGY_HOST", "free.pinggy.io").strip()
    pinggy_port = int(globals().get("PINGGY_PORT", 443))
    ssh_user = f"{pinggy_token}+http" if pinggy_token else "free"
    TUNNEL = None
    for attempt, wait in enumerate([0, 10, 20, 40, 60], start=1):
        if wait:
            print(f"Pinggy retry {attempt} in {wait}s...")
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
    if not PUBLIC_URL:
        uvi_server.should_exit = True
        stop_all()
        tail = tunnel_log.read_text(errors="replace")[-600:] if tunnel_log.exists() else ""
        raise RuntimeError(f"Pinggy failed to allocate a public URL. Last log:\n{tail}")

    # Save metadata
    try:
        out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else WORK_ROOT
        (out_dir / "tunnel_url.txt").write_text(PUBLIC_URL + "\n", encoding="utf-8")
        (out_dir / "studio_status.json").write_text(json.dumps({
            "status": "online",
            "public_url": PUBLIC_URL,
            "ui_mode": "fastapi",
            "auth_required": False,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2), encoding="utf-8")
    except Exception as _meta_err:
        print("Could not write tunnel metadata:", _meta_err)

    print(f"\nPUBLIC_URL={PUBLIC_URL}")
    tg_notify(
        f"🎬 MiniMax H3 Music Video Studio đã sẵn sàng!\n"
        f"URL: {PUBLIC_URL}\n\n"
        f"Lệnh điều khiển từ xa:\n"
        f"/status — xem trạng thái\n"
        f"/url — lấy lại link Web UI\n"
        f"/videos — danh sách video đã tạo\n"
        f"/stop — tắt hẳn server & giải phóng GPU"
    )

    # ---- Telegram remote command listener (strictly locked to TELEGRAM_CHAT_ID) ----
    def _telegram_poll_loop():
        token = globals().get("TELEGRAM_BOT_TOKEN", "")
        allowed_chat = str(globals().get("TELEGRAM_CHAT_ID", "")).strip()
        if not token or not allowed_chat:
            return
        offset = None
        # Flush stale updates before listening
        try:
            r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params={"timeout": 1}, timeout=10).json()
            for u in r.get("result", []):
                offset = u["update_id"] + 1
        except Exception:
            pass
        while not SHUTDOWN_EVENT.is_set():
            try:
                params = {"timeout": 20}
                if offset is not None:
                    params["offset"] = offset
                resp = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params, timeout=30)
                if not resp.ok:
                    time.sleep(5)
                    continue
                for upd in resp.json().get("result", []):
                    offset = upd["update_id"] + 1
                    msg = upd.get("message") or {}
                    chat_id = str((msg.get("chat") or {}).get("id", ""))
                    if chat_id != allowed_chat:
                        continue
                    cmd = (msg.get("text") or "").strip().split()[0].lower().split("@")[0]
                    if cmd in ("/help", "/start"):
                        tg_notify("Lệnh điều khiển Studio:\n/status — trạng thái\n/url — link Web UI\n/videos — video đã tạo\n/stop — tắt server")
                    elif cmd == "/url":
                        tg_notify(f"🔗 Web UI URL:\n{PUBLIC_URL}")
                    elif cmd == "/status":
                        up = int(time.time() - FASTAPI_START_TS)
                        tg_notify(
                            f"📊 Trạng thái Studio\n"
                            f"Uptime: {up // 60}m {up % 60}s\n"
                            f"Engine ready: {STATE.get('ready')}\n"
                            f"Running job: {JOB.get('running')}\n"
                            f"Status: {str(JOB.get('status', ''))[:300]}\n"
                            f"URL: {PUBLIC_URL}"
                        )
                    elif cmd == "/videos":
                        files = sorted(GEN_DIR.rglob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True) if GEN_DIR.exists() else []
                        if not files:
                            tg_notify("Chưa có video nào được tạo.")
                        else:
                            lines = [f"- {p.name} ({p.stat().st_size / (1024*1024):.1f} MB)" for p in files[:15]]
                            tg_notify("🎞 Video đã tạo:\n" + "\n".join(lines))
                    elif cmd == "/stop":
                        tg_notify("🛑 Đã nhận lệnh /stop — đang tắt Studio, ComfyUI và Pinggy Tunnel...")
                        SHUTDOWN_EVENT.set()
                        return
            except Exception:
                time.sleep(5)

    threading.Thread(target=_telegram_poll_loop, daemon=True).start()

    # Keep alive until /stop, /api/shutdown, or process exit
    try:
        while not SHUTDOWN_EVENT.is_set() and TUNNEL.poll() is None and (SERVER.poll() is None or JOB["running"]):
            SHUTDOWN_EVENT.wait(timeout=10)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        uvi_server.should_exit = True
        try:
            if TUNNEL and TUNNEL.poll() is None:
                TUNNEL.terminate()
        except Exception:
            pass
        stop_all()
        for old in ("server.pid", "tunnel.pid"):
            (WORK_ROOT / old).unlink(missing_ok=True)
        tg_notify("🛑 Studio đã dừng hoàn toàn. GPU Kaggle đã được giải phóng.")
        print("Studio stopped cleanly. Videos are in:", GEN_DIR)
