# Ultra Fast MiniMax H3 Music Video (All-in-One)

Repository duy nhất (Private) chứa đầy đủ **mã nguồn notebook Kaggle**, **custom nodes**, **scripts audio**, **Web UI tĩnh (`web/`)**, và **GitHub Actions workflows**.

- **Kaggle Backend:** https://www.kaggle.com/code/dangminhphuc/ultra-fast-minimax-h3-music-video
- **Nguồn notebook gốc:** [`cafermutluozkan/free-ai-notebooks`](https://github.com/cafermutluozkan/free-ai-notebooks/blob/main/notebooks/ultra-fast-minimax-h3-music-video-free-ai-music-kaggle-t4x2.ipynb)

## Cấu trúc thư mục

```text
.
├── ultra-fast-minimax-h3-music-video-free-ai-music-kaggle-t4x2.ipynb  # Notebook gốc (RUN_ON_DEMAND, no auth, Telegram)
├── web/                            # Web UI tĩnh (không xác thực phiên, kết nối trực tiếp Tunnel URL)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── config.json
├── kaggle/
│   └── kernel-metadata.json        # Metadata GPU T4 x2 cho Kaggle API
├── .github/workflows/
│   ├── pages.yml                   # Deploy thư mục web/ lên GitHub Pages
│   └── deploy-kaggle.yml           # Kích hoạt Save & Run All on-demand lên Kaggle + báo Telegram
├── cells/                          # Các cell code đã tách riêng
├── custom_nodes/                   # ComfyUI custom nodes nhúng (TheBuildAI engine, fp16, writer)
└── scripts/                        # whisper_transcribe.py & demucs_separate.py
```

## Tính năng chính

1. **Chạy on-demand (`Save & Run All`):** Mặc định `RUN_ON_DEMAND = 0` nên save/push không tốn quota GPU. Chạy workflow **Sync & Deploy Backend to Kaggle** với `run_on_demand: true` để kích hoạt thực thi trên Kaggle `GPU T4 x2`.
2. **Không xác thực phiên:** Gradio Studio mở trực tiếp qua Cloudflare Quick Tunnel; Web UI trong `web/` không yêu cầu username/password.
3. **Thông báo & trả kết quả về Telegram Bot:** Tự đọc `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` từ biến môi trường / Kaggle Secrets / GitHub Secrets. Gửi thông báo khi Studio sẵn sàng, khi có lỗi, khi dừng, và tự đính kèm file `.mp4` (≤ 49 MB).

## Secrets cần cấu hình

Không bao giờ commit secret/token vào git. Cấu hình tại **Settings → Secrets and variables → Actions** (và trên **Kaggle → Add-ons → Secrets**):

- `KAGGLE_API_TOKEN`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

## Credits & Licenses

Credits notebook & engine gốc thuộc về **TheBuildAI** (`cafermutluozkan`).
