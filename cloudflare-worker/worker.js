/**
 * Cloudflare Worker: Instant Telegram Webhook -> GitHub Actions / Kaggle Studio
 *
 * All credentials are stored as encrypted Cloudflare Worker Secrets:
 *   TELEGRAM_BOT_TOKEN
 *   TELEGRAM_CHAT_ID
 *   WEBHOOK_SECRET
 *   GITHUB_PAT
 *   KAGGLE_API_TOKEN
 *
 * Optional vars (wrangler.toml):
 *   GITHUB_REPO   (e.g. "subelips/minimax-h3-music-video-bundle")
 *   WORKFLOW_FILE (e.g. "deploy-kaggle.yml")
 *   KAGGLE_SLUG   (e.g. "dangminhphuc/ultra-fast-minimax-h3-music-video")
 *   WEB_UI_URL    (e.g. "https://subelips.github.io/minimax-h3-music-video-bundle/")
 */

const BUTTON_ACTIONS = {
  "🚀 bật studio": "on",
  "🛑 tắt studio": "off",
  "📊 trạng thái": "status",
  "🌐 mở web ui": "webui",
  "❓ hướng dẫn": "help",
};

function buildInlineMenu(webUiUrl) {
  return {
    inline_keyboard: [
      [
        { text: "🚀 Bật Studio (Kaggle)", callback_data: "on" },
        { text: "🛑 Tắt Studio", callback_data: "off" },
      ],
      [
        { text: "🌐 Mở Web UI", url: webUiUrl },
        { text: "📊 Trạng thái", callback_data: "status" },
      ],
      [{ text: "❓ Hướng dẫn", callback_data: "help" }],
    ],
  };
}

const REPLY_KEYBOARD = {
  keyboard: [
    [{ text: "🚀 Bật Studio" }, { text: "🛑 Tắt Studio" }],
    [{ text: "📊 Trạng thái" }, { text: "🌐 Mở Web UI" }],
    [{ text: "❓ Hướng dẫn" }],
  ],
  resize_keyboard: true,
  is_persistent: true,
  input_field_placeholder: "Chọn thao tác điều khiển Studio...",
};

async function tgCall(env, method, body) {
  const res = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json().catch(() => ({ ok: false }));
}

async function tgSend(env, text, withMenu = false) {
  const body = { chat_id: String(env.TELEGRAM_CHAT_ID), text };
  if (withMenu) {
    body.reply_markup = buildInlineMenu(env.WEB_UI_URL || "https://subelips.github.io/minimax-h3-music-video-bundle/");
  }
  return tgCall(env, "sendMessage", body);
}

async function dispatchWorkflow(env, action) {
  const repo = env.GITHUB_REPO || "subelips/minimax-h3-music-video-bundle";
  const workflow = env.WORKFLOW_FILE || "deploy-kaggle.yml";
  const slug = env.KAGGLE_SLUG || "dangminhphuc/ultra-fast-minimax-h3-music-video";
  const res = await fetch(
    `https://api.github.com/repos/${repo}/actions/workflows/${workflow}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_PAT}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "minimax-h3-tg-bot-worker",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        ref: "main",
        inputs: {
          action,
          ui_mode: "fastapi",
          kernel_slug: slug,
        },
      }),
    }
  );
  return { ok: res.status === 204 || res.ok, status: res.status, text: await res.text() };
}

async function getKaggleStatus(env) {
  const slug = env.KAGGLE_SLUG || "dangminhphuc/ultra-fast-minimax-h3-music-video";
  const [owner, kernel] = slug.split("/");
  const res = await fetch(
    `https://www.kaggle.com/api/v1/kernels/status?userName=${encodeURIComponent(owner)}&kernelSlug=${encodeURIComponent(kernel)}`,
    {
      headers: {
        Authorization: `Bearer ${env.KAGGLE_API_TOKEN}`,
      },
    }
  );
  if (!res.ok) {
    return { ok: false, status: res.status, text: await res.text() };
  }
  return { ok: true, data: await res.json() };
}

async function handleAction(env, action) {
  const slug = env.KAGGLE_SLUG || "dangminhphuc/ultra-fast-minimax-h3-music-video";
  const webUiUrl = env.WEB_UI_URL || "https://subelips.github.io/minimax-h3-music-video-bundle/";

  if (action === "menu" || action === "help" || action === "start") {
    await tgCall(env, "sendMessage", {
      chat_id: String(env.TELEGRAM_CHAT_ID),
      text: "📌 Đã ghim menu điều khiển ở đáy màn hình (Cloudflare Worker — phản hồi tức thì).",
      reply_markup: REPLY_KEYBOARD,
    });
    await tgSend(
      env,
      "🎬 Bảng điều khiển MiniMax H3 Music Video Studio\n" +
        "Chọn nút bên dưới hoặc gửi lệnh:\n" +
        "• /on — Bật Kaggle GPU & mở Studio\n" +
        "• /off — Tắt Studio (đẩy bản idle & giải phóng GPU)\n" +
        "• /status — Kiểm tra trạng thái tức thì\n" +
        "• /url — Lấy link Web UI",
      true
    );
    return;
  }

  if (action === "webui" || action === "url") {
    await tgSend(env, `🌐 Web UI:\n${webUiUrl}`, true);
    return;
  }

  if (action === "status") {
    const st = await getKaggleStatus(env);
    if (!st.ok) {
      await tgSend(env, `⚠️ Không đọc được trạng thái Kaggle (HTTP ${st.status}).`, true);
      return;
    }
    const status = st.data.status || "unknown";
    const failure = st.data.failureMessage || "none";
    await tgSend(
      env,
      `📊 Trạng thái Kaggle (${slug})\n` +
        `Status: ${status}\n` +
        `Failure: ${failure}\n` +
        `https://www.kaggle.com/code/${slug}`,
      true
    );
    return;
  }

  if (action === "on" || action === "start_gpu") {
    await tgSend(env, "⚡ Đang kích hoạt Kaggle GPU T4 x2 qua GitHub Actions...");
    const r = await dispatchWorkflow(env, "start");
    if (!r.ok) {
      await tgSend(env, `❌ Gửi lệnh BẬT thất bại (GitHub HTTP ${r.status}).\n${r.text.slice(0, 300)}`, true);
      return;
    }
    await tgSend(
      env,
      `🚀 Đã kích hoạt lệnh BẬT Studio!\n` +
        `GitHub Actions đang đẩy notebook lên Kaggle (${slug}).\n` +
        `Link Web UI sẽ tự gửi về đây khi khởi động xong (~8–12 phút).`,
      true
    );
    return;
  }

  if (action === "off" || action === "stop" || action === "stop_gpu") {
    await tgSend(env, "⚡ Đang gửi lệnh TẮT Studio qua GitHub Actions...");
    const r = await dispatchWorkflow(env, "stop");
    if (!r.ok) {
      await tgSend(env, `❌ Gửi lệnh TẮT thất bại (GitHub HTTP ${r.status}).\n${r.text.slice(0, 300)}`, true);
      return;
    }
    await tgSend(
      env,
      `🛑 Đã gửi lệnh TẮT Studio (đẩy phiên bản idle).\n` +
        `Kiểm tra lại bằng nút 📊 Trạng thái sau vài giây.`,
      true
    );
  }
}

async function handleUpdate(env, upd) {
  const allowedChat = String(env.TELEGRAM_CHAT_ID || "").trim();
  if (!allowedChat) return;

  if (upd.callback_query) {
    const cb = upd.callback_query;
    const chatId = String(cb.message?.chat?.id || "");
    if (chatId !== allowedChat) return;
    await tgCall(env, "answerCallbackQuery", { callback_query_id: cb.id });
    const action = String(cb.data || "").trim().toLowerCase();
    await handleAction(env, action);
    return;
  }

  if (upd.message) {
    const msg = upd.message;
    const chatId = String(msg.chat?.id || "");
    if (chatId !== allowedChat) return;
    const text = String(msg.text || "").trim();
    const low = text.toLowerCase();
    if (BUTTON_ACTIONS[low]) {
      await handleAction(env, BUTTON_ACTIONS[low]);
      return;
    }
    if (!text.startsWith("/")) return;
    const cmd = text.split(/\s+/)[0].replace(/^\//, "").split("@")[0].toLowerCase();
    if (["on", "off", "stop", "stop_gpu", "start_gpu", "status", "menu", "help", "start", "url", "webui"].includes(cmd)) {
      await handleAction(env, cmd);
    }
  }
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return new Response(
        JSON.stringify({ ok: true, service: "minimax-h3-tg-bot", mode: "webhook" }),
        { headers: { "Content-Type": "application/json" } }
      );
    }

    if (request.method === "POST" && url.pathname === "/webhook") {
      const secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (!env.WEBHOOK_SECRET || secret !== env.WEBHOOK_SECRET) {
        return new Response("Forbidden", { status: 403 });
      }
      let upd;
      try {
        upd = await request.json();
      } catch {
        return new Response("Bad Request", { status: 400 });
      }
      ctx.waitUntil(
        handleUpdate(env, upd).catch((err) => {
          return tgSend(env, `❌ Lỗi Worker: ${err?.message || err}`, true);
        })
      );
      return new Response("OK", { status: 200 });
    }

    return new Response("Not Found", { status: 404 });
  },
};
