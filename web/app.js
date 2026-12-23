(() => {
  const STORAGE_KEY_URL = "h3_studio_backend_url";
  const STORAGE_KEY_HISTORY = "h3_studio_history";
  const MAX_HISTORY = 6;

  const els = {
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    navBackendRepo: document.getElementById("navBackendRepo"),
    navKaggleKernel: document.getElementById("navKaggleKernel"),
    heroKaggleBtn: document.getElementById("heroKaggleBtn"),
    metaKaggleSlug: document.getElementById("metaKaggleSlug"),
    connectForm: document.getElementById("connectForm"),
    backendUrl: document.getElementById("backendUrl"),
    rememberUrl: document.getElementById("rememberUrl"),
    connectBtn: document.getElementById("connectBtn"),
    openNewTabBtn: document.getElementById("openNewTabBtn"),
    clearBtn: document.getElementById("clearBtn"),
    feedbackBox: document.getElementById("feedbackBox"),
    historySection: document.getElementById("historySection"),
    historyList: document.getElementById("historyList"),
    clearHistoryBtn: document.getElementById("clearHistoryBtn"),
    viewerSection: document.getElementById("viewerSection"),
    viewerUrlLabel: document.getElementById("viewerUrlLabel"),
    studioIframe: document.getElementById("studioIframe"),
    iframeWrap: document.getElementById("iframeWrap"),
    reloadIframeBtn: document.getElementById("reloadIframeBtn"),
    fullscreenBtn: document.getElementById("fullscreenBtn"),
    externalIframeLink: document.getElementById("externalIframeLink"),
    disconnectBtn: document.getElementById("disconnectBtn"),
  };

  let currentUrl = "";

  async function loadConfig() {
    try {
      const res = await fetch("./config.json", { cache: "no-store" });
      if (!res.ok) return;
      const cfg = await res.json();
      if (cfg.backendRepo) {
        els.navBackendRepo.href = cfg.backendRepo;
      }
      if (cfg.kaggleKernelUrl) {
        els.navKaggleKernel.href = cfg.kaggleKernelUrl;
        els.heroKaggleBtn.href = cfg.kaggleKernelUrl;
      }
      if (cfg.kaggleKernelOwner && cfg.kaggleKernelSlug) {
        els.metaKaggleSlug.textContent = `${cfg.kaggleKernelOwner}/${cfg.kaggleKernelSlug}`;
      }
    } catch {
      // Fallback to static hrefs in index.html
    }
  }

  function normalizeUrl(raw) {
    const trimmed = (raw || "").trim();
    if (!trimmed) return "";
    let candidate = trimmed;
    if (!/^https?:\/\//i.test(candidate)) {
      candidate = `https://${candidate}`;
    }
    const parsed = new URL(candidate);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      throw new Error("Chỉ hỗ trợ giao thức http:// hoặc https://");
    }
    return parsed.toString().replace(/\/+$/, "");
  }

  function setStatus(state, label) {
    els.statusDot.className = "status-dot" + (state ? ` ${state}` : "");
    els.statusText.textContent = label;
  }

  function showFeedback(type, message) {
    els.feedbackBox.hidden = false;
    els.feedbackBox.className = `feedback ${type}`;
    els.feedbackBox.textContent = message;
  }

  function clearFeedback() {
    els.feedbackBox.hidden = true;
    els.feedbackBox.textContent = "";
  }

  function updateActionButtons() {
    let valid = false;
    try {
      valid = Boolean(normalizeUrl(els.backendUrl.value));
    } catch {
      valid = false;
    }
    els.openNewTabBtn.disabled = !valid;
  }

  function loadHistory() {
    try {
      const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY_HISTORY) || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveHistory(url) {
    const items = loadHistory().filter((item) => item !== url);
    items.unshift(url);
    localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    renderHistory();
  }

  function renderHistory() {
    const items = loadHistory();
    if (!items.length) {
      els.historySection.hidden = true;
      els.historyList.innerHTML = "";
      return;
    }
    els.historySection.hidden = false;
    els.historyList.innerHTML = "";
    for (const url of items) {
      const li = document.createElement("li");
      li.className = "history-item";

      const span = document.createElement("span");
      span.className = "history-url";
      span.textContent = url;
      span.title = url;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-secondary btn-sm";
      btn.textContent = "Mở";
      btn.addEventListener("click", () => {
        els.backendUrl.value = url;
        updateActionButtons();
        connectToBackend(url);
      });

      li.appendChild(span);
      li.appendChild(btn);
      els.historyList.appendChild(li);
    }
  }

  async function probeBackend(url) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 9000);
    try {
      // mode: "no-cors" avoids false CORS failures on Cloudflare Quick Tunnel endpoints.
      await fetch(url, {
        method: "GET",
        mode: "no-cors",
        cache: "no-store",
        signal: controller.signal,
      });
      return { reachable: true };
    } catch (err) {
      return {
        reachable: false,
        reason: err?.name === "AbortError" ? "timeout" : "network",
      };
    } finally {
      clearTimeout(timer);
    }
  }

  async function connectToBackend(rawUrl) {
    let url;
    try {
      url = normalizeUrl(rawUrl);
    } catch (err) {
      showFeedback("err", err.message || "URL không hợp lệ.");
      return;
    }
    if (!url) {
      showFeedback("err", "Vui lòng nhập URL Cloudflare Tunnel từ phiên Kaggle đang chạy.");
      return;
    }

    currentUrl = url;
    els.connectBtn.disabled = true;
    els.connectBtn.textContent = "Đang kiểm tra...";
    setStatus("warn", "Đang kiểm tra...");
    showFeedback("warn", `Đang kết nối tới ${url} ...`);

    if (els.rememberUrl.checked) {
      localStorage.setItem(STORAGE_KEY_URL, url);
      saveHistory(url);
    }

    const probe = await probeBackend(url);

    els.connectBtn.disabled = false;
    els.connectBtn.textContent = "Kiểm tra & Mở Studio";

    els.viewerSection.hidden = false;
    els.viewerUrlLabel.textContent = url;
    els.externalIframeLink.href = url;
    els.studioIframe.src = url;

    const bgSubmitBtn = document.getElementById("bgSubmitBtn");
    const bgHint = document.getElementById("bgHint");
    if (bgSubmitBtn) bgSubmitBtn.disabled = false;
    if (bgHint) bgHint.textContent = `Sẵn sàng gửi tới ${url}/api/generate`;

    if (probe.reachable) {
      setStatus("ok", "Đã kết nối");
      showFeedback(
        "ok",
        "Backend đang phản hồi. Bạn có thể gửi tác vụ chạy ngầm (đóng tab thoải mái) hoặc dùng Studio nhúng bên dưới."
      );
    } else {
      setStatus("err", "Không phản hồi");
      const detail =
        probe.reason === "timeout"
          ? "Hết thời gian chờ (9 giây)."
          : "Không thể kết nối mạng hoặc phiên Kaggle chưa chạy / đã dừng.";
      showFeedback(
        "err",
        `${detail} Khung nhúng vẫn được thử tải bên dưới để bạn kiểm tra.`
      );
    }

    updateActionButtons();
    els.viewerSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function restoreSavedState() {
    const savedUrl = localStorage.getItem(STORAGE_KEY_URL) || "";
    if (savedUrl) {
      els.backendUrl.value = savedUrl;
      currentUrl = savedUrl;
      const bgSubmitBtn = document.getElementById("bgSubmitBtn");
      const bgHint = document.getElementById("bgHint");
      if (bgSubmitBtn) bgSubmitBtn.disabled = false;
      if (bgHint) bgHint.textContent = `Sẵn sàng gửi tới ${savedUrl}/api/generate`;
    }
    const lastJob = localStorage.getItem("h3_studio_last_job");
    const bgFeedback = document.getElementById("bgFeedback");
    if (lastJob && bgFeedback) {
      bgFeedback.hidden = false;
      bgFeedback.className = "feedback ok";
      bgFeedback.textContent = `Tác vụ chạy ngầm gần nhất: #${lastJob}. Kiểm tra Telegram Bot để nhận video kết quả.`;
    }
    renderHistory();
    updateActionButtons();
  }

  const bgJobForm = document.getElementById("bgJobForm");
  if (bgJobForm) {
    bgJobForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const bgFeedback = document.getElementById("bgFeedback");
      const bgSubmitBtn = document.getElementById("bgSubmitBtn");
      if (!currentUrl) {
        bgFeedback.hidden = false;
        bgFeedback.className = "feedback err";
        bgFeedback.textContent = "Vui lòng nhập và kết nối URL Tunnel trước.";
        return;
      }
      bgSubmitBtn.disabled = true;
      bgFeedback.hidden = false;
      bgFeedback.className = "feedback warn";
      bgFeedback.textContent = "Đang tải file và gửi tác vụ chạy ngầm lên Kaggle...";
      try {
        const fd = new FormData(bgJobForm);
        const notifyEl = document.getElementById("bgNotifyTelegram");
        if (notifyEl && !notifyEl.checked) fd.set("notify_telegram", "false");
        const res = await fetch(`${currentUrl}/api/generate`, { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Không thể gửi tác vụ.");
        if (data.job_id) localStorage.setItem("h3_studio_last_job", data.job_id);
        bgFeedback.className = "feedback ok";
        bgFeedback.textContent = `✅ Đã nhận tác vụ chạy ngầm #${data.job_id || ""}. Bạn có thể đóng trình duyệt ngay — kết quả sẽ tự gửi về Telegram Bot khi hoàn tất.`;
      } catch (err) {
        bgFeedback.className = "feedback err";
        bgFeedback.textContent = `❌ ${err.message || "Lỗi kết nối tới FastAPI backend."}`;
      } finally {
        bgSubmitBtn.disabled = false;
      }
    });
  }

  els.connectForm.addEventListener("submit", (e) => {
    e.preventDefault();
    connectToBackend(els.backendUrl.value);
  });

  els.backendUrl.addEventListener("input", updateActionButtons);

  els.openNewTabBtn.addEventListener("click", () => {
    try {
      const url = normalizeUrl(els.backendUrl.value);
      if (url) window.open(url, "_blank", "noopener,noreferrer");
    } catch {
      showFeedback("err", "URL không hợp lệ.");
    }
  });

  els.clearBtn.addEventListener("click", () => {
    els.backendUrl.value = "";
    localStorage.removeItem(STORAGE_KEY_URL);
    clearFeedback();
    setStatus("", "Chờ kết nối");
    updateActionButtons();
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(STORAGE_KEY_HISTORY);
    renderHistory();
  });

  els.reloadIframeBtn.addEventListener("click", () => {
    if (currentUrl) {
      els.studioIframe.src = currentUrl;
    }
  });

  els.fullscreenBtn.addEventListener("click", () => {
    if (els.iframeWrap.requestFullscreen) {
      els.iframeWrap.requestFullscreen().catch(() => {});
    }
  });

  els.disconnectBtn.addEventListener("click", () => {
    els.studioIframe.src = "about:blank";
    els.viewerSection.hidden = true;
    currentUrl = "";
    setStatus("", "Chờ kết nối");
    clearFeedback();
  });

  loadConfig();
  restoreSavedState();
})();
