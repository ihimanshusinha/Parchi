/* Parchi — prescription reader & medicine helper. Vanilla JS, no build step. */
(() => {
  "use strict";

  // ============================================================ helpers
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));
  const LS = {
    get(k, d) { try { const v = localStorage.getItem("parchi." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem("parchi." + k, JSON.stringify(v)); return true; } catch { return false; } },
  };
  const fmtMs = (ms) => (ms == null ? "" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
  const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);
  const NOT_FOUND = "⚠ Not in sources";
  const I = {
    copy: '<svg viewBox="0 0 24 24"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg>',
    up: '<svg viewBox="0 0 24 24"><path d="M7 10v10H4V10zm0 0 4-7a2 2 0 0 1 2 2v4h5.5a2 2 0 0 1 2 2.3l-1.2 7A2 2 0 0 1 17.3 20H7"/></svg>',
    down: '<svg viewBox="0 0 24 24"><path d="M17 14V4h3v10zm0 0-4 7a2 2 0 0 1-2-2v-4H5.5a2 2 0 0 1-2-2.3l1.2-7A2 2 0 0 1 6.7 4H17"/></svg>',
    retry: '<svg viewBox="0 0 24 24"><path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v4h4"/></svg>',
    book: '<svg viewBox="0 0 24 24"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/></svg>',
    trace: '<svg viewBox="0 0 24 24"><path d="M4 6h4M4 12h10M4 18h7"/><circle cx="18" cy="12" r="2"/></svg>',
    arrow: '<svg viewBox="0 0 24 24"><path d="M5 12h14m0 0-5-5m5 5-5 5"/></svg>',
    warn: '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
    chart: '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="17" rx="2"/><path d="M3 9h18M8 4v17M3 14h18"/></svg>',
    ask: '<svg viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>',
  };
  const ABBR = {
    OD: "once a day", BD: "twice a day", BID: "twice a day", TDS: "three times a day", TID: "three times a day",
    QID: "four times a day", HS: "at bedtime", SOS: "only when needed", PRN: "only when needed", STAT: "immediately, once",
    AC: "before food", PC: "after food", BBF: "before breakfast",
  };
  const ABBR_RE = new RegExp(`\\b(${Object.keys(ABBR).join("|")})\\b`, "g");
  const MODES = { hybrid: "Hybrid search", similarity: "Semantic search", mmr: "MMR search", multi_query: "Multi-query", hyde: "HyDE search", agent: "Agent" };
  const LANGS = { en: "English", hi: "हिन्दी", hinglish: "Hinglish" };

  function toast(msg) {
    const t = document.createElement("div");
    t.className = "toast"; t.textContent = msg;
    $("#toasts").appendChild(t);
    setTimeout(() => t.remove(), 3500);
  }

  // ============================================================ state
  const state = {
    health: null,
    docs: [],
    key: LS.get("key", ""),
    settings: Object.assign({ model: null, lang: "en", mode: "hybrid", style: "simple", k: 6, verify: true, compress: false }, LS.get("settings", {})),
    chats: LS.get("chats", []),
    chatId: null,
    items: [],
    attachments: [],
    busy: false,
    controller: null,
  };
  const canLLM = () => !!state.key || !!state.health?.server_key;
  // Backend URL. Empty = same origin (local / Render). On Vercel it is set in config.js.
  const API = String(window.PARCHI_API_URL || "").trim().replace(/\/+$/, "");
  const saveSettings = () => LS.set("settings", state.settings);

  async function api(path, { method = "GET", body, form } = {}) {
    const headers = {};
    if (state.key) headers["X-Groq-Key"] = state.key;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const res = await fetch(API + path, { method, headers, body: form || (body !== undefined ? JSON.stringify(body) : undefined) });
    if (!res.ok) {
      let d = res.statusText;
      try { d = (await res.json()).detail || d; } catch { /* not json */ }
      if (res.status === 401) openSettings(true);
      throw new Error(typeof d === "string" ? d : JSON.stringify(d));
    }
    return res.json();
  }

  async function streamSSE(path, init, onEvent) {
    const res = await fetch(API + path, init);
    if (!res.ok) {
      let d = res.statusText;
      try { d = (await res.json()).detail || d; } catch { /* ignore */ }
      if (res.status === 401) openSettings(true);
      throw new Error(d);
    }
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, i); buf = buf.slice(i + 2);
        let ev = "message", data = "";
        frame.split("\n").forEach((l) => { if (l.startsWith("event:")) ev = l.slice(6).trim(); else if (l.startsWith("data:")) data += l.slice(5).trim(); });
        if (data) onEvent(ev, JSON.parse(data));
      }
    }
  }

  // ============================================================ boot data
  async function loadHealth() {
    try { state.health = await api("/api/health"); }
    catch { toast(API ? "Waking up the server… (free hosting can take ~1 min)" : "Can't reach the server."); setTimeout(loadHealth, 8000); return; }
    if (!state.docs.length) loadDocs();
    const h = state.health;
    if (!h.models.includes(state.settings.model)) state.settings.model = h.default_model;
    $("#modelSelect").innerHTML = h.models.map((m) => `<option value="${esc(m)}">${esc(m.replace(/^openai\//, ""))}</option>`).join("");
    renderTop();
    const e = h.embeddings;
    $("#embInfo").textContent = e.backend === "fastembed" ? e.model.split("/").pop() : "⚠ offline embeddings";
  }
  async function loadDocs() {
    try { state.docs = await api("/api/documents"); } catch { return; }
    renderDocs();
    if (state.docs.some((d) => d.status === "indexing" || d.brief_status === "pending")) setTimeout(loadDocs, 2500);
  }

  function renderTop() {
    const s = state.settings;
    $("#modelName").textContent = (s.model || "").replace("openai/", "");
    $("#langLabel").textContent = LANGS[s.lang];
    $("#modeLabel").textContent = MODES[s.mode];
    $("#keyState").textContent = state.key ? "Your Groq key ✓" : state.health?.server_key ? "Server key ✓" : "Add Groq key";
    const h = state.health;
    $("#modelMenu").innerHTML = (h ? `<div class="menu-h">Answer model</div>` + h.models.map((m) => `<button class="menu-item ${m === s.model ? "on" : ""}" data-model="${esc(m)}"><span><b>${esc(m.replace("openai/", ""))}</b><small>${m.includes("120b") ? "Best answers" : m.includes("20b") ? "Fastest" : m === h.vision_model ? "Also reads prescription photos" : ""}</small></span><svg class="tick" viewBox="0 0 24 24"><path d="m5 12 5 5 9-10"/></svg></button>`).join("") : "")
      + `<div class="menu-sep"></div><div class="menu-h">Search strategy</div>` + Object.entries(MODES).map(([k, v]) => `<button class="menu-item ${k === s.mode ? "on" : ""}" data-mode="${k}"><span><b>${v}</b></span><svg class="tick" viewBox="0 0 24 24"><path d="m5 12 5 5 9-10"/></svg></button>`).join("")
      + (h ? `<div class="menu-sep"></div><div class="menu-h">Prescription photos are read by ${esc(h.vision_model)}</div>` : "");
  }
  $("#modelBtn").onclick = (e) => { e.stopPropagation(); $("#modelMenu").hidden = !$("#modelMenu").hidden; };
  document.addEventListener("click", (e) => { if (!e.target.closest(".menu-wrap")) $("#modelMenu").hidden = true; });
  $("#modelMenu").addEventListener("click", (e) => {
    const b = e.target.closest("[data-model],[data-mode]");
    if (!b) return;
    if (b.dataset.model) state.settings.model = b.dataset.model;
    if (b.dataset.mode) state.settings.mode = b.dataset.mode;
    saveSettings(); renderTop(); $("#modelMenu").hidden = true;
  });
  $("#langBtn").onclick = () => {
    const order = ["en", "hi", "hinglish"];
    state.settings.lang = order[(order.indexOf(state.settings.lang) + 1) % 3];
    saveSettings(); renderTop(); toast(`Answers in ${LANGS[state.settings.lang]}`);
  };
  $("#modeChip").onclick = (e) => { e.stopPropagation(); $("#modelMenu").hidden = false; };

  // ============================================================ sidebar & chats
  const app = $("#app");
  const mobile = () => matchMedia("(max-width: 820px)").matches;
  function toggleSidebar(open) {
    if (mobile()) { app.classList.toggle("sb-mobile-open", open); $("#scrim").hidden = !open; }
    else app.classList.toggle("sb-closed", !open);
  }
  $("#sbToggle").onclick = () => toggleSidebar(false);
  $("#sbOpen").onclick = () => toggleSidebar(true);
  $("#scrim").onclick = () => toggleSidebar(false);
  if (LS.get("sbClosed", false) && !mobile()) app.classList.add("sb-closed");

  function renderHistory() {
    const list = $("#history");
    const chats = [...state.chats].sort((a, b) => b.updated - a.updated);
    list.innerHTML = chats.length ? chats.map((c) => `<li class="${c.id === state.chatId ? "on" : ""}" data-id="${c.id}"><button class="h" title="${esc(c.title)}">${esc(c.title)}</button><button class="del" aria-label="Delete chat" title="Delete">×</button></li>`).join("")
      : `<li class="hist-empty">No chats yet</li>`;
  }
  $("#history").addEventListener("click", (e) => {
    const li = e.target.closest("li[data-id]");
    if (!li) return;
    if (e.target.closest(".del")) {
      state.chats = state.chats.filter((c) => c.id !== li.dataset.id);
      LS.set("chats", state.chats);
      api(`/api/sessions/${li.dataset.id}`, { method: "DELETE" }).catch(() => {});
      if (li.dataset.id === state.chatId) newChat(); else renderHistory();
      return;
    }
    openChat(li.dataset.id);
    if (mobile()) toggleSidebar(false);
  });

  function newChat() {
    if (state.busy) state.controller?.abort();
    state.chatId = uid(); state.items = [];
    $("#thread").innerHTML = "";
    $("#main").classList.add("empty");
    clearAttachments();
    renderHistory();
    $("#input").focus();
  }
  $("#newChat").onclick = newChat;
  $("#newChatIcon").onclick = newChat;

  function openChat(id) {
    const c = state.chats.find((x) => x.id === id);
    if (!c) return;
    if (state.busy) state.controller?.abort();
    state.chatId = id;
    state.items = c.items.map((x) => ({ ...x, done: true }));
    $("#thread").innerHTML = "";
    state.items.forEach((it) => { it.el = document.createElement("div"); $("#thread").appendChild(it.el); render(it); });
    $("#main").classList.toggle("empty", !state.items.length);
    renderHistory();
    $("#scroll").scrollTop = $("#scroll").scrollHeight;
  }

  function persist() {
    if (!state.items.length) return;
    const strip = (it) => { const { el, done, controller, file, ...rest } = it; return rest; };
    const firstUser = state.items.find((i) => i.role === "user");
    const title = firstUser ? (firstUser.text || (firstUser.images?.length ? "Prescription photo" : "Chat")) : "Chat";
    const existing = state.chats.find((c) => c.id === state.chatId);
    const entry = { id: state.chatId, title: clip(title.replace(/\s+/g, " "), 60), updated: Date.now(), items: state.items.map(strip) };
    if (existing) Object.assign(existing, entry); else state.chats.push(entry);
    state.chats.sort((a, b) => b.updated - a.updated);
    while (!LS.set("chats", state.chats) && state.chats.length > 1) state.chats.pop(); // drop oldest if storage is full
    renderHistory();
  }

  // ============================================================ composer
  const input = $("#input");
  const autosize = () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 220) + "px"; };
  const updateSend = () => { $("#sendBtn").disabled = !state.busy && !input.value.trim() && !state.attachments.length; };
  input.addEventListener("input", () => { autosize(); updateSend(); });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); } });
  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.busy) { state.controller?.abort(); return; }
    const text = input.value.trim();
    if (state.attachments.length) return readSlip(text);
    if (text) ask(text);
  });
  function setBusy(b) {
    state.busy = b;
    const s = $("#sendBtn");
    s.classList.toggle("stop", b);
    s.innerHTML = b ? `<svg viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none"/></svg>` : `<svg viewBox="0 0 24 24"><path d="M12 19V5m0 0-6 6m6-6 6 6"/></svg>`;
    s.setAttribute("aria-label", b ? "Stop" : "Send");
    updateSend();
  }

  // attachments
  async function thumb(file, max = 360) {
    if (!file.type.startsWith("image/")) return null;
    const url = URL.createObjectURL(file);
    try {
      const img = await new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = url; });
      const s = Math.min(1, max / Math.max(img.width, img.height));
      const c = document.createElement("canvas");
      c.width = Math.round(img.width * s); c.height = Math.round(img.height * s);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      return c.toDataURL("image/jpeg", 0.7);
    } catch { return null; } finally { URL.revokeObjectURL(url); }
  }
  async function addFiles(files) {
    for (const f of [...files]) {
      if (state.attachments.length >= 3) { toast("Up to 3 pages per prescription."); break; }
      if (!(f.type.startsWith("image/") || f.name.toLowerCase().endsWith(".pdf"))) { toast(`${f.name}: use a photo or PDF`); continue; }
      state.attachments.push({ file: f, thumb: await thumb(f), name: f.name });
    }
    renderAttachments();
    input.focus();
  }
  function renderAttachments() {
    $("#attachments").innerHTML = state.attachments.map((a, i) => `<div class="att">${a.thumb ? `<img src="${a.thumb}" alt="">` : "PDF"}<button type="button" data-rm="${i}" aria-label="Remove">×</button></div>`).join("");
    input.placeholder = state.attachments.length ? "Add a note (optional) — e.g. “for my father, 68 years”" : "Ask about any medicine, or attach a prescription photo";
    updateSend();
  }
  function clearAttachments() { state.attachments = []; renderAttachments(); }
  $("#attachments").addEventListener("click", (e) => { const b = e.target.closest("[data-rm]"); if (b) { state.attachments.splice(+b.dataset.rm, 1); renderAttachments(); } });
  $("#attachBtn").onclick = () => $("#fileInput").click();
  $("#scanBtn").onclick = () => { if (mobile()) toggleSidebar(false); $("#fileInput").click(); };
  $("#fileInput").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  input.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])]; if (f.length) { e.preventDefault(); addFiles(f); } });
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) { depth++; $("#drop").hidden = false; } });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("#drop").hidden = true; });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("#drop").hidden = true; if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files); });

  async function loadSample() {
    if (state.busy) return;
    if (mobile()) toggleSidebar(false);
    const blob = await (await fetch("sample-slip.jpg")).blob();
    newChat();
    await addFiles([new File([blob], "sample-prescription.jpg", { type: "image/jpeg" })]);
    readSlip("");
  }
  $("#sampleBtn").onclick = loadSample;
  $("#chips").addEventListener("click", (e) => {
    if (e.target.closest("[data-sample]")) return loadSample();
    const b = e.target.closest("[data-ask]");
    if (b) ask(b.dataset.ask);
  });

  // ============================================================ items
  function push(item) {
    item.el = document.createElement("div");
    $("#thread").appendChild(item.el);
    state.items.push(item);
    $("#main").classList.remove("empty");
    render(item);
    return item;
  }
  const raf = new Set();
  function later(it) { if (raf.has(it)) return; raf.add(it); requestAnimationFrame(() => { raf.delete(it); render(it); stick(); }); }
  let pinned = true;
  $("#scroll").addEventListener("scroll", () => { const s = $("#scroll"); pinned = s.scrollHeight - s.scrollTop - s.clientHeight < 120; });
  const stick = () => { if (pinned) $("#scroll").scrollTop = $("#scroll").scrollHeight; };

  function render(it) {
    if (it.role === "user") it.el.innerHTML = renderUser(it);
    else if (it.kind === "slip") it.el.innerHTML = renderSlip(it);
    else it.el.innerHTML = renderAnswer(it);
  }
  function renderUser(it) {
    return `<div class="msg user">${it.images?.length ? `<div class="u-imgs">${it.images.map((src) => src ? `<img src="${src}" alt="Prescription photo" data-zoom>` : `<div class="att">PDF</div>`).join("")}</div>` : ""}${it.text ? `<div class="bubble">${esc(it.text)}</div>` : ""}</div>`;
  }

  // ---------- answers
  function md(text) {
    if (window.marked && window.DOMPurify) return DOMPurify.sanitize(marked.parse(text, { gfm: true }));
    return text.split(/\n{2,}/).map((p) => `<p>${esc(p).replace(/\n/g, "<br>")}</p>`).join("");
  }
  function decorate(html, n) {
    let skip = 0;
    const used = new Set();
    return html.split(/(<[^>]+>)/g).map((part) => {
      if (part.startsWith("<")) {
        if (/^<(code|pre|a|button)\b/i.test(part)) skip++; else if (/^<\/(code|pre|a|button)>/i.test(part)) skip = Math.max(0, skip - 1);
        return part;
      }
      if (skip) return part;
      part = part.replace(ABBR_RE, (w) => { if (used.has(w)) return w; used.add(w); return `<span class="abbr" data-abbr="${w}">${w}</span>`; });
      return part.replace(/[\[【](\d{1,2}(?:\s*[,，]\s*\d{1,2})*)[\]】]/g, (m, nums) => nums.split(/[,，]/).map((x) => {
        const k = parseInt(x, 10);
        return `<button class="cite${n && (k < 1 || k > n) ? " bad" : ""}" data-n="${k}" type="button">${k}</button>`;
      }).join(""));
    }).join("");
  }
  function badge(kind, label, pct, text) {
    return `<button class="badge" data-panel="${kind}">${label}${pct != null ? `<span class="bar"><i style="width:${pct}%"></i></span>` : ""}<b>${text}</b></button>`;
  }
  function renderAnswer(it) {
    const ans = (it.answer || "").trim();
    let body;
    if (ans.startsWith(NOT_FOUND) || it.abstained) {
      body = `<div class="notfound"><b>Not in Parchi’s library</b>${esc(ans.replace(NOT_FOUND, "").replace(/^[.:\s]+/, "")) || "The sources don't cover this."}<br>Please ask your pharmacist or doctor — or add a leaflet in the Medicine library.</div>`;
    } else if (ans) {
      body = `<div class="ai-body ${it.done ? "" : "streaming"}">${decorate(md(ans), (it.sources || []).length)}</div>`;
    } else if (!it.done) {
      const last = it.steps?.[it.steps.length - 1];
      body = `<div class="thinking"><span class="dot-pulse"></span>${last?.status === "running" ? `Using ${esc(last.name.replace("Tool · ", ""))}…` : (it.sources || []).length ? "Writing…" : "Searching medicine library…"}</div>`;
    } else body = "";
    if (it.error) body += `<div class="err" style="margin-top:8px">${esc(it.error)}</div>`;

    let tools = "";
    if (it.done && (ans || it.error)) {
      const badges = [];
      if (it.grounding?.claims) { const p = Math.round(it.grounding.score * 100); badges.push(badge("claims", "Claims", p, `${p}%`)); }
      if (it.numbers?.checked) { const p = Math.round((it.numbers.found / it.numbers.checked) * 100); badges.push(badge("numbers", "Numbers", p, `${it.numbers.found}/${it.numbers.checked}`)); }
      const tok = it.usage ? it.usage.input_tokens + it.usage.output_tokens : 0;
      tools = `<div class="tools">
        <button class="tool" data-a="copy" title="Copy">${I.copy}</button>
        <button class="tool ${it.rating === 1 ? "on" : ""}" data-a="up" title="Helpful">${I.up}</button>
        <button class="tool ${it.rating === -1 ? "on" : ""}" data-a="down" title="Not helpful">${I.down}</button>
        <button class="tool" data-a="retry" title="Regenerate">${I.retry}</button>
        ${(it.sources || []).length ? `<button class="tool ${it.panel === "sources" ? "on" : ""}" data-panel="sources">${I.book}${it.sources.length} sources</button>` : ""}
        <button class="tool ${it.panel === "trace" ? "on" : ""}" data-panel="trace" title="How this answer was made">${I.trace}</button>
        ${badges.join("")}
        <span class="stat">${[fmtMs(it.totalMs), tok ? tok.toLocaleString() + " tok" : ""].filter(Boolean).join(" · ")}</span></div>`;
    } else if (!it.done && ans && it.verify) {
      tools = `<div class="tools"><span class="badge pending"><span class="spin" style="width:10px;height:10px"></span>Checking claims</span></div>`;
    }
    let panel = "";
    if (it.panel === "sources") panel = sourcesPanel(it.sources, new Set(it.cited || []), it.q);
    if (it.panel === "claims" && it.grounding?.claims) panel = `<div class="panel"><div class="panel-h">Each claim checked against the sources</div>${it.grounding.claims.map((c) => `<div class="claim"><span class="verdict ${c.verdict}">${c.verdict}</span><span>${esc(c.claim)} ${(c.sources || []).map((n) => `<button class="cite" data-n="${n}" type="button">${n}</button>`).join("")}</span></div>`).join("")}</div>`;
    if (it.panel === "numbers" && it.numbers) panel = `<div class="panel"><div class="panel-h">Every number matched against the sources</div>${it.numbers.items.map((n) => `<div class="claim"><span class="verdict ${n.found ? "supported" : "calc"}">${n.found ? "in source" : "not verbatim"}</span><span><b class="mono">${esc(n.value)}</b> ${n.found ? n.sources.map((s) => `<button class="cite" data-n="${s}" type="button">${s}</button>`).join("") : '<span class="muted">calculated or not found — double-check</span>'}</span></div>`).join("")}</div>`;
    if (it.panel === "trace") panel = tracePanel(it);
    const fu = it.done && (it.followups || []).length ? `<div class="followups">${it.followups.map((q) => `<button class="fu" data-ask="${esc(q)}">${I.arrow}${esc(q)}</button>`).join("")}</div>` : "";
    return `<div class="msg ai">${body}${tools}${panel}${fu}</div>`;
  }
  function sourcesPanel(sources, cited, q) {
    const terms = [...new Set(((q || "").toLowerCase().match(/[a-z]{4,}/g) || []))].slice(0, 8);
    const hl = (t) => { let h = esc(t); if (terms.length) h = h.replace(new RegExp(`\\b(${terms.map(reEsc).join("|")})\\w*`, "gi"), "<mark>$&</mark>"); return h; };
    return `<div class="panel"><div class="panel-h">Sources</div>${sources.map((s) => `<div class="src ${cited.size && !cited.has(s.cite) ? "unused" : ""}" data-cite="${s.cite}">
      <div class="src-h"><span class="n">${s.cite}</span><b>${esc(s.locator || s.title)}</b><span>${esc(s.title)}</span>
      <em>${s.scores?.vector != null ? "sem " + s.scores.vector.toFixed(2) + " · " : ""}${s.scores?.keyword != null ? "kw " + s.scores.keyword.toFixed(2) : ""}</em></div>
      <p>${hl(s.text)}</p></div>`).join("")}</div>`;
  }
  function tracePanel(it) {
    const rows = (it.steps || []).map((s) => {
      let extra = "";
      if (s.name === "Query rewrite" && s.changed) extra = `<span class="qq">→ “${esc(s.query)}”</span>`;
      if (s.queries?.length) extra = s.queries.map((q) => `<span class="qq">• ${esc(q)}</span>`).join("");
      if (s.hypothetical) extra = `<span class="qq">${esc(clip(s.hypothetical, 220))}</span>`;
      const info = [s.found != null ? `${s.found} found` : "", s.before != null ? `${s.before}→${s.after} kept` : "", s.model ? s.model.replace("openai/", "") : "", s.legibility ? `handwriting: ${s.legibility}` : ""].filter(Boolean).join(" · ");
      return `<div><span>${esc(s.name)}${info ? ` <span class="muted">· ${esc(info)}</span>` : ""}</span><span>${s.status === "running" ? "…" : fmtMs(s.ms)}</span></div>${extra}`;
    }).join("");
    const u = it.usage;
    return `<div class="panel"><div class="panel-h">How this answer was made</div><div class="trace">${rows}${u ? `<div><span>LLM calls · tokens in/out</span><span>${u.llm_calls} · ${u.input_tokens.toLocaleString()}/${u.output_tokens.toLocaleString()}</span></div>` : ""}</div></div>`;
  }

  async function ask(text, retryOf = null) {
    if (state.busy) return;
    if (!canLLM()) return openSettings(true);
    input.value = ""; autosize();
    if (!retryOf) push({ role: "user", text });
    const s = state.settings;
    const it = push({ role: "ai", kind: "answer", q: text, answer: "", sources: [], steps: [], cited: [], verify: s.verify, done: false });
    setBusy(true); pinned = true; stick();
    state.controller = new AbortController();
    const style = s.style + (s.lang === "hi" ? "" : "");
    try {
      await streamSSE("/api/chat", {
        method: "POST", signal: state.controller.signal,
        headers: { "Content-Type": "application/json", ...(state.key ? { "X-Groq-Key": state.key } : {}) },
        body: JSON.stringify({ question: text, session_id: state.chatId, mode: s.mode === "agent" ? "hybrid" : s.mode, agent: s.mode === "agent",
          k: s.k, compress: s.compress, verify: s.verify, style, lang: s.lang, model: s.model }),
      }, (ev, d) => {
        if (ev === "step") { const ex = d.id && it.steps.find((x) => x.id === d.id); if (ex) Object.assign(ex, d); else it.steps.push(d); }
        if (ev === "sources") it.sources = d;
        if (ev === "token") it.answer += d.t;
        if (ev === "reset") it.answer = "";
        if (ev === "answer_meta") { it.cited = d.cited; it.abstained = d.abstained; }
        if (ev === "numbers") it.numbers = d;
        if (ev === "grounding") it.grounding = d;
        if (ev === "followups") it.followups = d;
        if (ev === "done") { it.usage = d.usage; it.totalMs = d.total_ms; }
        if (ev === "error") it.error = d.message;
        later(it);
      });
    } catch (err) {
      if (err.name !== "AbortError") it.error = err.message; else if (!it.answer) it.error = "Stopped.";
    }
    it.done = true; setBusy(false); render(it); stick(); persist();
  }

  // ---------- prescription slip
  const SLOT_NAMES = { morning: "Morning", afternoon: "Afternoon", evening: "Evening", night: "Night" };
  const frac = (v) => (v === 0.5 ? "½" : v === 0.25 ? "¼" : v === 0.75 ? "¾" : Number.isInteger(v) ? String(v) : String(v));

  function slotsHTML(sch) {
    const showEvening = sch.slots.evening > 0;
    return `<span class="slots">${Object.entries(SLOT_NAMES).filter(([k]) => k !== "evening" || showEvening).map(([k, label]) => {
      const v = sch.slots[k] || 0;
      return `<span class="slot ${v ? "on" : ""}"><b>${v ? frac(v) : "–"}</b>${label}</span>`;
    }).join("")}</span>`;
  }

  function renderSlip(it) {
    if (!it.slip) {
      const steps = (it.steps || []).map((s) => `<div class="${s.status === "running" ? "" : "ok"}">${s.status === "running" ? '<span class="spin"></span>' : ""}${esc(s.name)}${s.status === "running" ? "…" : ` <small>${fmtMs(s.ms)}</small>`}</div>`).join("");
      return `<div class="msg ai"><div class="steps">${steps || '<div><span class="spin"></span>Uploading…</div>'}</div>${it.error ? `<div class="err" style="margin-top:10px">${esc(it.error)}</div>` : ""}</div>`;
    }
    const { meta, items } = it.slip;
    if (!items.length) {
      return `<div class="msg ai"><div class="notrx"><b>${meta.is_prescription === false ? "This doesn't look like a prescription." : "I couldn't find any medicines on this slip."}</b><br>
        Try a clearer photo: flat on a table, good light, the whole slip in frame, no shadow. ${meta.unreadable?.length ? `<br><span class="muted">Unreadable: ${esc(meta.unreadable.join("; "))}</span>` : ""}</div></div>`;
    }
    const ex = it.explain || {};
    const exBy = Object.fromEntries((ex.medicines || []).map((m) => [m.index, m]));
    const metaBits = [["Doctor", meta.doctor], ["Clinic", meta.clinic], ["Patient", meta.patient], ["Age/Sex", meta.age_sex], ["Date", meta.date], ["Complaint", meta.diagnosis]]
      .filter(([, v]) => v).map(([k, v]) => `<span>${k}: <b>${esc(v)}</b></span>`).join("");
    const legib = { good: "Clear handwriting", fair: "Handwriting partly unclear", poor: "Hard-to-read handwriting" }[meta.legibility] || "";
    const meds = items.map((x, i) => {
      const r = x.read, sch = x.schedule, mt = x.match, ref = mt.reference, e = exBy[i + 1];
      const low = r.confidence === "low" || mt.status !== "matched";
      const conf = r.confidence === "high" ? `<span class="tag">clearly read</span>` : r.confidence === "medium" ? `<span class="tag dash">probably</span>` : `<span class="tag solid">unclear — confirm</span>`;
      let ident;
      if (ref && mt.status === "matched") ident = `→ <b>${esc(ref.brand)}</b> <span class="gen">· ${esc(ref.generic)} · ${esc(ref.class)}</span>`;
      else if (ref) ident = `→ possibly <b>${esc(ref.brand)}</b> <span class="gen">· ${esc(ref.generic)}</span> — <b>confirm the name with your pharmacist</b>`;
      else ident = `<span class="gen">Not in Parchi’s built-in reference — ask your pharmacist what this is.</span>`;
      const written = [r.strength && !r.name_as_written.includes(r.strength) ? r.strength : "", r.dosage, r.timing, r.duration, r.notes].filter(Boolean).join("  ·  ");
      const tags = [sch.food ? `<span class="tag">${esc(sch.food)}</span>` : "", sch.duration ? `<span class="tag">${esc(sch.duration)}</span>` : "", sch.as_needed ? `<span class="tag solid">Only when needed</span>` : "", sch.weekly ? `<span class="tag solid">Once a week</span>` : ""].join("");
      const alts = [...new Set([...(r.alternatives || []), ...(mt.lookalikes || [])])].filter((a) => a && a !== ref?.brand).slice(0, 3);
      const cites = (e?.sources || []).map((n) => `<button class="cite" data-n="${n}" type="button">${n}</button>`).join("");
      return `<div class="med ${low ? "low" : ""}">
        <div class="med-top"><span class="med-n">${i + 1}</span><div class="med-main">
          <div class="med-name">${esc(r.name_as_written)} ${conf}</div>
          <div class="med-id">${ident}</div>
          ${written ? `<div class="med-written">Written: ${esc(written)}</div>` : ""}
          <div class="dose">${sch.decoded && !sch.as_needed && !sch.weekly ? slotsHTML(sch) : ""}${tags}${!sch.decoded ? `<span class="tag dash">Dose not clear — ask the pharmacist</span>` : ""}</div>
          ${alts.length ? `<div class="alt">${I.warn.replace("<svg", '<svg style="width:14px;height:14px;vertical-align:-2px"')} Could also be / looks similar to: <b>${alts.map(esc).join(", ")}</b> — make sure you get the right one.</div>` : ""}
          ${e ? `<details class="med-more"><summary>What is it for? Side effects & cautions</summary><dl class="facts">
            <dt>Used for</dt><dd>${esc(e.purpose)} ${cites}</dd>
            <dt>How to take</dt><dd>${esc(e.how_to_take)}</dd>
            <dt>Side effects</dt><dd>${esc(e.side_effects)}</dd>
            <dt>Be careful</dt><dd>${esc(e.cautions)}</dd></dl></details>` : !it.done ? `<div class="med-written"><span class="spin" style="width:10px;height:10px"></span> Looking up…</div>` : ""}
        </div></div></div>`;
    }).join("");
    const extra = (meta.tests?.length || meta.advice?.length) ? `<div class="rx-extra">${meta.tests?.length ? `<h4>Tests advised</h4><ul>${meta.tests.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}${meta.advice?.length ? `<h4>Doctor’s advice</h4><ul>${meta.advice.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}</div>` : "";
    const acts = it.done ? `<div class="rx-acts">
      <button class="btn dark" data-rx="chart">${I.chart}Daily dose chart</button>
      <button class="btn" data-rx="copy">${I.copy}Copy medicine list</button>
      <button class="btn" data-rx="ask">${I.ask}Ask about these medicines</button>
      ${(ex.sources || []).length ? `<button class="btn" data-panel="sources">${I.book}${ex.sources.length} sources</button>` : ""}
      <button class="btn" data-panel="trace">${I.trace}How it was read</button></div>` : "";
    let panel = "";
    if (it.panel === "sources" && ex.sources) panel = `<div style="padding:0 18px 16px">${sourcesPanel(ex.sources, new Set(), items.map((x) => x.read.likely_name).join(" "))}</div>`;
    if (it.panel === "trace") panel = `<div style="padding:0 18px 16px">${tracePanel(it)}</div>`;
    return `<div class="msg ai"><div class="rx">
      <div class="rx-h"><h3>Your prescription ${legib ? `<span class="tag ${meta.legibility === "good" ? "" : "dash"}">${legib}</span>` : ""}</h3>${metaBits ? `<div class="rx-meta">${metaBits}</div>` : ""}</div>
      <div class="rx-warn">${I.warn}<span><b>Read by AI from a photo.</b> Show this to your pharmacist and confirm every medicine name and dose before buying or taking it. Parchi never changes what your doctor wrote.</span></div>
      ${ex.summary ? `<p class="rx-sum">${esc(ex.summary)}</p>` : !it.done ? `<p class="rx-sum muted"><span class="spin"></span> Explaining in simple words…</p>` : ""}
      ${meds}${extra}${acts}${panel}</div>${it.error ? `<div class="err" style="margin-top:8px">${esc(it.error)}</div>` : ""}</div>`;
  }

  async function readSlip(note) {
    if (state.busy) return;
    if (!canLLM()) return openSettings(true);
    const atts = state.attachments.slice();
    clearAttachments(); input.value = ""; autosize();
    push({ role: "user", text: note, images: atts.map((a) => a.thumb) });
    const it = push({ role: "ai", kind: "slip", steps: [], done: false, slip: null, explain: null });
    setBusy(true); pinned = true; stick();
    state.controller = new AbortController();
    const form = new FormData();
    atts.forEach((a) => form.append("files", a.file, a.name));
    form.append("session_id", state.chatId);
    form.append("note", note);
    form.append("lang", state.settings.lang);
    try {
      await streamSSE("/api/slip", { method: "POST", signal: state.controller.signal, headers: state.key ? { "X-Groq-Key": state.key } : {}, body: form }, (ev, d) => {
        if (ev === "step") { const ex = d.id && it.steps.find((x) => x.id === d.id); if (ex) Object.assign(ex, d); else it.steps.push(d); }
        if (ev === "slip") it.slip = d;
        if (ev === "explain") it.explain = d;
        if (ev === "done") { it.usage = d.usage; it.totalMs = d.total_ms; }
        if (ev === "error") it.error = d.message;
        later(it);
      });
    } catch (err) {
      it.error = err.name === "AbortError" ? "Stopped." : err.message;
    }
    it.done = true; setBusy(false); render(it); stick(); persist();
  }

  // ---------- thread interactions
  const itemOf = (el) => state.items.find((x) => x.el && x.el.contains(el));
  $("#thread").addEventListener("click", (e) => {
    const it = itemOf(e.target);
    if (!it) return;
    const z = e.target.closest("[data-zoom]");
    if (z) { const lb = document.createElement("div"); lb.className = "lightbox"; lb.innerHTML = `<img src="${z.src}" alt="">`; lb.onclick = () => lb.remove(); document.body.appendChild(lb); return; }
    const c = e.target.closest(".cite");
    if (c) {
      const src = sourcesOf(it).find((s) => s.cite === +c.dataset.n);
      if (src) openSource(src);
      return;
    }
    const q = e.target.closest("[data-ask]");
    if (q) return ask(q.dataset.ask);
    const p = e.target.closest("[data-panel]");
    if (p) { it.panel = it.panel === p.dataset.panel ? null : p.dataset.panel; render(it); return; }
    const rx = e.target.closest("[data-rx]")?.dataset.rx;
    if (rx === "chart") return openChart(it);
    if (rx === "copy") return navigator.clipboard?.writeText(slipPlain(it)).then(() => toast("Medicine list copied"));
    if (rx === "ask") { input.placeholder = "e.g. Can I take medicine 2 with milk? What if I miss a dose?"; input.focus(); return; }
    const a = e.target.closest("[data-a]")?.dataset.a;
    if (a === "copy") navigator.clipboard?.writeText(it.answer).then(() => toast("Copied"));
    if (a === "retry") ask(it.q, true);
    if (a === "up" || a === "down") {
      it.rating = a === "up" ? 1 : -1; render(it); persist();
      api("/api/feedback", { method: "POST", body: { session_id: state.chatId, question: it.q || "", answer: it.answer || "", rating: it.rating, mode: state.settings.mode } }).catch(() => {});
      toast("Thanks for the feedback");
    }
  });
  const sourcesOf = (it) => (it.kind === "slip" ? it.explain?.sources : it.sources) || [];

  async function openSource(src) {
    if (src.doc_id === "slip") { $("#chunkTitle").textContent = "Your prescription (as read by AI)"; $("#chunkList").innerHTML = `<div class="chunk">${esc(src.text)}</div>`; $("#chunkDlg").showModal(); return; }
    $("#chunkTitle").textContent = src.locator || src.title;
    $("#chunkList").innerHTML = `<div class="chunk focus"><small>${esc(src.title)} · ${esc(src.locator || "")}</small>${esc(src.text)}</div>`;
    $("#chunkDlg").showModal();
  }

  // popovers
  const pop = $("#pop");
  function showPop(anchor, html) {
    pop.innerHTML = html; pop.hidden = false;
    const r = anchor.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = Math.max(12, Math.min(innerWidth - w - 12, r.left + r.width / 2 - w / 2)) + "px";
    pop.style.top = (r.top - h - 10 > 10 ? r.top - h - 10 : r.bottom + 10) + "px";
  }
  document.addEventListener("mouseover", (e) => {
    const ab = e.target.closest(".abbr");
    if (ab) return showPop(ab, `<b>${ab.dataset.abbr}</b><p>${esc(ABBR[ab.dataset.abbr])}</p>`);
    const c = e.target.closest(".cite");
    if (!c) return;
    const it = itemOf(c);
    const s = it && sourcesOf(it).find((x) => x.cite === +c.dataset.n);
    if (s) showPop(c, `<b>[${s.cite}] ${esc(s.locator || s.title)}</b><p>${esc(s.text.slice(0, 480))}</p>`);
  });
  document.addEventListener("mouseout", (e) => { if (e.target.closest(".cite, .abbr")) pop.hidden = true; });

  // dose chart / plain text
  function slipPlain(it) {
    const lines = ["Prescription (read by AI — confirm with pharmacist)"];
    (it.slip?.items || []).forEach((x, i) => {
      const r = x.read, s = x.schedule, ref = x.match.status === "matched" ? x.match.reference : null;
      lines.push(`${i + 1}. ${r.name_as_written}${ref ? ` (${ref.generic})` : ""} — ${s.label || r.dosage || "dose not clear"}${s.food ? ", " + s.food.toLowerCase() : ""}${s.duration ? ", " + s.duration : ""}`);
    });
    return lines.join("\n");
  }
  function openChart(it) {
    const rows = it.slip?.items || [];
    const evening = rows.some((x) => x.schedule.slots.evening > 0);
    const cols = ["morning", "afternoon", ...(evening ? ["evening"] : []), "night"];
    const meta = it.slip.meta;
    $("#chartBody").innerHTML = `${meta.patient || meta.date ? `<p class="muted" style="margin:0 0 8px">${esc([meta.patient, meta.date && "Prescribed " + meta.date].filter(Boolean).join(" · "))}</p>` : ""}
      <table class="chart"><thead><tr><th>Medicine</th>${cols.map((c) => `<th>${SLOT_NAMES[c]}</th>`).join("")}<th>Food</th><th>For</th></tr></thead><tbody>
      ${rows.map((x) => {
        const s = x.schedule, r = x.read, ref = x.match.status === "matched" ? x.match.reference : null;
        const special = s.as_needed && !s.per_day ? "Only when needed" : s.weekly ? "Once a week" : !s.decoded ? (r.dosage || "Ask pharmacist") : null;
        return `<tr><td><b>${esc(r.name_as_written)}</b>${ref ? `<br><small class="muted">${esc(ref.generic)}</small>` : ""}</td>
          ${special ? `<td colspan="${cols.length}">${esc(special)}</td>` : cols.map((c) => `<td class="${s.slots[c] ? "on" : ""}">${s.slots[c] ? frac(s.slots[c]) : ""}</td>`).join("")}
          <td>${esc(s.food || r.timing || "")}</td><td>${esc(s.duration || r.duration || "")}</td></tr>`;
      }).join("")}</tbody></table>`;
    $("#chartDlg").showModal();
  }
  $("#printChart").onclick = () => window.print();

  // ============================================================ dialogs
  $$("[data-close]").forEach((b) => (b.onclick = () => b.closest("dialog").close()));
  function openSettings(needKey = false) {
    const s = state.settings;
    $("#keyInput").value = state.key;
    $("#modelSelect").value = s.model || "";
    $("#langSelect").value = s.lang; $("#modeSelect").value = s.mode; $("#styleSelect").value = s.style;
    $("#kRange").value = s.k; $("#kVal").textContent = s.k;
    $("#verifyToggle").checked = s.verify; $("#compressToggle").checked = s.compress;
    if (!$("#settingsDlg").open) $("#settingsDlg").showModal();
    if (needKey && !canLLM()) { $("#keyHelp").innerHTML = `<b>Add a Groq API key to start.</b> It's free: <a href="https://console.groq.com/keys" target="_blank" rel="noopener">console.groq.com/keys</a>`; setTimeout(() => $("#keyInput").focus(), 50); }
  }
  $("#settingsBtn").onclick = () => openSettings();
  $("#kRange").oninput = (e) => ($("#kVal").textContent = e.target.value);
  $("#saveSettings").onclick = () => {
    state.key = $("#keyInput").value.trim(); LS.set("key", state.key);
    Object.assign(state.settings, { model: $("#modelSelect").value, lang: $("#langSelect").value, mode: $("#modeSelect").value, style: $("#styleSelect").value,
      k: +$("#kRange").value, verify: $("#verifyToggle").checked, compress: $("#compressToggle").checked });
    saveSettings(); renderTop(); $("#settingsDlg").close(); toast("Saved");
  };
  $("#clearChats").onclick = () => {
    if (!confirm("Delete all chats from this browser?")) return;
    state.chats.forEach((c) => api(`/api/sessions/${c.id}`, { method: "DELETE" }).catch(() => {}));
    state.chats = []; LS.set("chats", []); newChat(); $("#settingsDlg").close();
  };

  // library
  function renderDocs() {
    $("#docList").innerHTML = state.docs.map((d) => `<li data-id="${d.id}"><div class="d-main"><b>${esc(d.name)}</b>
      <small>${d.status === "ready" ? `${d.chunks} passages${d.source === "builtin" ? " · built-in" : ""}` : d.status === "indexing" ? "indexing…" : esc(d.error || "failed")}${d.brief?.summary ? " — " + esc(clip(d.brief.summary, 110)) : ""}</small></div>
      ${d.source === "builtin" ? "" : `<button class="text-btn" data-del>Remove</button>`}</li>`).join("") || `<li class="muted">Nothing yet.</li>`;
  }
  $("#libBtn").onclick = () => { if (mobile()) toggleSidebar(false); loadDocs(); $("#libDlg").showModal(); };
  $("#docList").addEventListener("click", async (e) => {
    const li = e.target.closest("li[data-id]");
    if (!li || !e.target.closest("[data-del]")) return;
    await api(`/api/documents/${li.dataset.id}`, { method: "DELETE" }).catch((err) => toast(err.message));
    loadDocs();
  });
  $("#docInput").addEventListener("change", async (e) => {
    const form = new FormData();
    [...e.target.files].forEach((f) => form.append("files", f));
    e.target.value = "";
    toast("Adding to library…");
    try {
      const out = await api("/api/documents/upload", { method: "POST", form });
      out.forEach((d) => toast(d.status === "error" ? `${d.name}: ${d.error}` : `Added ${d.name}`));
    } catch (err) { toast(err.message); }
    loadDocs();
  });
  $("#urlForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try { const d = await api("/api/documents/url", { method: "POST", body: { url: $("#urlInput").value } }); toast(d.status === "error" ? d.error : "Page added"); $("#urlInput").value = ""; }
    catch (err) { toast(err.message); }
    loadDocs();
  });

  // export
  $("#exportBtn").onclick = () => {
    if (!state.items.length) return toast("Nothing to export yet.");
    const out = ["# Parchi chat", `_${new Date().toLocaleString()} — not medical advice; confirm with your pharmacist or doctor._`, ""];
    state.items.forEach((it) => {
      if (it.role === "user") out.push(`**You:** ${it.text || "(prescription photo)"}`, "");
      else if (it.kind === "slip" && it.slip) out.push("**Parchi:**", "```", slipPlain(it), "```", it.explain?.summary || "", "");
      else if (it.answer) out.push(`**Parchi:** ${it.answer}`, "", ...(it.sources || []).filter((s) => !(it.cited || []).length || it.cited.includes(s.cite)).map((s) => `- [${s.cite}] ${s.locator || s.title}`), "");
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([out.join("\n")], { type: "text/markdown" }));
    a.download = `parchi-${new Date().toISOString().slice(0, 10)}.md`;
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  // ============================================================ boot
  newChat();
  loadHealth();
  loadDocs();
  window.addEventListener("beforeunload", () => LS.set("sbClosed", app.classList.contains("sb-closed")));
})();
