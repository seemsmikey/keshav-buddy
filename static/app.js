const appShellEl = document.getElementById("appShell");
const sidebarBackdropEl = document.getElementById("sidebarBackdrop");
const sidebarToggleBtnEl = document.getElementById("sidebarToggleBtn");
const sidebarCloseBtnEl = document.getElementById("sidebarCloseBtn");
const newChatBtnEl = document.getElementById("newChatBtn");
const quickPromptsEl = document.getElementById("quickPrompts");
const sidebarFaqsEl = document.getElementById("sidebarFaqs");
const statusCardEl = document.getElementById("statusCard");
const backendNameEl = document.getElementById("backendName");
const embedTagEl = document.getElementById("embedTag");
const chatModelNameEl = document.getElementById("chatModelName");
const embedModelNameEl = document.getElementById("embedModelName");
const indexCountEl = document.getElementById("indexCount");

const themeToggleEl = document.getElementById("themeToggle");
const themeLabelEl = document.getElementById("themeLabel");
const ragToggleEl = document.getElementById("ragToggle");
const modeTitleEl = document.getElementById("modeTitle");
const modeBadgeEl = document.getElementById("modeBadge");
const modeNameEl = document.getElementById("modeName");
const modeHintEl = document.getElementById("modeHint");

const workspaceEl = document.getElementById("workspace");
const welcomeStateEl = document.getElementById("welcomeState");
const welcomeCardsEl = document.getElementById("welcomeCards");
const chatEl = document.getElementById("chat");
const chipsEl = document.getElementById("chips");
const formEl = document.getElementById("composer");
const inputEl = document.getElementById("input");
const sendEl = document.getElementById("send");
const scrollBtnEl = document.getElementById("scrollBtn");
const msgTemplate = document.getElementById("msgTemplate");

const THEME_STORAGE_KEY = "keshav_buddy_theme";
let busy = false;
let useRagMode = true;

const SEND_ICON =
  '<svg viewBox="0 0 24 24" width="19" height="19" aria-hidden="true">' +
  '<path d="M3.4 20.4l17.45-7.48a1 1 0 0 0 0-1.84L3.4 3.6a1 1 0 0 0-1.39 1.1l1.3 6.05 10.03 1.25-10.03 1.25-1.3 6.05a1 1 0 0 0 1.39 1.1z" fill="currentColor"/></svg>';

const SHIELD_ICON =
  '<svg class="refusal-icon" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">' +
  '<path d="M12 2l7 3v6c0 5.25-3.4 9.74-7 11-3.6-1.26-7-5.75-7-11V5l7-3zm0 6v5m0 3.5h.01" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';

/* Theme & Sidebar */
function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  if (themeLabelEl) themeLabelEl.textContent = next === "dark" ? "Dark" : "Light";
  if (themeToggleEl) {
    themeToggleEl.setAttribute(
      "aria-label",
      next === "dark" ? "Switch to light mode" : "Switch to dark mode",
    );
  }
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

function initTheme() {
  let saved = "light";
  try {
    saved = localStorage.getItem(THEME_STORAGE_KEY) || "light";
  } catch {
    saved = "light";
  }
  applyTheme(saved);
}

function isMobileViewport() {
  return window.matchMedia("(max-width: 900px)").matches;
}

function closeMobileSidebar() {
  appShellEl.classList.remove("sidebar-open");
  if (sidebarBackdropEl) sidebarBackdropEl.hidden = true;
  if (sidebarToggleBtnEl && isMobileViewport()) {
    sidebarToggleBtnEl.setAttribute("aria-expanded", "false");
  }
}

function toggleSidebar() {
  if (isMobileViewport()) {
    const opening = !appShellEl.classList.contains("sidebar-open");
    appShellEl.classList.toggle("sidebar-open", opening);
    if (sidebarBackdropEl) sidebarBackdropEl.hidden = !opening;
    sidebarToggleBtnEl.setAttribute("aria-expanded", String(opening));
  } else {
    const collapsed = appShellEl.classList.toggle("sidebar-collapsed");
    sidebarToggleBtnEl.setAttribute("aria-expanded", String(!collapsed));
  }
}

/* Formatting & Markdown */
function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderInline(text) {
  return escapeHtml(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/(^|[\s>])(https?:\/\/[^\s<]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
}

function splitTableRow(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const cells = splitTableRow(line);
  return cells.length > 1 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function formatAnswer(text) {
  const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
  const output = [];
  let paragraph = [];
  let listType = null;
  let listItems = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      output.push(`<p>${paragraph.map(renderInline).join(" ")}</p>`);
      paragraph = [];
    }
  };
  const flushList = () => {
    if (listItems.length) {
      output.push(`<${listType}>${listItems.map((item) => `<li>${renderInline(item)}</li>`).join("")}</${listType}>`);
      listItems = [];
      listType = null;
    }
  };

  for (let index = 0; index < lines.length;) {
    const line = lines[index];
    const trimmed = line.trim();

    if (/^```/.test(trimmed)) {
      flushParagraph();
      flushList();
      const codeLines = [];
      index += 1;
      while (index < lines.length && !/^```/.test(lines[index].trim())) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      output.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
      continue;
    }

    if (index + 1 < lines.length && trimmed.includes("|") && isTableSeparator(lines[index + 1])) {
      flushParagraph();
      flushList();
      const headers = splitTableRow(trimmed);
      index += 2;
      const rows = [];
      while (index < lines.length && lines[index].trim().includes("|")) {
        rows.push(splitTableRow(lines[index]));
        index += 1;
      }
      const head = headers.map((cell) => `<th>${renderInline(cell)}</th>`).join("");
      const body = rows.map((row) => {
        const cells = headers.map((_, cellIndex) => `<td>${renderInline(row[cellIndex] || "")}</td>`).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      output.push(`<div class="markdown-table-wrap"><table class="markdown-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`);
      continue;
    }

    const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      flushList();
      const level = heading[1].length;
      output.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    const bullet = trimmed.match(/^[-*]\s+(.*)$/);
    const numbered = trimmed.match(/^\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      flushParagraph();
      const wantedList = bullet ? "ul" : "ol";
      if (listType && listType !== wantedList) flushList();
      listType = wantedList;
      listItems.push(bullet ? bullet[1] : numbered[1]);
      index += 1;
      continue;
    }

    if (!trimmed) {
      flushParagraph();
      flushList();
      index += 1;
      continue;
    }

    flushList();
    paragraph.push(trimmed);
    index += 1;
  }

  flushParagraph();
  flushList();
  return output.join("") || "<p></p>";
}

/* Chat View Helpers */
function atBottom() {
  return workspaceEl.scrollHeight - workspaceEl.scrollTop - workspaceEl.clientHeight < 90;
}

function scrollToBottom(force) {
  if (force || atBottom()) workspaceEl.scrollTop = workspaceEl.scrollHeight;
}

function showChatView() {
  if (welcomeStateEl) welcomeStateEl.hidden = true;
  chatEl.hidden = false;
}

function resetToWelcome() {
  if (busy) return;
  chatEl.innerHTML = "";
  chatEl.hidden = true;
  if (welcomeStateEl) welcomeStateEl.hidden = false;
  scrollBtnEl.hidden = true;
  closeMobileSidebar();
  inputEl.focus();
}

function addMessage(role, html) {
  showChatView();
  const node = msgTemplate.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  const avatar = node.querySelector(".avatar");
  const bubble = node.querySelector(".bubble");

  if (role === "bot") {
    avatar.classList.add("bot-avatar");
    avatar.textContent = "KMV";
  } else {
    avatar.classList.add("user-avatar");
    avatar.textContent = "You";
  }

  if (html !== undefined) bubble.innerHTML = html;
  chatEl.appendChild(node);
  scrollToBottom(true);
  return bubble;
}

function typingHtml() {
  return '<span class="typing" aria-label="Thinking"><i></i><i></i><i></i></span>';
}

function providerLabel(provider) {
  if (provider === "ollama" || provider === "Offline Qwen") return "Offline Qwen";
  if (provider === "gemini" || provider === "Gemini") return "Gemini";
  if (provider === "groq" || provider === "Groq" || provider === "cloud") return "Groq";
  return provider || "Connected";
}

function updateProvider(provider) {
  if (backendNameEl) backendNameEl.textContent = providerLabel(provider);
}

function updateMode() {
  const modeName = useRagMode ? "Grounded · Official Records" : "Standalone LLM · Unverified";
  const state = useRagMode ? "ON" : "OFF";
  ragToggleEl.setAttribute("aria-checked", String(useRagMode));
  ragToggleEl.setAttribute("aria-label", `RAG Mode: ${state} (${modeName})`);
  modeTitleEl.textContent = `RAG Mode: ${state}`;
  if (modeBadgeEl) modeBadgeEl.textContent = state;
  modeNameEl.textContent = modeName;
  if (modeHintEl) {
    modeHintEl.textContent = useRagMode
      ? "Grounded answers cite indexed college documents and attach verified page previews."
      : "Standalone LLM answers are not grounded in college records; verify college-specific claims.";
  }
}

/* Badges, Refusal Detection & Citations */
function parseRefusalAnswer(rawText) {
  const raw = String(rawText || "");
  const markerRe = /^\s*\[NO_ANSWER\](?:\s*[:\-]\s*|\s*)/i;
  const hadMarker = markerRe.test(raw) || /\[NO_ANSWER\]/i.test(raw);
  const cleaned = raw.replace(/\[NO_ANSWER\](?:\s*[:\-]\s*|\s*)/gi, "").trimStart();

  if (hadMarker) return { text: cleaned, isRefusal: true };

  const normalized = cleaned.toLowerCase().replace(/\s+/g, " ").trim();
  if (!normalized || normalized.length > 500 || /\|\s*:?-{3,}/.test(cleaned)) {
    return { text: cleaned, isRefusal: false };
  }

  const refusalPhrases = [
    "no information",
    "not mentioned in the provided",
    "do not have information",
    "don't have information",
    "does not have information",
    "official college records available to me do not cover",
    "i could not find this in the official college records",
    "not available in the official college records",
    "not mentioned in the official college records",
    "कोई जानकारी नहीं",
    "उपलब्ध संदर्भ में",
    "जानकारी उपलब्ध नहीं",
    "उल्लेख नहीं है",
    "jankari uplabdh nahi",
    "jaankari uplabdh nahi",
    "koi jankari nahi",
    "koi jaankari nahi",
  ];
  const isRefusal = refusalPhrases.some((phrase) => normalized.includes(phrase));
  return { text: cleaned, isRefusal };
}

function buildResponseBadge(showRagSources, isRefusal) {
  const badge = document.createElement("div");
  if (!showRagSources) {
    badge.className = "response-badge badge-standalone";
    badge.textContent = "Standalone LLM · Unverified";
  } else if (isRefusal) {
    badge.className = "response-badge badge-refusal";
    badge.textContent = "Out of Scope · Official Records";
  } else {
    badge.className = "response-badge badge-rag";
    badge.textContent = "RAG ON · Grounded in Official Records";
  }
  return badge;
}

function renderBotContent(bubble, text, showRagSources, isRefusal) {
  bubble.classList.toggle("is-refusal", Boolean(showRagSources && isRefusal));
  const badge = buildResponseBadge(showRagSources, isRefusal);
  const formatted = formatAnswer(text || "(No answer was generated.)");
  if (showRagSources && isRefusal) {
    bubble.innerHTML = "";
    bubble.appendChild(badge);
    const card = document.createElement("div");
    card.className = "refusal-card";
    card.innerHTML = `${SHIELD_ICON}<div class="refusal-body">${formatted}</div>`;
    bubble.appendChild(card);
  } else {
    bubble.innerHTML = "";
    bubble.appendChild(badge);
    const content = document.createElement("div");
    content.className = "answer-body";
    content.innerHTML = formatted;
    bubble.appendChild(content);
  }
}

function renderSources(bubble, sources, showRagSources, isRefusal = false) {
  const tools = document.createElement("div");
  tools.className = "msg-tools";

  if (showRagSources && !isRefusal) {
    const box = document.createElement("div");
    box.className = "sources";
    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = sources.length
      ? "College record citations"
      : "No qualifying college source was retrieved";
    box.appendChild(label);

    for (const source of sources) {
      const filename = source.filename || source.source || "College record";
      const section = source.section || source.heading || "";
      const sectionIsPage = section.toLowerCase() === `page ${source.page}`.toLowerCase();
      const pageLabel = source.page && !sectionIsPage ? `page ${source.page}` : "";
      const location = [section, pageLabel].filter(Boolean).join(" · ");
      const scoreValue = Number(source.score);
      const score = Number.isFinite(scoreValue) ? scoreValue.toFixed(2) : "—";

      const details = document.createElement("details");
      details.className = "source-citation";
      const summary = document.createElement("summary");
      summary.className = "source-chip";
      summary.title = "Expand citation details";

      const fileLabel = document.createElement("span");
      fileLabel.className = "source-filename";
      fileLabel.textContent = filename;
      summary.appendChild(fileLabel);

      if (location) {
        const locationLabel = document.createElement("span");
        locationLabel.className = "source-location";
        locationLabel.textContent = location;
        summary.appendChild(locationLabel);
      }

      const scoreLabel = document.createElement("span");
      scoreLabel.className = "source-score";
      scoreLabel.textContent = `${score}`;
      summary.appendChild(scoreLabel);

      const detail = document.createElement("div");
      detail.className = "source-detail";
      detail.textContent = `File: ${filename}${location ? ` · Section: ${location}` : ""} · Relevance: ${score}`;
      details.append(summary, detail);
      box.appendChild(details);
    }
    tools.appendChild(box);
  }

  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "tool";
  copy.textContent = "Copy";
  copy.addEventListener("click", () => copyText(copy, bubble.dataset.plain || bubble.textContent));
  tools.appendChild(copy);
  bubble.appendChild(tools);
}

/* Official Document Preview & Lightbox Modal */
function sourceUrl(route, filename) {
  const encoded = String(filename).split("/").map(encodeURIComponent).join("/");
  return `/${route}/${encoded}`;
}

function openPreviewLightbox(pages, startIndex, docName) {
  let currentIndex = startIndex;
  let zoomPct = 100;

  const dialog = document.createElement("dialog");
  dialog.className = "preview-lightbox";
  dialog.setAttribute("aria-label", `${docName} preview`);

  const bar = document.createElement("div");
  bar.className = "lightbox-bar";
  const title = document.createElement("span");
  title.className = "lightbox-title";

  const controls = document.createElement("div");
  controls.className = "lightbox-controls";

  const prevBtn = document.createElement("button");
  prevBtn.type = "button";
  prevBtn.className = "lightbox-btn";
  prevBtn.textContent = "Prev";

  const nextBtn = document.createElement("button");
  nextBtn.type = "button";
  nextBtn.className = "lightbox-btn";
  nextBtn.textContent = "Next";

  const zoomOutBtn = document.createElement("button");
  zoomOutBtn.type = "button";
  zoomOutBtn.className = "lightbox-btn";
  zoomOutBtn.textContent = "Zoom -";

  const zoomResetBtn = document.createElement("button");
  zoomResetBtn.type = "button";
  zoomResetBtn.className = "lightbox-btn";
  zoomResetBtn.textContent = "100%";

  const zoomInBtn = document.createElement("button");
  zoomInBtn.type = "button";
  zoomInBtn.className = "lightbox-btn";
  zoomInBtn.textContent = "Zoom +";

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "lightbox-btn lightbox-close";
  closeBtn.textContent = "Close (Esc)";

  controls.append(prevBtn, nextBtn, zoomOutBtn, zoomResetBtn, zoomInBtn, closeBtn);
  bar.append(title, controls);

  const stage = document.createElement("div");
  stage.className = "lightbox-stage";
  const enlarged = document.createElement("img");
  stage.appendChild(enlarged);
  dialog.append(bar, stage);

  const renderPage = () => {
    title.textContent = `${docName} — Page ${currentIndex + 1} of ${pages.length}`;
    enlarged.src = pages[currentIndex];
    enlarged.alt = title.textContent;
    prevBtn.disabled = currentIndex <= 0;
    nextBtn.disabled = currentIndex >= pages.length - 1;
  };

  const applyZoom = (nextZoom) => {
    zoomPct = Math.min(240, Math.max(60, nextZoom));
    enlarged.style.width = `${zoomPct}%`;
    enlarged.style.maxWidth = zoomPct > 100 ? "none" : "100%";
    zoomResetBtn.textContent = `${zoomPct}%`;
  };

  prevBtn.addEventListener("click", () => {
    if (currentIndex > 0) {
      currentIndex -= 1;
      renderPage();
    }
  });
  nextBtn.addEventListener("click", () => {
    if (currentIndex < pages.length - 1) {
      currentIndex += 1;
      renderPage();
    }
  });
  zoomOutBtn.addEventListener("click", () => applyZoom(zoomPct - 25));
  zoomInBtn.addEventListener("click", () => applyZoom(zoomPct + 25));
  zoomResetBtn.addEventListener("click", () => applyZoom(100));
  closeBtn.addEventListener("click", () => dialog.close());

  dialog.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft" && currentIndex > 0) {
      event.preventDefault();
      currentIndex -= 1;
      renderPage();
    } else if (event.key === "ArrowRight" && currentIndex < pages.length - 1) {
      event.preventDefault();
      currentIndex += 1;
      renderPage();
    }
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener("close", () => dialog.remove(), { once: true });

  renderPage();
  applyZoom(100);
  document.body.appendChild(dialog);
  dialog.showModal();
}

function renderPreviews(bubble, files) {
  if (!Array.isArray(files) || !files.length) return;
  const previews = document.createElement("section");
  previews.className = "official-preview";
  const heading = document.createElement("h3");
  heading.className = "official-preview-title";
  heading.textContent = "Official Document Preview";
  previews.appendChild(heading);

  files.forEach(async (filename) => {
    const card = document.createElement("article");
    card.className = "preview-document";
    const header = document.createElement("div");
    header.className = "preview-document-header";
    const name = document.createElement("strong");
    name.className = "preview-document-name";
    name.textContent = filename;
    header.appendChild(name);
    const original = document.createElement("a");
    original.className = "preview-original";
    original.href = sourceUrl("source-file", filename);
    original.target = "_blank";
    original.rel = "noopener noreferrer";
    original.textContent = /\.(?:jpe?g|png)$/i.test(filename)
      ? "Open Original Image"
      : "Open Original PDF";
    header.appendChild(original);
    const pagesContainer = document.createElement("div");
    pagesContainer.className = "preview-pages";
    card.append(header, pagesContainer);
    previews.appendChild(card);

    try {
      const response = await fetch(sourceUrl("source-preview", filename));
      if (!response.ok) throw new Error(`Server returned ${response.status}`);
      const data = await response.json();
      const docTitle = data.filename || filename;
      name.textContent = docTitle;
      const pageUrls = data.pages || [];
      pageUrls.forEach((pageUrl, index) => {
        const page = document.createElement("button");
        page.type = "button";
        page.className = "preview-page-button";
        page.setAttribute("aria-label", `Zoom page ${index + 1} of ${docTitle}`);
        const image = document.createElement("img");
        image.className = "preview-page";
        image.src = pageUrl;
        image.alt = `${docTitle} — Page ${index + 1}`;
        image.loading = "lazy";
        page.addEventListener("click", () => openPreviewLightbox(pageUrls, index, docTitle));
        const caption = document.createElement("span");
        caption.className = "preview-page-caption";
        caption.textContent = `Page ${index + 1} · Zoom`;
        page.append(image, caption);
        pagesContainer.appendChild(page);
      });
    } catch (error) {
      const status = document.createElement("p");
      status.className = "preview-error";
      status.textContent = `Preview unavailable: ${error.message || error}`;
      pagesContainer.appendChild(status);
    }
  });
  bubble.appendChild(previews);
}

async function copyText(button, text) {
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  } catch {
    button.textContent = "Copy failed";
  }
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
}

/* API Data Loaders */
async function loadFaqs() {
  try {
    const response = await fetch("/api/faqs");
    if (!response.ok) throw new Error(`Server returned ${response.status}`);
    const data = await response.json();
    const questions = data.questions || [];

    chipsEl.replaceChildren();
    if (sidebarFaqsEl) sidebarFaqsEl.replaceChildren();

    questions.forEach((question) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = question;
      chip.addEventListener("click", () => ask(question));
      chipsEl.appendChild(chip);

      if (sidebarFaqsEl) {
        const sideBtn = document.createElement("button");
        sideBtn.type = "button";
        sideBtn.className = "sidebar-prompt";
        sideBtn.textContent = question;
        sideBtn.addEventListener("click", () => ask(question));
        sidebarFaqsEl.appendChild(sideBtn);
      }
    });
  } catch (error) {
    console.error("Failed to load FAQs", error);
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error(`Server returned ${response.status}`);
    const data = await response.json();
    updateProvider(data.backend || data.provider);
    if (embedTagEl) {
      embedTagEl.textContent = data.embed_provider === "local" ? "Local Embeddings" : "Cloud Embeddings";
    }
    if (chatModelNameEl) chatModelNameEl.textContent = data.chat_model || "—";
    if (embedModelNameEl) embedModelNameEl.textContent = data.embed_model || "—";
    const chunkTotal = Number(data.chunk_count) || 0;
    const documentTotal = Number(data.document_count) || 0;
    if (indexCountEl) {
      indexCountEl.textContent = `${chunkTotal.toLocaleString()} chunks · ${documentTotal.toLocaleString()} docs`;
    }
    statusCardEl.classList.add("online");
    statusCardEl.classList.remove("offline");
  } catch {
    if (backendNameEl) backendNameEl.textContent = "Offline";
    if (indexCountEl) indexCountEl.textContent = "Unavailable";
    statusCardEl.classList.add("offline");
    statusCardEl.classList.remove("online");
  }
}

/* Streaming & Chat Submission */
function setBusy(state) {
  busy = state;
  sendEl.disabled = state;
  ragToggleEl.disabled = state;
  sendEl.innerHTML = state ? '<span class="spinner"></span>' : SEND_ICON;
  inputEl.disabled = state;
}

function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = `${Math.min(inputEl.scrollHeight, 150)}px`;
}

function appendStreamEvent(event, state, bubble) {
  if (event.type === "sources") {
    state.sources = event.sources || [];
    state.previewFiles = event.preview_files || [];
    if (typeof event.use_rag === "boolean") state.showRagSources = event.use_rag;
    if (event.provider) updateProvider(event.provider);
  } else if (event.type === "token") {
    state.answer += event.token || "";
    const parsed = parseRefusalAnswer(state.answer);
    if (parsed.isRefusal) {
      state.sources = [];
      state.previewFiles = [];
    }
    const stick = atBottom();
    bubble.dataset.plain = parsed.text;
    bubble.innerHTML = formatAnswer(parsed.text) + typingHtml();
    if (stick) scrollToBottom(true);
  } else if (event.type === "error") {
    throw new Error(event.error || "The backend could not complete this answer.");
  }
}

async function ask(question) {
  question = (question || "").trim();
  if (busy || !question) return;

  closeMobileSidebar();
  const requestedRagMode = useRagMode;
  setBusy(true);
  inputEl.value = "";
  autoGrow();
  addMessage("user", `<p>${escapeHtml(question)}</p>`);
  const botBubble = addMessage("bot", typingHtml());
  const state = { answer: "", sources: [], previewFiles: [], showRagSources: requestedRagMode };

  try {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, use_rag: requestedRagMode }),
    });

    if (!response.ok) {
      let message = `Server returned ${response.status}`;
      try {
        const errorData = await response.json();
        message = errorData.error || message;
      } catch {
        // Keep HTTP status message.
      }
      throw new Error(message);
    }

    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const result = await response.json();
      const parsed = parseRefusalAnswer(result.answer || "");
      state.answer = parsed.text;
      state.showRagSources = typeof result.use_rag === "boolean" ? result.use_rag : requestedRagMode;
      const effectiveRefusal = state.showRagSources && parsed.isRefusal;
      state.sources = effectiveRefusal ? [] : (result.sources || []);
      state.previewFiles = effectiveRefusal ? [] : (result.preview_files || []);
      if (result.provider) updateProvider(result.provider);
      botBubble.dataset.plain = state.answer;
      renderBotContent(botBubble, state.answer, state.showRagSources, effectiveRefusal);
      if (!effectiveRefusal) renderPreviews(botBubble, state.previewFiles);
      renderSources(botBubble, state.sources, state.showRagSources, effectiveRefusal);
      return;
    }

    if (!response.body) throw new Error("The server returned no response body.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const consumeBuffer = (final = false) => {
      buffer = buffer.replace(/\r\n/g, "\n");
      const parts = buffer.split("\n\n");
      buffer = final ? "" : parts.pop();
      if (final && parts.length === 0 && buffer.trim()) parts.push(buffer);
      for (const part of parts) {
        const line = part.split("\n").find((item) => item.trim().startsWith("data:"));
        if (!line) continue;
        try {
          appendStreamEvent(JSON.parse(line.trim().slice(5).trim()), state, botBubble);
        } catch (error) {
          if (error instanceof SyntaxError) continue;
          throw error;
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      consumeBuffer();
    }
    buffer += decoder.decode();
    consumeBuffer(true);

    const parsed = parseRefusalAnswer(state.answer);
    state.answer = parsed.text;
    const effectiveRefusal = state.showRagSources && parsed.isRefusal;
    if (effectiveRefusal) {
      state.sources = [];
      state.previewFiles = [];
    }
    botBubble.dataset.plain = state.answer;
    renderBotContent(botBubble, state.answer, state.showRagSources, effectiveRefusal);
    if (!effectiveRefusal) renderPreviews(botBubble, state.previewFiles);
    renderSources(botBubble, state.sources, state.showRagSources, effectiveRefusal);
  } catch (error) {
    const message = `Sorry, something went wrong: ${error.message || error}.`;
    botBubble.dataset.plain = message;
    botBubble.innerHTML = `<p class="error">${escapeHtml(message)}</p>`;
    renderSources(botBubble, [], false, false);
  } finally {
    setBusy(false);
    inputEl.focus();
    scrollToBottom(true);
  }
}

/* Event Listeners */
formEl.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(inputEl.value);
});

inputEl.addEventListener("input", autoGrow);
inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    ask(inputEl.value);
  }
});

ragToggleEl.addEventListener("click", () => {
  if (busy) return;
  useRagMode = !useRagMode;
  updateMode();
});

if (themeToggleEl) {
  themeToggleEl.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

if (sidebarToggleBtnEl) sidebarToggleBtnEl.addEventListener("click", toggleSidebar);
if (sidebarCloseBtnEl) sidebarCloseBtnEl.addEventListener("click", closeMobileSidebar);
if (sidebarBackdropEl) sidebarBackdropEl.addEventListener("click", closeMobileSidebar);
if (newChatBtnEl) newChatBtnEl.addEventListener("click", resetToWelcome);

[quickPromptsEl, welcomeCardsEl].forEach((container) => {
  if (!container) return;
  container.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-prompt]");
    if (btn) ask(btn.dataset.prompt);
  });
});

workspaceEl.addEventListener("scroll", () => {
  scrollBtnEl.hidden = atBottom() || chatEl.hidden;
});
scrollBtnEl.addEventListener("click", () => scrollToBottom(true));

initTheme();
updateMode();
loadFaqs();
checkHealth();
inputEl.focus();
