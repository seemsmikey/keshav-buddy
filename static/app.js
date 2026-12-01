const chatEl = document.getElementById("chat");
const chipsEl = document.getElementById("chips");
const formEl = document.getElementById("composer");
const inputEl = document.getElementById("input");
const sendEl = document.getElementById("send");
const backendPillEl = document.getElementById("backendPill");
const backendNameEl = document.getElementById("backendName");
const indexCountEl = document.getElementById("indexCount");
const ragToggleEl = document.getElementById("ragToggle");
const modeTitleEl = document.getElementById("modeTitle");
const modeNameEl = document.getElementById("modeName");
const modeHintEl = document.getElementById("modeHint");
const suggestionsEl = document.getElementById("suggestions");
const toggleSuggestEl = document.getElementById("toggleSuggest");
const clearBtnEl = document.getElementById("clearBtn");
const scrollBtnEl = document.getElementById("scrollBtn");
const msgTemplate = document.getElementById("msgTemplate");

let busy = false;
let useRagMode = true;

const SEND_ICON =
  '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">' +
  '<path d="M3.4 20.4l17.45-7.48a1 1 0 0 0 0-1.84L3.4 3.6a1 1 0 0 0-1.39 1.1l1.3 6.05 10.03 1.25-10.03 1.25-1.3 6.05a1 1 0 0 0 1.39 1.1z" fill="currentColor"/></svg>';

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

function atBottom() {
  return chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight < 80;
}

function scrollToBottom(force) {
  if (force || atBottom()) chatEl.scrollTop = chatEl.scrollHeight;
}

function addMessage(role, html) {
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
  backendNameEl.textContent = providerLabel(provider);
}

function updateIndexCount(chunks, documents) {
  const chunkTotal = Number(chunks) || 0;
  const documentTotal = Number(documents) || 0;
  indexCountEl.textContent = `${chunkTotal.toLocaleString()} chunks · ${documentTotal.toLocaleString()} documents`;
}

function updateMode() {
  const modeName = useRagMode ? "Keshav Buddy" : "Standalone LLM";
  const state = useRagMode ? "ON" : "OFF";
  ragToggleEl.setAttribute("aria-checked", String(useRagMode));
  ragToggleEl.setAttribute("aria-label", `RAG Mode: ${state} (${modeName})`);
  modeTitleEl.textContent = `RAG Mode: ${state}`;
  modeNameEl.textContent = `(${modeName})`;
  modeHintEl.textContent = useRagMode
    ? "Grounded answers use indexed college records and show their citations."
    : "Standalone answers are not grounded in college records; verify college-specific claims.";
}

function renderSources(bubble, sources, showRagSources) {
  const tools = document.createElement("div");
  tools.className = "msg-tools";

  if (showRagSources) {
    const box = document.createElement("div");
    box.className = "sources";
    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = sources.length ? "College record citations" : "No qualifying college source was retrieved";
    box.appendChild(label);

    for (const source of sources) {
      const filename = source.filename || source.source || "College record";
      const section = source.section || source.heading || "";
      const sectionIsPage = section.toLowerCase() === `page ${source.page}`.toLowerCase();
      const pageLabel = source.page && !sectionIsPage
        ? `page ${source.page}`
        : "";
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
      scoreLabel.textContent = `Relevance ${score}`;
      summary.appendChild(scoreLabel);

      const detail = document.createElement("div");
      detail.className = "source-detail";
      detail.textContent = `File: ${filename}${location ? ` · Section/page: ${location}` : ""} · Relevance score: ${score}`;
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

function sourceUrl(route, filename) {
  const encoded = String(filename).split("/").map(encodeURIComponent).join("/");
  return `/${route}/${encoded}`;
}

function openPreviewLightbox(image, label) {
  const dialog = document.createElement("dialog");
  dialog.className = "preview-lightbox";
  dialog.setAttribute("aria-label", label);
  const close = document.createElement("button");
  close.type = "button";
  close.className = "preview-lightbox-close";
  close.textContent = "Close";
  close.addEventListener("click", () => dialog.close());
  const enlarged = document.createElement("img");
  enlarged.src = image.src;
  enlarged.alt = label;
  dialog.append(close, enlarged);
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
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
    const pages = document.createElement("div");
    pages.className = "preview-pages";
    card.append(header, pages);
    previews.appendChild(card);

    try {
      const response = await fetch(sourceUrl("source-preview", filename));
      if (!response.ok) throw new Error(`Server returned ${response.status}`);
      const data = await response.json();
      name.textContent = data.filename || filename;
      (data.pages || []).forEach((pageUrl, index) => {
        const page = document.createElement("button");
        page.type = "button";
        page.className = "preview-page-button";
        page.setAttribute("aria-label", `Zoom page ${index + 1} of ${name.textContent}`);
        const image = document.createElement("img");
        image.className = "preview-page";
        image.src = pageUrl;
        image.alt = `${name.textContent} — Page ${index + 1}`;
        image.loading = "lazy";
        image.addEventListener("click", () => {
          openPreviewLightbox(image, `${name.textContent} — Page ${index + 1}`);
        });
        const caption = document.createElement("span");
        caption.className = "preview-page-caption";
        caption.textContent = `Page ${index + 1} · Click to zoom`;
        page.append(image, caption);
        pages.appendChild(page);
      });
    } catch (error) {
      const status = document.createElement("p");
      status.className = "preview-error";
      status.textContent = `Preview unavailable: ${error.message || error}`;
      pages.appendChild(status);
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

async function loadFaqs() {
  try {
    const response = await fetch("/api/faqs");
    if (!response.ok) throw new Error(`Server returned ${response.status}`);
    const data = await response.json();
    chipsEl.replaceChildren();
    (data.questions || []).forEach((question) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = question;
      chip.addEventListener("click", () => ask(question));
      chipsEl.appendChild(chip);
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
    updateIndexCount(data.chunk_count, data.document_count);
    backendPillEl.classList.add("online");
    backendPillEl.classList.remove("offline");
  } catch {
    backendNameEl.textContent = "Backend unavailable";
    indexCountEl.textContent = "Index status unknown";
    backendPillEl.classList.add("offline");
    backendPillEl.classList.remove("online");
  }
}

function setBusy(state) {
  busy = state;
  sendEl.disabled = state;
  ragToggleEl.disabled = state;
  sendEl.innerHTML = state ? '<span class="spinner"></span>' : SEND_ICON;
  inputEl.disabled = state;
}

function autoGrow() {
  inputEl.style.height = "auto";
  inputEl.style.height = `${Math.min(inputEl.scrollHeight, 140)}px`;
}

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
        // Keep the HTTP status message when the server does not return JSON.
      }
      throw new Error(message);
    }

    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const result = await response.json();
      const parsed = parseRefusalAnswer(result.answer || "");
      state.answer = parsed.text;
      state.sources = parsed.isRefusal ? [] : (result.sources || []);
      state.previewFiles = parsed.isRefusal ? [] : (result.preview_files || []);
      state.showRagSources = typeof result.use_rag === "boolean" ? result.use_rag : requestedRagMode;
      if (result.provider) updateProvider(result.provider);
      botBubble.dataset.plain = state.answer;
      botBubble.innerHTML = formatAnswer(state.answer || "(No answer was generated.)");
      renderPreviews(botBubble, state.previewFiles);
      renderSources(botBubble, state.sources, state.showRagSources);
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
    if (parsed.isRefusal) {
      state.sources = [];
      state.previewFiles = [];
    }
    botBubble.dataset.plain = state.answer;
    botBubble.innerHTML = formatAnswer(state.answer || "(No answer was generated.)");
    renderPreviews(botBubble, state.previewFiles);
    renderSources(botBubble, state.sources, state.showRagSources);
  } catch (error) {
    const message = `Sorry, something went wrong: ${error.message || error}.`;
    botBubble.dataset.plain = message;
    botBubble.innerHTML = `<p class="error">${escapeHtml(message)}</p>`;
    renderSources(botBubble, [], false);
  } finally {
    setBusy(false);
    inputEl.focus();
    scrollToBottom(true);
  }
}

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

toggleSuggestEl.addEventListener("click", () => {
  const collapsed = suggestionsEl.classList.toggle("collapsed");
  toggleSuggestEl.textContent = collapsed ? "Show" : "Hide";
  toggleSuggestEl.setAttribute("aria-expanded", String(!collapsed));
});

clearBtnEl.addEventListener("click", () => {
  chatEl.innerHTML = "";
  addMessage("bot", "<p>Chat cleared. How can I help with Keshav Mahavidyalaya?</p>");
});

chatEl.addEventListener("scroll", () => {
  scrollBtnEl.hidden = atBottom();
});

scrollBtnEl.addEventListener("click", () => scrollToBottom(true));

updateMode();
loadFaqs();
checkHealth();
inputEl.focus();
