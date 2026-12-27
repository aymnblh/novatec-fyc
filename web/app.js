/* NOVATEC — Interface simple côte à côte sans onglets (RAG Vectoriel vs GraphRAG) */

const state = {
  documents: {},
  topK: 4,
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatAnswer(text) {
  let safe = escapeHtml(text || "");
  safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  return safe;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Erreur HTTP ${res.status}`);
  return data;
}

function clearEmpty(container) {
  const hint = container.querySelector(".empty-hint");
  if (hint) hint.remove();
}

function addUserBubble(container, text) {
  clearEmpty(container);
  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.textContent = text;
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
}

function addLoadingBubble(container, kind) {
  clearEmpty(container);
  const el = document.createElement("div");
  el.className = `msg msg-bot ${kind === "rag" ? "msg-bot-rag" : "msg-bot-graph"}`;
  el.textContent = "Recherche en cours...";
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
  return el;
}

function renderBotBubble(el, data, kind) {
  const isGraph = kind === "graph";
  const sources = data.sources || [];
  const chunks = data.retrieved_chunks || [];
  const entities = data.matched_entities || [];
  const paths = data.graph_paths || [];

  const entitiesHtml =
    isGraph && entities.length
      ? `<div class="source-row">${entities
          .map((e) => `<span class="entity-chip">${escapeHtml(e)}</span>`)
          .join("")}</div>`
      : "";

  const pathsHtml =
    isGraph && paths.length
      ? `<div class="paths-box">
          <div class="paths-title">Chaînes causales (${paths.length})</div>
          ${paths
            .slice(0, 5)
            .map((p) => `<div class="path-line">${escapeHtml(p)}</div>`)
            .join("")}
        </div>`
      : "";

  const sourcesHtml = sources.length
    ? `<div class="source-row">${sources
        .map(
          (s) =>
            `<button type="button" class="source-chip" data-doc="${escapeHtml(s)}">${escapeHtml(s)}</button>`
        )
        .join("")}</div>`
    : "";

  const chunksHtml = chunks.length
    ? `<details class="chunks-drawer">
        <summary>Voir les ${chunks.length} extraits utilisés</summary>
        ${chunks
          .map(
            (c, i) => `
          <div class="chunk-item">
            <div class="chunk-head">
              <span>#${i + 1} · ${escapeHtml(c.source)} (${escapeHtml(c.section)})</span>
              <span>${Number(c.score).toFixed(3)}</span>
            </div>
            <div class="chunk-text">${escapeHtml(c.text)}</div>
          </div>`
          )
          .join("")}
      </details>`
    : "";

  el.innerHTML = `
    <div class="msg-meta">
      <span>Mode : <strong>${escapeHtml(data.search_mode)}</strong></span>
      <span>• ${data.total_ms} ms</span>
      <span>• ${sources.length} source(s)</span>
    </div>
    <div class="msg-answer">${formatAnswer(data.answer)}</div>
    ${entitiesHtml}
    ${pathsHtml}
    ${sourcesHtml}
    ${chunksHtml}
  `;

  el.querySelectorAll("[data-doc]").forEach((btn) => {
    btn.addEventListener("click", () => openDocModal(btn.dataset.doc));
  });
}

async function askRag(question) {
  const box = document.getElementById("rag-messages");
  addUserBubble(box, question);
  const bubble = addLoadingBubble(box, "rag");
  try {
    const data = await apiJson("/api/chat/rag", {
      method: "POST",
      body: JSON.stringify({ question, top_k: state.topK }),
    });
    renderBotBubble(bubble, data, "rag");
    document.getElementById("rag-stat").textContent = `${data.sources.length} sources · ${data.total_ms} ms`;
  } catch (err) {
    bubble.textContent = `Erreur : ${err.message}`;
  }
  box.scrollTop = box.scrollHeight;
}

async function askGraph(question) {
  const box = document.getElementById("graph-messages");
  addUserBubble(box, question);
  const bubble = addLoadingBubble(box, "graph");
  try {
    const data = await apiJson("/api/chat/graphrag", {
      method: "POST",
      body: JSON.stringify({ question }),
    });
    renderBotBubble(bubble, data, "graph");
    document.getElementById("graph-stat").textContent = `${data.sources.length} sources · ${data.total_ms} ms`;
  } catch (err) {
    bubble.textContent = `Erreur : ${err.message}`;
  }
  box.scrollTop = box.scrollHeight;
}

async function askBoth(question) {
  const ragBox = document.getElementById("rag-messages");
  const graphBox = document.getElementById("graph-messages");
  addUserBubble(ragBox, question);
  addUserBubble(graphBox, question);
  const ragBubble = addLoadingBubble(ragBox, "rag");
  const graphBubble = addLoadingBubble(graphBox, "graph");

  try {
    const data = await apiJson("/api/chat/compare", {
      method: "POST",
      body: JSON.stringify({ question, top_k: state.topK }),
    });
    renderBotBubble(ragBubble, data.vector_rag, "rag");
    renderBotBubble(graphBubble, data.graph_rag, "graph");
    document.getElementById("rag-stat").textContent =
      `${data.vector_rag.sources.length} sources · ${data.vector_rag.total_ms} ms`;
    document.getElementById("graph-stat").textContent =
      `${data.graph_rag.sources.length} sources · ${data.graph_rag.total_ms} ms`;
  } catch (err) {
    ragBubble.textContent = `Erreur : ${err.message}`;
    graphBubble.textContent = `Erreur : ${err.message}`;
  }
  ragBox.scrollTop = ragBox.scrollHeight;
  graphBox.scrollTop = graphBox.scrollHeight;
}

async function refreshStatus() {
  const s = await apiJson("/api/status");
  state.topK = s.vector_top_k;
  document.getElementById("status-text").textContent = `${s.llm_provider} (${s.llm_model})`;
  document.getElementById("rag-meta").textContent =
    `${s.vector_store} · top_k=${s.vector_top_k} · ${s.num_chunks} chunks`;
  const gs = s.graph_stats || {};
  document.getElementById("graph-meta").textContent =
    `${gs.num_nodes ?? 0} entités · ${gs.num_edges ?? 0} relations · ${gs.num_communities ?? 0} communautés`;

  document.getElementById("cfg-provider").value = s.llm_provider;
  document.getElementById("cfg-model").value = s.llm_model;
  document.getElementById("cfg-embedding").value = s.embedding_provider;
  document.getElementById("cfg-vstore").value = s.vector_store.startsWith("chromadb") ? "chromadb" : "faiss";
  document.getElementById("cfg-topk").value = s.vector_top_k;
  document.getElementById("cfg-hops").value = s.graph_max_hops;
  syncProviderFields();
}

function syncProviderFields() {
  const p = document.getElementById("cfg-provider").value;
  document.getElementById("cfg-ollama-row").classList.toggle("hidden", p !== "ollama");
  document.getElementById("cfg-apikey-row").classList.toggle("hidden", p === "ollama" || p === "local_extractive");
}

async function loadPresets() {
  const data = await apiJson("/api/presets");
  const container = document.getElementById("quick-presets");
  container.innerHTML = "";

  const ids = ["Q4", "Q5", "Q6", "Q1", "Q7", "Q9"];
  ids
    .map((id) => (data.questions || []).find((q) => q.id === id))
    .filter(Boolean)
    .forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = `${q.id} · ${q.label}`;
      btn.title = q.question;
      btn.addEventListener("click", () => askBoth(q.question));
      container.appendChild(btn);
    });
}

async function loadDocuments() {
  const data = await apiJson("/api/documents");
  (data.documents || []).forEach((d) => {
    state.documents[d.source] = d;
  });
}

function openDocModal(source) {
  const doc = state.documents[source];
  if (!doc) return;
  document.getElementById("doc-modal-title").textContent = doc.title;
  document.getElementById("doc-modal-source").textContent = `data/novatec/${doc.source}`;
  document.getElementById("doc-modal-body").textContent = doc.content;
  document.getElementById("doc-modal").classList.remove("hidden");
}

document.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("compare-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("compare-input");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    askBoth(q);
  });

  document.getElementById("rag-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("rag-input");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    askRag(q);
  });

  document.getElementById("graph-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = document.getElementById("graph-input");
    const q = inp.value.trim();
    if (!q) return;
    inp.value = "";
    askGraph(q);
  });

  document.getElementById("clear-all-btn").addEventListener("click", () => {
    document.getElementById("rag-messages").innerHTML =
      `<div class="empty-hint">Conversation effacée. Posez une nouvelle question.</div>`;
    document.getElementById("graph-messages").innerHTML =
      `<div class="empty-hint">Conversation effacée. Posez une nouvelle question.</div>`;
    document.getElementById("rag-stat").textContent = "Prêt";
    document.getElementById("graph-stat").textContent = "Prêt";
  });

  const cfgModal = document.getElementById("config-modal");
  const cfgFeedback = document.getElementById("cfg-feedback");
  const closeCfg = () => {
    cfgModal.classList.add("hidden");
    cfgFeedback.classList.add("hidden");
  };

  document.getElementById("open-config-btn").addEventListener("click", () => cfgModal.classList.remove("hidden"));
  document.getElementById("close-config-btn").addEventListener("click", closeCfg);
  document.getElementById("cancel-config-btn").addEventListener("click", closeCfg);
  document.getElementById("cfg-provider").addEventListener("change", syncProviderFields);

  document.getElementById("config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    cfgFeedback.className = "cfg-feedback cfg-ok";
    cfgFeedback.textContent = "Mise à jour...";
    cfgFeedback.classList.remove("hidden");
    try {
      await apiJson("/api/config", {
        method: "POST",
        body: JSON.stringify({
          llm_provider: document.getElementById("cfg-provider").value,
          llm_model: document.getElementById("cfg-model").value.trim(),
          api_key: document.getElementById("cfg-apikey").value.trim(),
          ollama_base_url: document.getElementById("cfg-ollama-url").value.trim(),
          embedding_provider: document.getElementById("cfg-embedding").value,
          vector_store: document.getElementById("cfg-vstore").value,
          vector_top_k: Number(document.getElementById("cfg-topk").value),
          graph_max_hops: Number(document.getElementById("cfg-hops").value),
          rebuild_graph: document.getElementById("cfg-rebuild").checked,
        }),
      });
      await refreshStatus();
      cfgFeedback.className = "cfg-feedback cfg-ok";
      cfgFeedback.textContent = "Configuration appliquée.";
      setTimeout(closeCfg, 600);
    } catch (err) {
      cfgFeedback.className = "cfg-feedback cfg-err";
      cfgFeedback.textContent = `Erreur : ${err.message}`;
    }
  });

  document.getElementById("close-doc-btn").addEventListener("click", () => {
    document.getElementById("doc-modal").classList.add("hidden");
  });

  await Promise.all([refreshStatus(), loadPresets(), loadDocuments()]);
});
