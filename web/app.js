/* NOVATEC — Interface simple côte à côte sans onglets (Google Gemini API uniquement) */

const state = {
  documents: {},
  topK: 4,
  ready: false,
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
  el.textContent = "Appel Gemini API en cours...";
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

  const cypherQuery = isGraph && data.metadata && data.metadata.cypher_query ? data.metadata.cypher_query : "";
  const cypherHtml = cypherQuery
    ? `<details class="chunks-drawer">
        <summary>Voir la requête Cypher exécutée sur Neo4j</summary>
        <div class="chunk-text" style="margin-top:6px;font-family:Consolas,monospace;">${escapeHtml(cypherQuery)}</div>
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
    ${cypherHtml}
    ${chunksHtml}
  `;

  el.querySelectorAll("[data-doc]").forEach((btn) => {
    btn.addEventListener("click", () => openDocModal(btn.dataset.doc));
  });
}

function ensureKeyOrPrompt() {
  if (!state.ready) {
    document.getElementById("config-modal").classList.remove("hidden");
    const fb = document.getElementById("cfg-feedback");
    fb.className = "cfg-feedback cfg-err";
    fb.textContent = "Renseignez d'abord votre clé GEMINI_API_KEY (ou ajoutez-la dans .env).";
    fb.classList.remove("hidden");
    return false;
  }
  return true;
}

async function askRag(question) {
  if (!ensureKeyOrPrompt()) return;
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
  if (!ensureKeyOrPrompt()) return;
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
  if (!ensureKeyOrPrompt()) return;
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
  state.ready = Boolean(s.ready);

  const statusEl = document.getElementById("status-text");
  if (s.ready) {
    statusEl.textContent = `Gemini (${s.gemini_model}) · Neo4j connecté`;
    statusEl.style.color = "#15803d";
  } else {
    statusEl.textContent = s.has_api_key ? "Neo4j déconnecté (Config)" : "Clé GEMINI_API_KEY + Neo4j requis";
    statusEl.style.color = "#b91c1c";
  }

  document.getElementById("rag-meta").textContent =
    `FAISS + ${s.gemini_embedding_model} · top_k=${s.vector_top_k} · ${s.num_chunks} chunks`;
  const gs = s.graph_stats || {};
  document.getElementById("graph-meta").textContent = s.ready
    ? `Neo4j (${s.neo4j_uri}) · ${gs.num_nodes ?? 0} entités · ${gs.num_edges ?? 0} relations · ${gs.num_communities ?? 0} comm.`
    : (s.error || "En attente de Gemini API + Neo4j local");

  document.getElementById("cfg-model").value = s.gemini_model;
  document.getElementById("cfg-embedding").value = s.gemini_embedding_model;
  document.getElementById("cfg-neo4j-uri").value = s.neo4j_uri || "bolt://localhost:7687";
  document.getElementById("cfg-neo4j-user").value = s.neo4j_username || "neo4j";
  document.getElementById("cfg-topk").value = s.vector_top_k;
  document.getElementById("cfg-hops").value = s.graph_max_hops;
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

  document.getElementById("config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    cfgFeedback.className = "cfg-feedback cfg-ok";
    cfgFeedback.textContent = "Initialisation Gemini API (embeddings + graphe)...";
    cfgFeedback.classList.remove("hidden");
    try {
      await apiJson("/api/config", {
        method: "POST",
        body: JSON.stringify({
          gemini_api_key: document.getElementById("cfg-apikey").value.trim(),
          gemini_model: document.getElementById("cfg-model").value,
          gemini_embedding_model: document.getElementById("cfg-embedding").value,
          neo4j_uri: document.getElementById("cfg-neo4j-uri").value.trim(),
          neo4j_username: document.getElementById("cfg-neo4j-user").value.trim(),
          neo4j_password: document.getElementById("cfg-neo4j-pass").value,
          vector_top_k: Number(document.getElementById("cfg-topk").value),
          graph_max_hops: Number(document.getElementById("cfg-hops").value),
          rebuild_graph: document.getElementById("cfg-rebuild").checked,
        }),
      });
      await refreshStatus();
      cfgFeedback.className = "cfg-feedback cfg-ok";
      cfgFeedback.textContent = "Gemini API prêt !";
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
