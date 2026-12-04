const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = { busy: false, history: [] };
const historyEl = $("#chatHistory");

function toast(message) {
  const el = $("#toast"); el.textContent = message; el.classList.add("show");
  clearTimeout(toast.timer); toast.timer = setTimeout(() => el.classList.remove("show"), 3400);
}
function errorMessage(error) {
  if (error instanceof TypeError) return "Não consegui conectar à API. Confirme se o servidor está rodando.";
  return error.message || "Ocorreu um erro inesperado.";
}
async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { "Content-Type": "application/json", ...options.headers } });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `A API respondeu com status ${response.status}.`);
  return body;
}
function setView(name) {
  $$(".view").forEach(view => view.classList.toggle("active", view.id === `view-${name}`));
  $$(".nav-item").forEach(button => button.classList.toggle("active", button.dataset.view === name));
  window.scrollTo({ top: 0, behavior: "smooth" });
}
$$(' [data-view]'.trim()).forEach(button => button.addEventListener("click", () => setView(button.dataset.view)));
$$('[data-open-view]').forEach(button => button.addEventListener("click", () => setView(button.dataset.openView)));

async function loadDashboard() {
  const conn = $("#connectionText");
  try {
    const [health, dashboard, assistant] = await Promise.all([api("/health"), api("/api/dashboard"), api("/api/assistant/status")]);
    conn.textContent = "API conectada"; $(".connection").classList.add("online");
    $("#modeLabel").textContent = assistant.configured ? `${assistant.provider} · NUVEM` : "IA NÃO CONFIGURADA";
    $(".composer-footer > span").innerHTML = assistant.configured
      ? '<span class="tiny-spark">✦</span> Gemini no backend · respostas com contexto local'
      : '<span class="tiny-spark">✦</span> Configure GEMINI_API_KEY no servidor para ativar a IA';
    $("#modelName").textContent = dashboard.selected_model || (health.model_loaded ? "Modelo carregado" : "Modelo indisponível");
    const f1 = dashboard.test_macro_f1;
    $("#f1Value").textContent = Number.isFinite(f1) ? f1.toFixed(3) : "—";
    $("#testRows").textContent = dashboard.test_rows ?? "—";
    $("#dataNotice").textContent = dashboard.data_notice || "Métricas locais do experimento.";
    $("#overviewModel").textContent = dashboard.selected_model || "—";
    $("#overviewF1").textContent = Number.isFinite(f1) ? f1.toFixed(3) : "—";
    $("#overviewTestNotice").textContent = `${dashboard.test_rows ?? "—"} exemplos no holdout`;
    $("#overviewNotice").textContent = dashboard.data_notice || $("#overviewNotice").textContent;
    if (!dashboard.model_loaded) toast("Modelo de intenção não está carregado. Execute python -m nlp_lab.train.");
    await loadComparison();
  } catch (error) { conn.textContent = "API desconectada"; $(".connection").classList.remove("online"); }
}
async function loadComparison() {
  try {
    const result = await api("/api/comparison");
    const chart = $("#modelChart"); chart.replaceChildren();
    result.results.forEach(row => {
      const value = row.test_macro_f1;
      const line = document.createElement("div"); line.className = `bar-row${row.model === result.selected_model ? " selected" : ""}`;
      const name = document.createElement("span"); name.className = "bar-name"; name.textContent = row.model.replaceAll("_", " ");
      const track = document.createElement("div"); track.className = "bar-track";
      const fill = document.createElement("div"); fill.className = "bar-fill"; fill.style.width = `${Math.max(0, Math.min(1, value || 0)) * 100}%`; track.append(fill);
      const score = document.createElement("span"); score.className = "bar-value"; score.textContent = Number(value).toFixed(3);
      line.append(name, track, score); chart.append(line);
    });
  } catch { $("#modelChart").innerHTML = '<p class="dataset-note">Execute o treinamento para gerar o arquivo de comparação.</p>'; }
}

function appendMessage(role, text, sources = []) {
  const row = document.createElement("div"); row.className = `chat-message ${role}`;
  if (role === "assistant") { const avatar = document.createElement("span"); avatar.className = "message-avatar"; avatar.textContent = "✳"; row.append(avatar); }
  const content = document.createElement("div");
  const bubble = document.createElement("div"); bubble.className = "message-bubble"; bubble.textContent = text; content.append(bubble);
  if (sources.length) { const chips = document.createElement("div"); chips.className = "source-chips"; sources.forEach(source => { const chip = document.createElement("span"); chip.className = "source-chip"; chip.textContent = `Fonte · ${source}`; chips.append(chip); }); content.append(chips); }
  row.append(content); historyEl.append(row); historyEl.scrollTop = historyEl.scrollHeight;
}
function updatePipeline(result) {
  const steps = $$(".pipeline-step"); steps.forEach(step => step.classList.remove("current", "complete"));
  steps.forEach((step, index) => { step.classList.add(index === 3 ? "complete" : "complete"); });
  $("#routeResult").classList.remove("hidden");
  const labels = { retrieval: "Recuperação de conhecimento", grounded_generation: "Resposta gerada com contexto", booking_demo: "Agendamento demonstrativo", human_or_emergency: "Encaminhamento de urgência" };
  $("#routeName").textContent = labels[result.route] || result.route || "Resposta processada";
  let actionLabel = result.action === "retrieve_and_generate"
    ? `Gemini no backend${result.model ? ` · ${result.model}` : ""}`
    : (result.action || "");
  const evidenceSource = result.sources?.[0];
  if (!actionLabel && result.evidence_found === false) actionLabel = "Busca local · sem evidência";
  else if (!actionLabel && result.route === "human_or_emergency") actionLabel = "Encaminhamento local · urgência";
  else if (!actionLabel && evidenceSource) actionLabel = `Busca local · ${evidenceSource}`;
  $("#actionName").textContent = actionLabel || "Nenhuma ação adicional";
  $("#pipelineMode").textContent = result.provider === "gemini" ? "GEMINI API" : "POLÍTICA LOCAL";
}
async function submitChat(text) {
  if (!text.trim() || state.busy) return;
  state.busy = true; $("#chatInput").value = ""; $("#chatInput").style.height = "";
  $$(".send-button").forEach(button => button.disabled = true);
  appendMessage("user", text.trim());
  const waiting = document.createElement("div"); waiting.className = "chat-message assistant"; waiting.innerHTML = '<span class="message-avatar">✳</span><div class="message-bubble">Analisando a mensagem…</div>'; historyEl.append(waiting);
  try {
    const userText = text.trim();
    const result = await api("/api/assistant", { method: "POST", body: JSON.stringify({ text: userText, history: state.history }) });
    waiting.remove(); appendMessage("assistant", result.answer || "A API não retornou uma resposta.", result.sources || []); updatePipeline(result);
    state.history.push({ role: "user", content: userText }, { role: "assistant", content: result.answer || "" });
    state.history = state.history.slice(-8);
  } catch (error) { waiting.remove(); appendMessage("assistant", `Não foi possível concluir a solicitação: ${errorMessage(error)}`); toast(errorMessage(error)); }
  finally { state.busy = false; $$(".send-button").forEach(button => button.disabled = false); $("#chatInput").focus(); }
}
$("#chatForm").addEventListener("submit", event => { event.preventDefault(); submitChat($("#chatInput").value); });
$("#chatInput").addEventListener("input", event => { event.target.style.height = "auto"; event.target.style.height = `${Math.min(event.target.scrollHeight, 90)}px`; });
$$('.suggestion').forEach(button => button.addEventListener("click", () => submitChat(button.textContent)));
$("#classifyForm").addEventListener("submit", async event => {
  event.preventDefault(); const output = $("#classifyResult"); const button = $("#classifyForm .primary-button");
  button.disabled = true; button.textContent = "Classificando…";
  try {
    const result = await api("/predict", { method: "POST", body: JSON.stringify({ text: $("#classifyInput").value }) });
    const scores = Object.entries(result.scores).sort((a, b) => b[1] - a[1]);
    output.replaceChildren(); const title = document.createElement("span"); title.className = "prediction-title"; title.textContent = "INTENÇÃO PREVISTA";
    const label = document.createElement("div"); label.className = "prediction-label"; label.textContent = result.label;
    const semantics = document.createElement("p"); semantics.className = "dataset-note"; semantics.textContent = result.score_semantics;
    output.append(title, label, semantics);
    scores.forEach(([name, score]) => { const line = document.createElement("div"); line.className = "score-line"; const labelEl = document.createElement("span"); labelEl.textContent = name; const track = document.createElement("div"); track.className = "score-track"; const fill = document.createElement("div"); fill.className = "score-fill"; fill.style.width = `${Math.max(0, Math.min(1, (score + 1) / 2)) * 100}%`; track.append(fill); const val = document.createElement("span"); val.textContent = Number(score).toFixed(3); line.append(labelEl, track, val); output.append(line); });
    output.classList.remove("hidden");
  } catch (error) { toast(errorMessage(error)); output.classList.remove("hidden"); output.textContent = errorMessage(error); }
  finally { button.disabled = false; button.innerHTML = 'Classificar mensagem <span>→</span>'; }
});
$("#refreshButton").addEventListener("click", loadDashboard);
loadDashboard();
