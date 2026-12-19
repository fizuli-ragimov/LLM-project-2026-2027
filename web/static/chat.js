"use strict";

const form = document.querySelector("#composer");
const input = document.querySelector("#question");
const mode = document.querySelector("#mode");
const hint = document.querySelector("#mode-hint");
const statusLine = document.querySelector("#status");
const welcome = document.querySelector("#welcome");
const messages = document.querySelector("#messages");
const conversation = document.querySelector("#conversation");
const controls = document.querySelectorAll(".example, #send, #reset, #mode");
const descriptions = {
  system: "SQL и поиск по синтетическим данным",
  llm_router: "Запрос отправляется в OpenAI. Поддерживаются выручка, цены тарифов и обращения вокруг релиза.",
  llm_planner: "Запрос отправляется в OpenAI. Модель составляет план из доступных инструментов.",
  baseline: "Исходная система для сравнения",
};
const statuses = {
  answer: "Ответ",
  partial_answer: "Частичный ответ",
  clarify: "Нужно уточнение",
  refuse: "Отказ",
  report_tool_error: "Ошибка инструмента",
  report_model_error: "Ошибка модели",
};
const stepLabels = {
  sql: "Запрос к SQLite",
  retrieve_documents: "Поиск документов",
  calculate: "Расчёт",
  route_llm: "Выбор маршрута моделью",
  plan_llm: "План от модели",
};
const format = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
let session = null;
let pending = false;
let tracing = false;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function sourceLabels(facts) {
  const labels = new Set();
  for (const fact of facts) {
    if (fact.kind === "document") {
      labels.add(fact.doc_id + " · " + fact.section + " · версия " + fact.version);
    }
    for (const table of fact.table_sources || []) labels.add("SQLite · " + table);
  }
  return labels;
}

function showAnswer(card, data) {
  const meta = [statuses[data.status] || "Результат", format.format(data.duration_ms) + " мс"];
  if (typeof data.ttft_ms === "number") meta.push("TTFT " + format.format(data.ttft_ms) + " мс");
  if (typeof data.model_cost_usd === "number") meta.push("$" + data.model_cost_usd.toFixed(6));
  card.replaceChildren(el("div", meta.join(" · "), "answer-head"), el("p", data.text, "answer-text"));

  const sources = sourceLabels(data.facts);
  if (sources.size) {
    const list = el("ul", undefined, "sources");
    for (const source of sources) list.append(el("li", source));
    card.append(el("h2", "Источники"), list);
  }
  if (data.steps.length || data.reason || data.trace_id) {
    const details = el("details");
    details.append(el("summary", "Как получен ответ · " + data.steps.length + " шаг."));
    if (data.trace_id) details.append(el("p", "ID трейса " + data.trace_id));
    if (data.reason) details.append(el("p", "Код причины " + data.reason));
    const steps = el("ol");
    for (const step of data.steps) {
      const row = el("li");
      const label = step.step === "sql" && step.input?.template === "text_to_sql"
        ? "Text-to-SQL" : stepLabels[step.step] || step.step;
      row.append(el("strong", label + " · " + format.format(step.duration_ms) + " мс"));
      row.append(el("pre", JSON.stringify({ вход: step.input, результат: step.error || step.result }, null, 2)));
      steps.append(row);
    }
    if (data.steps.length) details.append(steps);
    card.append(details);
  }
}

function updateHint() {
  hint.textContent = descriptions[mode.value] + (tracing ? " · Трассы отправляются в Langfuse" : "");
  document.querySelectorAll(".example[data-mode]").forEach(button => {
    button.hidden = button.dataset.mode !== mode.value;
  });
}

function reset() {
  session = null;
  messages.replaceChildren();
  messages.hidden = true;
  welcome.hidden = false;
  statusLine.textContent = "";
  input.value = "";
  updateHint();
  input.focus();
}

async function ask(question) {
  question = question.trim();
  if (pending || !question || question.length > input.maxLength) return;
  pending = true;
  controls.forEach(button => button.disabled = true);
  input.value = "";
  welcome.hidden = true;
  messages.hidden = false;
  const card = el("article", "Выполняю запрос…", "message answer");
  messages.append(el("article", question, "message user"), card);
  conversation.scrollTop = conversation.scrollHeight;
  statusLine.textContent = "Выполняю запрос";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: mode.value, session_id: session }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(typeof body?.detail === "string" ? body.detail : "Запрос не выполнен. Проверьте запуск сервера.");
    }
    const result = await response.json();
    session = result.session_id;
    showAnswer(card, result);
    statusLine.textContent = "Ответ получен";
  } catch (error) {
    card.textContent = error.message || "Не удалось получить ответ.";
    if (!input.value) input.value = question;
    statusLine.textContent = "Ошибка запроса";
  } finally {
    pending = false;
    controls.forEach(button => button.disabled = false);
    input.focus();
    card.scrollIntoView({ block: "nearest" });
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  ask(input.value);
});
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll(".example").forEach(button => {
  button.addEventListener("click", () => ask(button.dataset.question));
});
document.querySelector("#reset").addEventListener("click", reset);
mode.addEventListener("change", reset);
fetch("/api/config").then(response => response.json()).then(config => {
  mode.querySelector('[value="llm_router"]').disabled = !config.llm_available;
  mode.querySelector('[value="llm_planner"]').disabled = !config.llm_available;
  tracing = config.tracing;
  updateHint();
}).catch(() => { statusLine.textContent = "Не удалось получить настройки"; });
