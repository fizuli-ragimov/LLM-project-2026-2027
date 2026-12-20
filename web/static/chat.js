"use strict";

const form = document.querySelector("#composer");
const input = document.querySelector("#question");
const hint = document.querySelector("#hint");
const welcome = document.querySelector("#welcome");
const messages = document.querySelector("#messages");
const conversation = document.querySelector("#conversation");
const resetButton = document.querySelector("#reset");
const examples = document.querySelectorAll(".example");
const controls = [input, document.querySelector("#send"), ...examples];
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
  search: "Поиск документов",
  answer_repair: "Исправление ответа",
  check_answer: "Проверка чисел и цитат",
};
const actionLabels = {
  sql: "подготовила SQL",
  search: "выбрала поиск",
  answer: "сформулировала ответ",
  continue: "продолжила поиск данных",
  clarify: "запросила уточнение",
  refuse: "вернула отказ",
};
const format = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
let session = null;
let pending = false;
let ready = false;
let readyHint = "";

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showAnswer(card, data) {
  const usage = data.usage;
  const meta = [statuses[data.status] || "Результат", format.format(data.duration_ms) + " мс"];
  if (usage.model_calls) meta.push("Вызовы модели: " + usage.model_calls);
  if (usage.model_calls && usage.estimated_cost_usd != null) {
    meta.push("≈ $" + usage.estimated_cost_usd.toFixed(6));
  }
  // The core includes the same sources as a final line for its terminal UI.
  const sourceLine = "\nИсточники: " + data.sources.join("; ") + ".";
  const answer = data.sources.length && data.text.endsWith(sourceLine)
    ? data.text.slice(0, -sourceLine.length) : data.text;
  card.replaceChildren(el("div", meta.join(" · "), "answer-head"), el("p", answer, "answer-text"));

  if (data.sources.length) {
    const list = el("ul", undefined, "sources");
    for (const source of data.sources) list.append(el("li", source));
    card.append(el("h2", "Источники"), list);
  }
  if (data.steps.length || data.reason || data.telemetry.errors.length) {
    const details = el("details");
    details.append(el("summary", "Как получен ответ · " + data.steps.length + " шаг."));
    if (data.reason) details.append(el("p", "Код причины " + data.reason));
    if (data.telemetry.errors.length) details.append(el("p", "Часть событий Langfuse не записалась."));
    const observations = new Map(data.data.map(item => [item.id, item]));
    const steps = el("ol");
    for (const step of data.steps) {
      const row = el("li");
      const action = actionLabels[step.action];
      const label = step.step === "model" ? (action ? "Модель " + action : "Вызов модели")
        : stepLabels[step.step] || step.step;
      const timing = typeof step.duration_ms === "number" ? " · " + format.format(step.duration_ms) + " мс" : "";
      row.append(el("strong", label + timing));
      const observation = observations.get(step.id);
      const { duration_ms, ...record } = step;
      const output = observation ? { ...record, ...observation } : record;
      row.append(el("pre", JSON.stringify(output, null, 2)));
      steps.append(row);
    }
    if (data.steps.length) details.append(steps);
    if (data.facts.length) {
      const evidence = el("details");
      evidence.append(el("summary", "Проверенные факты"), el("pre", JSON.stringify(data.facts, null, 2)));
      details.append(evidence);
    }
    card.append(details);
  }
}

function reset() {
  session = null;
  messages.replaceChildren();
  messages.hidden = true;
  welcome.hidden = false;
  input.value = "";
  hint.textContent = readyHint;
  input.focus();
}

async function ask(question) {
  question = question.trim();
  if (!ready || pending || !question || question.length > input.maxLength) return;
  pending = true;
  controls.forEach(control => control.disabled = true);
  resetButton.disabled = true;
  input.value = "";
  welcome.hidden = true;
  messages.hidden = false;
  const card = el("article", "Выполняю запрос…", "message answer");
  messages.append(el("article", question, "message user"), card);
  conversation.scrollTop = conversation.scrollHeight;
  hint.textContent = "Выполняю запрос";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: session }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(typeof body?.detail === "string" ? body.detail : "Запрос не выполнен. Проверьте сервер.");
    }
    const result = await response.json();
    session = result.session_id;
    showAnswer(card, result);
    hint.textContent = "Ответ получен";
  } catch (error) {
    card.textContent = error.message || "Не удалось получить ответ.";
    input.value = question;
    hint.textContent = "Ошибка запроса";
  } finally {
    pending = false;
    controls.forEach(control => control.disabled = !ready);
    resetButton.disabled = false;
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
examples.forEach(button => button.addEventListener("click", () => ask(button.dataset.question)));
resetButton.addEventListener("click", reset);

async function loadConfig() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error("Config unavailable");
    const config = await response.json();
    ready = config.available;
    readyHint = ready ? "Запросы к модели OpenAI"
      : "Задайте OPENAI_API_KEY и перезапустите сервер.";
    if (config.tracing) readyHint += " · Трассы в Langfuse";
    controls.forEach(control => control.disabled = !ready);
  } catch {
    readyHint = "Не удалось подключиться к серверу аналитики.";
  }
  hint.textContent = readyHint;
}

loadConfig();
