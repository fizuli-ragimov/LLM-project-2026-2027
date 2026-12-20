"use strict";

const form = document.querySelector("#composer");
const input = document.querySelector("#question");
const hint = document.querySelector("#hint");
const welcome = document.querySelector("#welcome");
const messages = document.querySelector("#messages");
const conversation = document.querySelector("#conversation");
const resetButton = document.querySelector("#reset");
const recentChats = document.querySelector("#recent-chats");
const recentStatus = document.querySelector("#recent-status");
const deleteTemplate = document.querySelector("#delete-chat-button");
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

function selectSession(id) {
  session = id;
  const url = new URL(location.href);
  if (id) url.searchParams.set("chat", id);
  else url.searchParams.delete("chat");
  history.replaceState(null, "", url);
  for (const button of recentChats.querySelectorAll(".recent-chat")) {
    if (button.dataset.chat === id) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
}

function setPending(value) {
  pending = value;
  controls.forEach(control => control.disabled = pending || !ready);
  recentChats.querySelectorAll("button").forEach(button => button.disabled = pending);
  resetButton.disabled = pending;
}

function reset() {
  selectSession(null);
  messages.replaceChildren();
  messages.hidden = true;
  welcome.hidden = false;
  input.value = "";
  hint.textContent = readyHint;
  input.focus();
}

async function loadChats() {
  try {
    const response = await fetch("/api/chats", { cache: "no-store" });
    if (!response.ok) throw new Error("Chat list unavailable");
    const chats = await response.json();
    const rows = chats.map(chat => {
      const row = el("div", undefined, "recent-item");
      const button = el("button", undefined, "example recent-chat");
      button.type = "button";
      button.title = chat.title;
      button.dataset.chat = chat.id;
      button.disabled = pending;
      if (chat.id === session) button.setAttribute("aria-current", "true");
      button.append(el("span", chat.title, "recent-title"));
      button.addEventListener("click", () => openChat(chat.id));

      const remove = deleteTemplate.content.firstElementChild.cloneNode(true);
      remove.disabled = pending;
      remove.setAttribute("aria-label", "Удалить диалог «" + chat.title + "»");
      remove.addEventListener("click", () => deleteChat(chat, row));
      row.append(button, remove);
      return row;
    });
    recentChats.replaceChildren(...rows);
    recentStatus.hidden = chats.length > 0;
    recentStatus.textContent = "Пока нет диалогов";
  } catch {
    recentStatus.hidden = false;
    recentStatus.textContent = "Не удалось загрузить список диалогов.";
  }
}

async function deleteChat(chat, row) {
  if (pending || !window.confirm("Удалить диалог «" + chat.title + "» вместе с сообщениями?")) return;
  setPending(true);
  const isOpen = session === chat.id;
  let removed = false;
  try {
    const response = await fetch("/api/chats/" + encodeURIComponent(chat.id), { method: "DELETE" });
    if (!response.ok && response.status !== 404) throw new Error("Не удалось удалить диалог.");
    row.remove();
    removed = true;
    if (isOpen) reset();
    recentStatus.hidden = recentChats.childElementCount > 0;
    recentStatus.textContent = "Пока нет диалогов";
    hint.textContent = "Диалог удалён.";
  } catch {
    hint.textContent = "Не удалось удалить диалог.";
  } finally {
    setPending(false);
    if (removed) {
      const focus = isOpen && ready ? input : recentChats.querySelector(".recent-chat") || resetButton;
      focus.focus();
    }
  }
}

async function openChat(id) {
  if (pending) return;
  setPending(true);
  hint.textContent = "Загружаю диалог…";
  try {
    const response = await fetch("/api/chats/" + encodeURIComponent(id), { cache: "no-store" });
    if (!response.ok) {
      if (response.status === 404 && session === null) selectSession(null);
      throw new Error(response.status === 404 ? "Диалог не найден." : "Не удалось открыть диалог.");
    }
    const turns = await response.json();
    const transcript = document.createDocumentFragment();
    for (const turn of turns) {
      const card = el("article", undefined, "message answer");
      showAnswer(card, turn.result);
      transcript.append(el("article", turn.question, "message user"), card);
    }
    messages.replaceChildren(transcript);
    welcome.hidden = true;
    messages.hidden = false;
    input.value = "";
    selectSession(id);
    conversation.scrollTop = conversation.scrollHeight;
    hint.textContent = readyHint;
  } catch (error) {
    hint.textContent = error.message || "Не удалось открыть диалог.";
  } finally {
    setPending(false);
  }
}

async function ask(question) {
  question = question.trim();
  if (!ready || pending || !question || question.length > input.maxLength) return;
  setPending(true);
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
    selectSession(result.session_id);
    showAnswer(card, result);
    hint.textContent = "Ответ получен";
    await loadChats();
  } catch (error) {
    card.textContent = error.message || "Не удалось получить ответ.";
    input.value = question;
    hint.textContent = "Ошибка запроса";
  } finally {
    setPending(false);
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
  } catch {
    readyHint = "Не удалось подключиться к серверу аналитики.";
  }
  hint.textContent = readyHint;
}

async function start() {
  setPending(true);
  await Promise.all([loadConfig(), loadChats()]);
  setPending(false);
  const saved = new URLSearchParams(location.search).get("chat");
  if (saved) await openChat(saved);
}

start();
