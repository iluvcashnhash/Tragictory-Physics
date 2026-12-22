// Quiz questions, numeric problems and the reader's progress.
// progress[topic id][item key] = {solved: ever, last: latest result}
let progress = {};

function state(topic, item) {
  return progress[topic.id]?.[item.key];
}
function remember(topic, item, correct) {
  const entry = ((progress[topic.id] ??= {})[item.key] ??= { solved: false });
  entry.last = correct;
  entry.solved ||= correct;
}
function tasks(topic) {
  return [...topic.questions, ...topic.problems];
}
function solvedCount(topic) {
  return tasks(topic).filter((item) => state(topic, item)?.solved).length;
}
function isComplete(topic) {
  const total = tasks(topic).length;
  return total > 0 && solvedCount(topic) === total;
}
function mistakes() {
  return topics.flatMap((topic) =>
    tasks(topic)
      .filter((item) => state(topic, item)?.last === false)
      .map((item) => ({ topic, item })),
  );
}

function element(tag, className, html = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.innerHTML = html;
  return el;
}

function questionCard(topic, question, onRight = () => {}) {
  const card = element("div", "task", `<h2>${rich(question.question_text)}</h2>`);
  const grid = element("div", "options");
  const feedback = element("div", "feedback");
  feedback.setAttribute("aria-live", "polite");
  question.options.forEach((option, index) => {
    const button = element("button", "answer", rich(option));
    button.onclick = () => {
      const correct = index === question.correct_index;
      for (const b of grid.children) b.className = "answer";
      button.classList.add(correct ? "correct" : "wrong");
      feedback.innerHTML = correct
        ? `<p><b>Верно! Трагедии удалось избежать.</b></p>${question.explanation ? `<p>${rich(question.explanation)}</p>` : ""}`
        : "<p>Небольшая трагедия. Попробуем ещё раз?</p>";
      remember(topic, question, correct);
      lab.answered(topic.id, question.key, correct, saved);
      if (correct) onRight(feedback);
    };
    grid.append(button);
  });
  card.append(grid, feedback);
  return card;
}

function saved(ok) {
  if (ok === false && !document.querySelector(".unsaved"))
    main.prepend(
      element(
        "p",
        "unsaved",
        "Не удалось сохранить прогресс. Проверьте, есть ли место на диске и доступ к папке программы.",
      ),
    );
}

function problemCard(topic, problem, number) {
  const mark = "●".repeat(problem.difficulty || 1);
  const card = element(
    "div",
    "task",
    `<small>${number ? `Задача ${number} · ` : ""}<span title="Сложность">${mark}</span></small>
     <div class=statement>${rich(problem.text)}</div>
     <form><label>Ответ <input inputmode="text" autocomplete="off" aria-label="Числовой ответ"></label>
     <span>${escapeText(problem.unit || "")}</span><button class=btn>Проверить</button></form>
     <div class=feedback aria-live=polite></div>
     <div class=actions><button class=hint>Подсказка</button><button class=solution>Решение</button></div>
     <div class=help></div>`,
  );
  const [feedback, help] = [".feedback", ".help"].map((s) => card.querySelector(s));
  const hint = card.querySelector(".hint");
  const status = {
    right: "<p><b>Верно! Сверьте ход мысли с решением.</b></p>",
    wrong: "<p>Пока не сходится. Проверьте единицы и порядок величины.</p>",
    invalid:
      "<p>Введите одно число без единиц, например 1,5 или 3·10^8.</p>",
  };
  const show = (result) => {
    feedback.className = "feedback " + result;
    feedback.innerHTML = status[result];
  };
  if (state(topic, problem)?.solved) feedback.innerHTML = "<p>Уже решена.</p>";
  card.querySelector("form").onsubmit = (event) => {
    event.preventDefault();
    lab.solve(topic.id, problem.key, card.querySelector("input").value, (reply) => {
      const [result, unsaved] = reply.split("-");
      if (unsaved) saved(false);
      else if (result !== "invalid")
        remember(topic, problem, result === "right");
      show(result);
    });
  };
  let shown = 0;
  hint.onclick = () => {
    help.append(element("div", "note", `<p>${rich(problem.hints[shown++])}</p>`));
    hint.textContent = "Ещё подсказка";
    hint.disabled = shown >= problem.hints.length;
  };
  hint.disabled = !problem.hints?.length;
  card.querySelector(".solution").onclick = (event) => {
    help.append(element("div", "worked", rich(problem.solution)));
    event.target.disabled = true;
  };
  return card;
}
