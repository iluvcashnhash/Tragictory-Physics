const nav = document.querySelector("nav"),
  main = document.querySelector("main");
const names = ["Главная", "Теория", "Эксперимент", "Тест"];
const play =
  '<svg width="16" height="16" viewBox="0 0 16 16"><path fill="currentColor" d="M3 1L15 8L3 15Z"/></svg>';
const start =
  '<button class=btn onclick="go(2)">' + play + " Начать опыт</button>";
let lab,
  topics = [],
  current,
  featured,
  grade,
  page,
  question;
function escapeText(value) {
  const el = document.createElement("span");
  el.textContent = value;
  return el.innerHTML;
}
// Course markup is limited to the typography used by the textbook.
function chapter(html) {
  const template = document.createElement("template");
  template.innerHTML = html;
  for (const node of template.content.querySelectorAll("*")) {
    if (!/^(H[234]|P|UL|OL|LI|I|B|STRONG|EM|SUP|SUB|BR)$/.test(node.tagName))
      node.replaceWith(node.textContent);
    else for (const key of node.getAttributeNames()) node.removeAttribute(key);
  }
  return template.innerHTML;
}
function available(n) {
  return n === 2
    ? current.experiment
    : n === 3
      ? current.questions.length > 0
      : true;
}
function go(n) {
  if (n === 0) current = featured;
  if (!current || !available(n)) return;
  if (n === 2) {
    lab.experiment(current.id);
    return;
  }
  page = n;
  window.scrollTo(0, 0);
  nav.innerHTML = names
    .map(
      (s, i) =>
        `<button ${available(i) ? "" : "disabled"} ${i === n ? 'aria-current="page" class=on' : ""} onclick="go(${i})">${s}</button>`,
    )
    .join("");
  if (n === 0) {
    home();
    return;
  }
  main.innerHTML = `<div class=meta>${current.grade} класс</div><h1 class=sub>${escapeText(current.title)}</h1>`;
  if (n === 1) theory();
  else quiz(0);
}
function home() {
  const ball = featured.title === "Баллистическое движение";
  main.innerHTML = `<section class=hero><canvas id=space aria-hidden=true></canvas>
 <div class=meta>${featured.grade} класс ${ball ? "<i></i> Механика" : ""}</div>
 <h1>${ball ? "Баллистическое<br>движение" : escapeText(featured.title)}</h1>
 <p>${ball ? "Как запустить мяч дальше всего? Меняйте угол броска и наблюдайте за траекторией." : "Выберите тему и откройте урок."}</p>
 <div class=actions>${featured.experiment ? start.replace("go(2)", "openLesson(featured,2)") : ""}<button onclick="openLesson(featured,1)">К теории　→</button></div></section>
 <div class="row section"><h2>Темы курса</h2><div class=tabs></div></div><div class=grid></div>`;
  hero();
  cards(grade);
}
function cards(g) {
  grade = g;
  document.querySelector(".tabs").innerHTML = [
    ...new Set(topics.map((t) => t.grade)),
  ]
    .map(
      (n) =>
        `<button aria-label="${n} класс" aria-pressed="${n === g}" onclick="cards(${n})" class="${n === g ? "on" : ""}">${n}${n === g ? " класс" : ""}</button>`,
    )
    .join("");
  const grid = document.querySelector(".grid");
  grid.replaceChildren();
  for (const t of topics.filter((t) => t.grade === grade)) {
    const b = document.createElement("button");
    b.className = "card";
    b.innerHTML = `<canvas aria-hidden=true></canvas><div class=row><div>${escapeText(t.title)}<small>${t.experiment ? "С экспериментом" : "Теория"}${t.questions.length ? " · Тест" : ""}</small></div><b>↗</b></div>`;
    b.onclick = () => openLesson(t, 1);
    grid.append(b);
  }
  paintCards();
}
function paintCards() {
  for (const el of document.querySelectorAll(".card canvas"))
    illustrate(el, el.nextElementSibling.innerText);
}
function openLesson(t, n) {
  current = t;
  grade = t.grade;
  if (finder.open) finder.close();
  go(n);
}
function list() {
  results.replaceChildren();
  const normalize = (s) => s.toLowerCase().replaceAll("ё", "е").trim();
  for (const t of topics.filter((t) =>
    normalize(t.title).includes(normalize(query.value)),
  )) {
    const b = document.createElement("button");
    b.textContent = t.grade + " класс · " + t.title;
    b.onclick = () => openLesson(t, 1);
    results.append(b);
  }
  if (!results.childElementCount)
    results.textContent = "Ничего не найдено. Попробуйте другое название.";
}
function theory() {
  const actions = `<div class="actions tools">${current.experiment ? start : ""}${available(3) ? '<button onclick="go(3)">Пройти тест →</button>' : ""}</div>`;
  main.insertAdjacentHTML(
    "beforeend",
    actions + "<article class=panel>" + chapter(current.theory) + "</article>",
  );
  const article = main.querySelector("article");
  if (current.formulas.length)
    article.insertAdjacentHTML("beforeend", "<h3>Формулы</h3>");
  for (const f of current.formulas) {
    const block = document.createElement("div");
    block.className = "eq";
    katex.render(f.formula_latex.trim().replace(/^\$\$|\$\$$/g, ""), block, {
      displayMode: true,
      throwOnError: false,
    });
    const p = document.createElement("p");
    p.textContent = f.description;
    block.append(p);
    article.append(block);
  }
  article.insertAdjacentHTML("beforeend", actions);
}
function quiz(index) {
  question = current.questions[index];
  main.querySelector("article")?.remove();
  main.insertAdjacentHTML(
    "beforeend",
    `<article class=panel><small>Проверка знаний · ${index + 1} из ${current.questions.length}</small><h2 style="margin-top:20px">${escapeText(question.question_text)}</h2><div class=grid style="grid-template-columns:1fr 1fr">${question.options.map((x, i) => `<button class=answer onclick="check(this,${i})">${escapeText(x)}</button>`).join("")}</div><p id=feedback aria-live=polite></p><div class=actions><button class=btn onclick="go(1)">К теории</button>${current.experiment ? '<button onclick="go(2)">Проверить в опыте</button>' : ""}</div></article>`,
  );
}
function check(el, i) {
  const correct = i === question.correct_index;
  document.querySelectorAll(".answer").forEach((b) => (b.className = "answer"));
  el.classList.add(correct ? "correct" : "wrong");
  feedback.textContent = correct
    ? "Верно! Трагедии удалось избежать."
    : "Небольшая трагедия. Попробуем ещё раз?";
  const next = current.questions.indexOf(question) + 1;
  if (correct && next < current.questions.length)
    feedback.insertAdjacentHTML(
      "beforeend",
      ` <button onclick="quiz(${next})">Следующий вопрос →</button>`,
    );
}
window.onresize = () => {
  if (page === 0) {
    hero();
    paintCards();
  }
};
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && !finder.open) {
    e.preventDefault();
    document.querySelector("header>button:last-child").click();
  }
});
new QWebChannel(qt.webChannelTransport, (channel) => {
  lab = channel.objects.lab;
  lab.course((data) => {
    topics = JSON.parse(data);
    current = featured =
      topics.find((t) => t.title === "Баллистическое движение") || topics[0];
    grade = current.grade;
    go(0);
  });
});
