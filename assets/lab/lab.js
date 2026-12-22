// Pages of the textbook. Data arrives once from Python through QWebChannel.
const nav = document.querySelector("header nav"),
  main = document.querySelector("main");
const GLOBAL_PAGES = {
  home: "Главная",
  program: "Программа",
  labs: "Лаборатория",
  review: "Прогресс",
};
const LESSON_PAGES = {
  theory: "Теория",
  examples: "Примеры",
  experiment: "Эксперимент",
  quiz: "Тест",
  problems: "Задачи",
};
const play =
  '<svg width="16" height="16" viewBox="0 0 16 16"><path fill="currentColor" d="M3 1L15 8L3 15Z"/></svg>';
const start = `<button class=btn onclick="go('experiment')">${play} Начать опыт</button>`;
let lab,
  topics = [],
  levels = [],
  program = [],
  current,
  featured,
  resume,
  grade,
  level = "all",
  page;

const byId = (id) => topics.find((t) => t.id === id);
const levelOf = (topic) =>
  topic.grade < 10 ? "basic" : { 10: "advanced", 11: "advanced", 12: "general", 13: "theory" }[topic.grade];
const bySlug = (slug) => topics.find((t) => t.slug === slug);

function available(name) {
  return {
    examples: current?.examples.length > 0,
    experiment: current?.experiment,
    quiz: current?.questions.length > 0,
    problems: current?.problems.length > 0,
  }[name] ?? true;
}

function go(name) {
  if (name === "home") current = featured;
  if (!current || !available(name)) return;
  if (name === "experiment") {
    lab.experiment(current.id);
    return;
  }
  page = name;
  window.scrollTo(0, 0);
  nav.innerHTML = Object.entries(GLOBAL_PAGES)
    .map(
      ([key, title]) =>
        `<button ${key === name ? 'aria-current="page" class=on' : ""} onclick="go('${key}')">${title}</button>`,
    )
    .join("");
  if (name in LESSON_PAGES) lessonHeader();
  else main.innerHTML = "";
  ({ home, program: programPage, labs, review, theory, examples, quiz, problems })[name]();
}

function openLesson(topic, name = "theory") {
  current = topic;
  grade = topic.grade;
  if (finder.open) finder.close();
  resume = topic;
  lab.opened(topic.id);
  go(name);
}

function lessonHeader() {
  const total = tasks(current).length;
  main.innerHTML = `<div class=meta>${escapeText(current.level)}${total ? `<i></i> Решено ${solvedCount(current)} из ${total}` : ""}</div>
    <h1 class=sub>${escapeText(current.title)}</h1>
    <nav class=lesson aria-label="Разделы урока">${Object.entries(LESSON_PAGES)
      .filter(([key]) => available(key))
      .map(
        ([key, title]) =>
          `<button ${key === page ? 'aria-current="page" class=on' : ""} onclick="go('${key}')">${title}</button>`,
      )
      .join("")}</nav>`;
}

// Home ---------------------------------------------------------------------
function home() {
  const ball = featured.title === "Баллистическое движение";
  const done = resume && isComplete(resume);
  main.innerHTML = `<section class=hero><canvas id=space aria-hidden=true></canvas>
 <div class=meta>${escapeText(featured.level)} ${ball ? "<i></i> Механика" : ""}</div>
 <h1>${ball ? "Баллистическое<br>движение" : escapeText(featured.title)}</h1>
 <p>${ball ? "Как запустить мяч дальше всего? Меняйте угол броска и наблюдайте за траекторией." : "Выберите тему и откройте урок."}</p>
 <div class=actions>${featured.experiment ? start : ""}<button onclick="openLesson(featured)">К теории　→</button></div></section>
 ${
   resume
     ? `<button class="resume row" onclick="openLesson(resume)"><span><small>${done ? "Последний урок пройден" : "Продолжить"}</small>${escapeText(resume.title)}</span><b>→</b></button>`
     : ""
 }
 <div class="row section"><h2>Темы курса</h2><div class=tabs></div></div><div class=grid></div>`;
  hero();
  cards(grade);
}

function cards(value) {
  grade = value;
  const short = { 12: "Общая физика", 13: "Теорфизика" };
  document.querySelector(".tabs").innerHTML = [
    ...new Set(topics.map((t) => t.grade)),
  ]
    .map((n) => {
      const title = short[n] || (n === value ? `${n} класс` : n);
      return `<button aria-label="${short[n] || n + " класс"}" aria-pressed="${n === value}" onclick="cards(${n})" class="${n === value ? "on" : ""}">${title}</button>`;
    })
    .join("");
  const grid = document.querySelector(".grid");
  grid.replaceChildren();
  for (const t of topics.filter((t) => t.grade === grade)) {
    const parts = [
      t.experiment && "Опыт",
      t.questions.length && "Тест",
      t.problems.length && "Задачи",
    ].filter(Boolean);
    addCard(
      grid,
      t,
      `<div class=row><div>${escapeText(t.title)}<small>${["Теория", ...parts].join(" · ")}</small>${meter(t)}</div><b>↗</b></div>`,
      () => openLesson(t),
    );
  }
  paintCards();
}

function meter(topic) {
  const total = tasks(topic).length,
    solved = solvedCount(topic);
  if (!solved) return "";
  return `<span class=meter role=img aria-label="Решено ${solved} из ${total}"><span style="width:${(100 * solved) / total}%"></span></span>`;
}

// Pictures are drawn only when their cards come into view.
const painter = new IntersectionObserver((entries) => {
  for (const { isIntersecting, target } of entries)
    if (isIntersecting) {
      painter.unobserve(target);
      illustrate(target, target.topic);
    }
}, { rootMargin: "300px" });
function paintCards() {
  painter.disconnect();
  for (const el of document.querySelectorAll(".card canvas")) painter.observe(el);
}
function addCard(grid, topic, html, open) {
  const card = element("button", "card", `<canvas aria-hidden=true></canvas>${html}`);
  card.querySelector("canvas").topic = topic;
  card.onclick = open;
  grid.append(card);
}
function levelFilter(target) {
  return `<div class="tabs filter" role=group aria-label="Уровень">${[{ id: "all", title: "Все уровни" }, ...levels]
    .map(
      (x) =>
        `<button aria-pressed="${x.id === level}" class="${x.id === level ? "on" : ""}" onclick="level='${x.id}';go('${target}')">${x.title}</button>`,
    )
    .join("")}</div>`;
}

// Programme ----------------------------------------------------------------
function lessonCount(n) {
  const form =
    n % 10 === 1 && n % 100 !== 11
      ? "урок"
      : [2, 3, 4].includes(n % 10) && ![12, 13, 14].includes(n % 100)
        ? "урока"
        : "уроков";
  return `${n} ${form}`;
}
function programPage() {
  const all = program.flatMap((s) => s.lessons);
  const ready = all.filter((x) => x.topic).length;
  main.innerHTML = `<h1 class=sub>Программа</h1>
    <p class=lead>Физика от первых уроков до теоретического курса. ${
      ready === all.length
        ? `Уроков: ${ready}.`
        : `Готово уроков: ${ready} из ${all.length}. Остальные темы готовятся.`
    }</p>${levelFilter("program")}`;
  for (const section of program) {
    const lessons = section.lessons.filter((x) => level === "all" || x.level === level);
    if (!lessons.length) continue;
    const count = lessons.filter((x) => x.topic).length;
    const box = element(
      "section",
      "chapter",
      `<div class=row><h2>${section.title}</h2><small>${count === lessons.length ? lessonCount(count) : count ? `${count} из ${lessons.length}` : "Готовится"}</small></div>`,
    );
    for (const { id, title } of levels) {
      const group = lessons.filter((x) => x.level === id);
      if (!group.length) continue;
      box.append(element("h3", "", title));
      const list = element("ul", "map");
      for (const lesson of group) {
        const item = document.createElement("li");
        const topic = lesson.topic && byId(lesson.topic);
        if (topic) {
          const button = element(
            "button",
            "",
            `<span>${escapeText(topic.title)}</span><small>${isComplete(topic) ? "✓ Пройден" : lesson.label}</small>`,
          );
          button.onclick = () => openLesson(topic);
          item.append(button);
        } else {
          item.className = "planned";
          item.innerHTML = `<span>${escapeText(lesson.title)}</span><small>Готовится</small>`;
        }
        list.append(item);
      }
      box.append(list);
    }
    main.append(box);
  }
}

// Laboratory ---------------------------------------------------------------
function labs() {
  const all = topics.filter((t) => t.experiment);
  const list = all.filter((t) => level === "all" || levelOf(t) === level);
  main.innerHTML = `<h1 class=sub>Лаборатория</h1>
    <p class=lead>Опытов: ${all.length}. В каждом есть задание, таблица измерений, график с погрешностью и место для вывода.</p>${levelFilter("labs")}`;
  const sections = [
    ...program,
    { id: null, title: "Мои темы" },
  ];
  for (const section of sections) {
    const group = list.filter((t) => t.section === section.id);
    if (!group.length) continue;
    main.append(element("h2", "section", section.title));
    const grid = element("div", "grid");
    for (const t of group) {
      addCard(
        grid,
        t,
        `<div class=row><div>${escapeText(t.title)}<small>${escapeText(t.level)}</small><p>${escapeText(t.goal)}</p></div><b>↗</b></div>`,
        () => {
          openLesson(t);
          go("experiment");
        },
      );
    }
    main.append(grid);
  }
  paintCards();
}

// Progress -----------------------------------------------------------------
function review() {
  const withTasks = topics.filter((t) => tasks(t).length);
  const total = withTasks.reduce((n, t) => n + tasks(t).length, 0);
  const solved = withTasks.reduce((n, t) => n + solvedCount(t), 0);
  const wrong = mistakes();
  main.innerHTML = `<h1 class=sub>Прогресс</h1>
    <div class=stats><div><b>${solved}</b><small>заданий решено из ${total}</small></div>
    <div><b>${withTasks.filter(isComplete).length}</b><small>уроков пройдено из ${withTasks.length}</small></div>
    <div><b>${wrong.length}</b><small>ошибок ждут повторения</small></div></div>`;
  const begun = withTasks.filter((t) => solvedCount(t) && !isComplete(t));
  if (begun.length) {
    main.append(element("h2", "section", "Начатые уроки"));
    const list = element("ul", "map");
    for (const t of begun) {
      const item = document.createElement("li");
      const button = element(
        "button",
        "",
        `<span>${escapeText(t.title)}</span><small>${solvedCount(t)} из ${tasks(t).length}</small>`,
      );
      button.onclick = () => openLesson(t);
      item.append(button);
      list.append(item);
    }
    main.append(list);
  }
  main.append(element("h2", "section", "Повторить ошибки"));
  if (!wrong.length) {
    main.append(
      element(
        "p",
        "lead",
        solved
          ? "Все ошибки исправлены."
          : "Здесь появятся задания, в которых вы ошиблись. Начните с любого урока.",
      ),
    );
    return;
  }
  for (const { topic, item } of wrong.slice(0, 20)) {
    const box = element("article", "panel");
    const link = element("button", "source", escapeText(`${topic.level} · ${topic.title}`));
    link.onclick = () => openLesson(topic);
    box.append(link, item.options ? questionCard(topic, item) : problemCard(topic, item));
    main.append(box);
  }
  if (wrong.length > 20)
    main.append(element("p", "lead", `Показаны первые 20 из ${wrong.length}.`));
}

// Lesson -------------------------------------------------------------------
function theory() {
  const article = element("article", "panel");
  const before = current.prerequisites.map(bySlug).filter(Boolean);
  if (before.length || current.outcomes.length) {
    const intro = element("div", "intro");
    if (current.outcomes.length)
      intro.append(
        element(
          "div",
          "",
          `<h4>Вы научитесь</h4><ul>${current.outcomes.map((x) => `<li>${rich(x)}</li>`).join("")}</ul>`,
        ),
      );
    if (before.length) {
      const box = element("div", "", "<h4>Полезно знать заранее</h4>");
      for (const topic of before) {
        const link = element("button", "source", escapeText(topic.title));
        link.onclick = () => openLesson(topic);
        box.append(link);
      }
      intro.append(box);
    }
    article.append(intro);
  }
  article.insertAdjacentHTML("beforeend", rich(current.theory));
  if (current.formulas.length)
    article.insertAdjacentHTML("beforeend", "<h3>Формулы</h3>");
  for (const f of current.formulas) {
    const block = element("div", "eq");
    block.append(tex(f.formula_latex.trim().replace(/^\$\$|\$\$$/g, ""), true));
    block.append(element("p", "", rich(f.description || "")));
    article.append(block);
  }
  main.append(article);
  const next = Object.keys(LESSON_PAGES).filter((x) => x !== "theory" && available(x));
  main.append(
    element(
      "div",
      "actions after",
      next
        .map((x) => (x === "experiment" ? start : `<button onclick="go('${x}')">${LESSON_PAGES[x]} →</button>`))
        .join(""),
    ),
  );
}

function examples() {
  current.examples.forEach((example, index) => {
    main.append(
      element(
        "article",
        "panel",
        `<small>Пример ${index + 1}</small><h2>${rich(example.title)}</h2>${rich(example.task)}
         <details><summary>Показать решение</summary><div class=worked>${rich(example.solution)}</div></details>`,
      ),
    );
  });
}

function quiz(index = null) {
  const list = current.questions;
  // Start from the first question that has not been solved yet.
  index ??= Math.max(0, list.findIndex((q) => !state(current, q)?.solved));
  main.querySelector("article")?.remove();
  const article = element(
    "article",
    "panel",
    `<div class=dots>${list
      .map((q, i) => {
        const done = state(current, q)?.solved;
        return `<button aria-label="Вопрос ${i + 1}${done ? ", решён" : ""}" class="${done ? "done " : ""}${i === index ? "on" : ""}" ${i === index ? "aria-current=true" : ""} onclick="quiz(${i})">${i + 1}</button>`;
      })
      .join("")}</div>`,
  );
  article.append(
    questionCard(current, list[index], (feedback) => {
      article.querySelectorAll(".dots button")[index].classList.add("done");
      feedback.insertAdjacentHTML(
        "beforeend",
        index + 1 < list.length
          ? `<button class=btn onclick="quiz(${index + 1})">Следующий вопрос →</button>`
          : available("problems")
            ? `<button class=btn onclick="go('problems')">К задачам →</button>`
            : "",
      );
    }),
  );
  main.append(article);
}

function problems() {
  current.problems.forEach((problem, index) => {
    const article = element("article", "panel");
    article.append(problemCard(current, problem, index + 1));
    main.append(article);
  });
}

// Search -------------------------------------------------------------------
function list() {
  results.replaceChildren();
  const normalize = (s) => s.toLowerCase().replaceAll("ё", "е").trim();
  const words = normalize(query.value).split(/\s+/);
  for (const t of topics.filter((t) => {
    const title = normalize(t.title);
    return words.every((word) => title.includes(word));
  })) {
    const b = document.createElement("button");
    b.textContent = t.level + " · " + t.title;
    b.onclick = () => openLesson(t);
    results.append(b);
  }
  if (!results.childElementCount)
    results.textContent = "Ничего не найдено. Попробуйте другое название.";
}

let resizing;
window.onresize = () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => {
    if (page === "home") hero();
    paintCards();
  }, 80);
};
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.code === "KeyK" && !finder.open) {
    e.preventDefault();
    document.querySelector("header>button:last-child").click();
  }
});
new QWebChannel(qt.webChannelTransport, (channel) => {
  lab = channel.objects.lab;
  lab.course((data) => {
    ({ topics, levels, program, progress } = JSON.parse(data));
    resume = byId(JSON.parse(data).resume);
    featured =
      topics.find((t) => t.title === "Баллистическое движение") || topics[0];
    current = featured;
    grade = resume?.grade ?? current.grade;
    go("home");
  });
});
