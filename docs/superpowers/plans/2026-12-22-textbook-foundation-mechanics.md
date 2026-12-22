# План: основа учебника и механика

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Дать приложению карту программы, полный урок, лабораторный журнал, прогресс и всю механику.

**Architecture:** Модули уроков и `curriculum.py` синхронизируются с SQLite по `slug` и отпечатку. Контроллер отдаёт снимок курса локальным страницам. Опыт — это модель numpy с описанием, которую показывает общий стенд Qt.

**Tech Stack:** Python 3.13, PyQt6, Qt WebEngine, pyqtgraph, numpy, SQLite, KaTeX.

**Spec:** [Учебник и лаборатория](../specs/2026-12-22-textbook-foundation-mechanics-design.md)

## Global Constraints

- Приложение работает без интернета, интерфейс и уроки на русском.
- Новых зависимостей нет.
- `slug` тем и `id` задач постоянны.
- Правки, прогресс и журналы пользователя не теряются.
- 5–8 вопросов, от 2 примеров и от 3 задач в каждом уроке механики.

## Review Focus

- База 0.1 с частично правленными уроками: правленые остаются, остальные обновляются (задача 2).
- Урок удалён пользователем: не появляется снова (задача 2).
- Ответ `1,5·10^3`, `1.5e3`, `−2`, пустая строка, `nan` (задача 3).
- Предельные параметры опытов: нет NaN и бесконечных циклов (задача 5).
- Журнал с одной точкой или одинаковыми x: понятное сообщение вместо сбоя (задача 5).

### Task 1: Карта и формат урока
**Files:** `src/model/curriculum.py`, `src/model/content/registry.py`, `src/model/content_check.py`, `docs/authoring.md`, `scripts/generate_curriculum.py`, `tests/test_content.py`
**Produces:** `ENTRIES`, `BY_TITLE`, `BY_SLUG`, `grade_label(int) -> str`, `lesson_issues(dict, complete=True) -> list[str]`
- [ ] Тест: все зарегистрированные уроки есть в карте, все готовые уроки механики без замечаний.
- [ ] Генератор создаёт заготовку одной темы из карты, существующий файл не трогает.

### Task 2: Обновляемая база
**Files:** `src/model/db_setup.py`, `src/model/seed_data.py`, `src/model/fingerprint.py`, `src/model/legacy_course.py`, `tests/test_course.py`
**Produces:** `seed_data.ensure_course()` — вставляет, обновляет, сохраняет правки; схема v2 с `course_items`, `attempts`, `lab_reports`, `topics.details_json`, `questions.explanation`
- [ ] Тесты: база 0.1 → обновление; правка, удаление, переименование, удалённая тема; копия перед миграцией; повторный запуск ничего не меняет; прогресс переживает обновление.

### Task 3: Прогресс и проверка ответов
**Files:** `src/model/answers.py`, `src/model/db_manager.py`, `tests/test_progress.py`
**Produces:** `parse_number(str) -> float | None`, `is_correct(float, float, float) -> bool`, `DatabaseManager.record_attempt(topic_id, item_key, correct)`, `.progress()`, `.save_report()`, `.load_report()`
- [ ] Тесты на форматы чисел, повторение ошибок и продолжение.

### Task 4: Интерфейс учебника
**Files:** `assets/lab/{index.html,lab.css,content.js,lab.js,practice.js}`, `src/controller/main_controller.py`, `tests/test_ui.py`
**Produces:** страницы `home`, `program`, `labs`, `review`; вкладки урока `theory`, `examples`, `experiment`, `quiz`, `problems`; `go(page)`
- [ ] Тест: главная → карта → урок → задача → прогресс → повторение; опасная разметка из базы не исполняется.

### Task 5: Стенд, журнал и опыты механики
**Files:** `src/model/experiments/`, `src/model/lab_analysis.py`, `src/view/bench.py`, `src/view/journal.py`, `src/view/main_window.py`, `tests/test_experiments.py`
**Produces:** `Experiment`, `Parameter`, `Quantity`, `Run`, `EXPERIMENTS: dict[str, Experiment]`, `fit_line(x, y) -> Fit`
- [ ] 14 новых опытов, журналы для 10 прежних опытов механики.
- [ ] Каждая модель сверена с аналитикой или законом сохранения и проверена на границах параметров.

### Task 6: Уроки механики
**Files:** `src/model/content/{grade_7,grade_9,grade_10,grade_11,general,theory}/`
- [ ] 37 новых уроков, 20 существующих дополнены. `python -m src.model.content_check` без замечаний по механике.

### Task 7: Поставка
**Files:** `src/version.py`, `CHANGELOG.md`, `README.md`, `src/smoke.py`, `build.py`, снимки в `docs/images`
- [ ] Все тесты, сборка и `--smoke-test`, независимая проверка физики и кода, публикация ветки.
