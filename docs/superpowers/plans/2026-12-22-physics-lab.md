# Physics Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Обновить приложение и оформление GitHub по принятому макету.

**Architecture:** Контроллер связывает каталог SQLite с локальным интерфейсом WebEngine и виджетами опытов. Ресурсы поставляются с программой, изменяемая база хранится отдельно.

**Tech Stack:** Python, PyQt6, Qt WebEngine, pyqtgraph, SQLite, PyInstaller.

**Spec:** [Physics Lab](../specs/2026-12-22-physics-lab-design.md)

## Global Constraints

Сохраняем название, русскую программу 7–11 классов, модели и существующие данные. Интернет во время урока не требуется.

## Review Focus

- Пустая база получает 42 темы.
- Повторный запуск сохраняет локальные изменения.
- Поиск по всем классам находит длинные названия.
- Тема без опыта не открывает предыдущую симуляцию.
- Сборка запускается вне каталога проекта.

### Task 1: Курс
- [x] Проверить в tests/test_course.py пустую и заполненную временные базы, 42 темы и 19 доступных опытов.
- [x] Запустить `python -m unittest discover -s tests` и подтвердить сбой на старом запуске.
- [x] В src/model/seed_data.py добавить ensure_course() для пустой базы и вызвать из main.py. Отделить путь пользователя в src/model/db_setup.py.
- [x] Повторить тесты и зафиксировать изменение.

### Task 2: Интерфейс
- [x] Написать tests/test_ui.py для маршрута главная → поиск → теория → опыт → тест, повторного ответа и темы без опыта. Подтвердить сбой до замены экранов.
- [x] Передавать данные DatabaseManager в assets/lab через src/controller/main_controller.py и src/view/main_window.py. Оформить четыре режима, логотип, формулы, обратную связь и навигацию.
- [x] Обновить assets/style.qss и src/view/simulations, проверить измерения баллистики и открытие каждого доступного опыта.
- [x] Запустить тесты, проверить снимки окон и зафиксировать изменения.

### Task 3: Поставка
- [x] Проверить запуск из чистого каталога, исключить зависимость от data в build.py, включить динамические модули и ресурсы.
- [x] Добавить .github/workflows/ci.yml для тестов и упаковки. Проверить `python build.py` и запуск пакета.
- [x] Убрать неиспользуемые копии после проверки импортов. В README.md разместить снимки, запуск, сборку и порядок расширения курса.
- [x] Проверить diff и состояние origin/main, опубликовать изменения на GitHub, сверить коммит и CI.
