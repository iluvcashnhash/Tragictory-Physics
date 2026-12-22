<div align="center">
  <img src="assets/mark.svg" alt="" width="76">
  <h1>Tragictory Physics</h1>
  <p><strong>У каждой трагедии есть траектория.</strong></p>
  <p>Интерактивный учебник и лаборатория физики: от 7 класса до университета</p>
  <p><a href="#start">Запуск</a> · <a href="#build">Сборка</a> · <a href="#course">Разработка</a></p>
</div>

![Главная страница с траекторией броска и каталогом тем](docs/images/home.png)

Под каким углом бросить мяч, чтобы он улетел дальше всего? Начните с 30°, запомните дальность, затем попробуйте 60°. Что изменилось на графике? Сравните обе траектории с броском под углом 45° и повторите опыт на Луне.

В приложении **197 уроков и 128 опытов**: от первых уроков 7 класса до уравнений Эйнштейна и квантовой электродинамики. Десять разделов и четыре уровня показаны на странице «Программа».

В каждом уроке есть теория с выводами, разобранные примеры, тест с пояснениями и задачи с подсказками. Прогресс и ошибки сохраняются, их можно повторить. В опытах можно записывать измерения в журнал, строить график и оценивать погрешность.

Учебные материалы и шрифты хранятся локально. Чтобы найти тему по названию во всех классах, нажмите на лупу или используйте ⌘K / Ctrl+K. Из эксперимента можно выйти по Esc.

![Карта потенциала двух зарядов](docs/images/experiment.png)

| Теория | Проверка знаний |
| --- | --- |
| ![Урок с формулами и рисунком](docs/images/theory.png) | ![Задача с подсказкой](docs/images/quiz.png) |

| Журнал опыта | Лаборатория |
| --- | --- |
| ![Таблица измерений и график](docs/images/journal.png) | ![Каталог опытов](docs/images/labs.png) |

Название соединяет *trajectory* и *tragedy*. Ошибиться в лаборатории можно сколько угодно. Попробуйте бросок под углом 0°.

<a id="start"></a>
## Запуск из исходников

Понадобится Python 3.13. В каталоге проекта создайте окружение командой `python3 -m venv .venv` (Windows — `py -3.13 -m venv .venv`). Активируйте его через `source .venv/bin/activate` или `.venv\Scripts\Activate.ps1` в PowerShell.

```sh
python -m pip install -r requirements.txt
python main.py
```

При первом запуске программа заполняет пустую базу SQLite. Файл `physics_data.sqlite` находится в папке `Tragictory Physics` в системном каталоге данных пользователя. При запуске из исходников сохраняется поддержка старой базы `data/physics_data.sqlite`. Переменная `TRAGICTORY_DATA_DIR` задаёт приоритетный каталог. 

### Обновление курса

Новая версия сама добавляет и обновляет уроки в существующей базе. Уроки, которые вы изменили или удалили, она не трогает. Прогресс и журналы сохраняются. Перед первым обновлением базы версии 0.1 рядом создаётся копия `physics_data.v1.sqlite`. История версий — в [CHANGELOG.md](CHANGELOG.md).

### Перенос базы из старой сборки

Сначала закройте старую программу и сохраните всю её папку за пределами `dist`. Ранние версии могли хранить базу внутри `_internal/data` или пакета `.app` в `Contents/Resources/data` либо `Contents/Frameworks/data`. Скопируйте папку с `physics_data.sqlite` в отдельный каталог и укажите его в `TRAGICTORY_DATA_DIR` при запуске. Не заменяйте существующую базу. Сборщик прервёт работу, если найдёт базу в каталоге назначения.

<a id="build"></a>
## Проверка и сборка

```sh
python -m unittest discover -s tests -v
python build.py
```

PyInstaller создаёт пакет для текущей ОС. На macOS откройте `dist/TragictoryPhysics.app`, на Windows — `dist/TragictoryPhysics/TragictoryPhysics.exe`. Переносите всю папку Windows вместе с библиотеками. Сборки для разработки не имеют подтверждённой подписи издателя.

[GitHub Actions](https://github.com/iluvcashnhash/Tragictory-Physics/actions/workflows/ci.yml) запускает тесты, собирает приложение и открывает его с флагом `--smoke-test` во временном профиле. Автоматическая проверка macOS использует Intel. Для сборки Apple Silicon выберите Run workflow → macos-latest. Пакеты успешных заданий доступны в Artifacts в течение семи дней.

<a id="course"></a>
## Как добавить урок или опыт

Формат урока, разметка рисунков и описание опыта — в [руководстве автора](docs/authoring.md). Коротко:

```sh
python scripts/generate_curriculum.py --planned         # что ещё не написано
python scripts/generate_curriculum.py thermal.new-topic # заготовка урока
python -m src.model.content_check                       # проверка уроков
python -m src.model.experiment_check                    # проверка опытов
```

| Где | Что |
| --- | --- |
| `src/model/curriculum.py` | карта программы и порядок тем |
| `src/model/content/` | уроки |
| `src/model/experiments/` | модели и задания опытов, без Qt |
| `src/model/database.py`, `src/model/seed_data.py` | схема базы и доставка уроков |
| `src/model/repository.py` | чтение уроков, прогресс и журналы |
| `src/view/bench.py`, `src/view/journal.py` | общий стенд и журнал |
| `src/controller/main_controller.py` | мост между Python и страницами |
| `assets/lab/` | страницы учебника |

Решения и их причины описаны в [проекте](docs/superpowers/specs/2026-12-22-textbook-foundation-mechanics-design.md). Для формул используется [KaTeX 0.16.22](assets/katex/LICENSE).
