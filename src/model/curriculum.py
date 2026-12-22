"""The single source of truth for the programme: sections, levels and lesson order.

Every lesson of the course, written or planned, is one ``Entry``. ``slug`` is a
permanent identifier used to deliver updates to existing databases: rename a
``title`` freely (here and in the lesson module), but never change a slug.

A lesson counts as ready when a module in ``src/model/content`` registers its
title. Everything else is shown to the reader as planned.
"""
from dataclasses import dataclass

GENERAL = 12
THEORY = 13

LEVELS = (
    ("basic", "7–9 классы", (7, 8, 9)),
    ("advanced", "10–11 классы", (10, 11)),
    ("general", "Общая физика", (GENERAL,)),
    ("theory", "Теоретическая физика", (THEORY,)),
)

GRADE_DESCRIPTIONS = {
    7: "Введение в физику",
    8: "Тепловые явления, электричество и свет",
    9: "Механика, волны и строение атома",
    10: "Профильная механика, молекулярная физика и электростатика",
    11: "Электродинамика, оптика и квантовая физика",
    GENERAL: "Университетский курс общей физики",
    THEORY: "Университетский курс теоретической физики",
}


def grade_label(grade: int) -> str:
    """Human-readable name of a level stored in ``grades.number``."""
    return {GENERAL: "Общая физика", THEORY: "Теоретическая физика"}.get(grade, f"{grade} класс")


@dataclass(frozen=True)
class Entry:
    slug: str
    title: str
    grade: int
    section: str


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    entries: tuple[Entry, ...]


def _section(section_id: str, title: str, lessons: str) -> Section:
    """Parse a compact ``grade | slug | title`` listing."""
    entries = []
    for line in lessons.strip().splitlines():
        grade, slug, name = (part.strip() for part in line.split("|"))
        entries.append(Entry(f"{section_id}.{slug}", name, int(grade), section_id))
    return Section(section_id, title, tuple(entries))


SECTIONS = (
    _section("intro", "Введение в физику", """
        7 | science | Физика как наука и научный метод
        7 | quantities | Физические величины и погрешности
        10 | vectors-calculus | Векторы и производная в физике
        12 | dimensions | Анализ размерностей и подобие
        12 | data-analysis | Обработка результатов измерений
        13 | math-methods | Математические методы физики
    """),
    _section("mechanics", "Механика", """
        7 | uniform-motion | Механическое движение и скорость
        7 | inertia | Инерция и масса
        7 | density | Плотность вещества
        7 | gravity-force | Понятие силы и сила тяжести
        7 | hooke | Сила упругости и закон Гука
        7 | friction | Сила трения
        7 | pressure-solids | Давление твёрдых тел
        7 | pascal | Давление в жидкостях и газах. Закон Паскаля
        7 | atmosphere | Атмосферное давление
        7 | archimedes | Закон Архимеда и плавание тел
        7 | work-power | Механическая работа и мощность
        7 | simple-machines | Простые механизмы и КПД
        9 | kinematics | Кинематика и векторы
        9 | uniform-acceleration | Равноускоренное движение
        9 | free-fall | Свободное падение тел
        9 | relative-motion | Относительность движения
        9 | circular-motion | Движение по окружности
        9 | newton | Законы Ньютона
        9 | gravitation | Закон всемирного тяготения
        9 | momentum | Импульс и закон его сохранения
        9 | energy | Закон сохранения механической энергии
        9 | oscillations | Механические колебания и волны
        9 | pendulums | Математический и пружинный маятники
        9 | wave-propagation | Распространение механических волн. Продольные и поперечные волны
        9 | sound | Звук
        10 | ballistics | Баллистическое движение
        10 | connected-bodies | Движение связанных тел
        10 | circular-dynamics | Динамика движения по окружности
        10 | non-inertial | Неинерциальные системы отсчёта
        10 | statics | Статика и условия равновесия
        10 | collisions | Упругие и неупругие столкновения
        10 | bernoulli | Течение жидкости и уравнение Бернулли
        11 | resonance | Вынужденные колебания и резонанс
        12 | curvilinear | Кинематика криволинейного движения
        12 | equations-of-motion | Дифференциальные уравнения движения и сопротивление среды
        12 | centre-of-mass | Центр масс и движение тел переменной массы
        12 | potential | Работа, потенциал и одномерное движение
        12 | angular-momentum | Момент импульса и центральные силы
        12 | kepler | Задача Кеплера
        12 | moment-of-inertia | Момент инерции твёрдого тела
        12 | rolling | Динамика вращения и качение
        12 | gyroscope | Гироскоп и прецессия
        12 | coriolis | Силы инерции во вращающейся системе
        12 | damped-driven | Затухающие и вынужденные колебания
        12 | normal-modes | Связанные осцилляторы и нормальные моды
        12 | wave-equation | Волновое уравнение и колебания струны
        12 | elasticity | Напряжения и деформации
        12 | viscous-flow | Динамика вязкой жидкости
        13 | generalized-coordinates | Обобщённые координаты и принцип Даламбера
        13 | least-action | Принцип наименьшего действия
        13 | lagrange | Уравнения Лагранжа
        13 | noether | Симметрии и теорема Нётер
        13 | central-field | Движение в центральном поле и рассеяние
        13 | small-oscillations | Малые колебания систем
        13 | rigid-body | Тензор инерции и уравнения Эйлера
        13 | hamilton | Уравнения Гамильтона
        13 | poisson | Скобки Пуассона и теорема Лиувилля
        13 | canonical | Канонические преобразования
        13 | hamilton-jacobi | Уравнение Гамильтона — Якоби и переменные действие — угол
        13 | chaos | Нелинейная динамика и хаос
        13 | continuum | Механика сплошных сред
    """),
    _section("thermal", "Молекулярная физика и термодинамика", """
        7 | brownian | Броуновское движение и строение вещества
        8 | thermal-motion | Тепловое движение и внутренняя энергия
        8 | heat-transfer | Виды теплопередачи
        8 | heat-capacity | Количество теплоты и теплоёмкость
        8 | combustion | Энергия топлива
        8 | phase-transitions | Плавление и кристаллизация
        8 | boiling | Испарение, кипение и влажность
        8 | heat-engines | Тепловые двигатели и КПД
        10 | ideal-gas | Идеальный газ и основное уравнение МКТ
        10 | gas-laws | Уравнение состояния и изопроцессы
        10 | molecular-model | Идеальный газ: молекулярная симуляция МКТ
        10 | first-law | Первое начало термодинамики
        10 | second-law | Второе начало термодинамики и энтропия
        10 | surface-tension | Поверхностное натяжение и капиллярность
        10 | solids | Кристаллические и аморфные тела
        12 | maxwell-distribution | Распределения Максвелла и Больцмана
        12 | transport | Явления переноса
        12 | carnot | Цикл Карно и термодинамическая температура
        12 | potentials | Термодинамические потенциалы
        12 | van-der-waals | Реальные газы и уравнение Ван-дер-Ваальса
        12 | phase-equilibrium | Фазовые равновесия и уравнение Клапейрона — Клаузиуса
        13 | ensembles | Микроканонический и канонический ансамбли
        13 | grand-ensemble | Большой канонический ансамбль
        13 | quantum-statistics | Статистики Ферми — Дирака и Бозе — Эйнштейна
        13 | ising | Фазовые переходы и модель Изинга
        13 | fluctuations | Флуктуации и броуновское движение
        13 | kinetics | Кинетическое уравнение Больцмана
    """),
    _section("electro", "Электричество и магнетизм", """
        8 | coulomb | Электрический заряд и закон Кулона
        8 | current | Электрический ток и напряжение
        8 | ohm | Закон Ома и сопротивление
        8 | circuits | Последовательное и параллельное соединение
        8 | joule | Работа и мощность тока. Закон Джоуля — Ленца
        8 | magnetic-field | Магнитное поле и опыт Эрстеда
        9 | induction | Электромагнитная индукция
        9 | ampere-lorentz | Сила Ампера и сила Лоренца
        10 | field-potential | Напряжённость и потенциал электрического поля
        10 | gauss | Теорема Гаусса в электростатике
        10 | capacitors | Конденсаторы и энергия поля
        10 | emf | ЭДС и закон Ома для полной цепи
        10 | kirchhoff | Правила Кирхгофа
        10 | media-current | Ток в металлах, электролитах, газах и вакууме
        10 | semiconductors | Полупроводники и p–n-переход
        11 | charged-motion | Движение зарядов в магнитном поле
        11 | self-induction | Самоиндукция и энергия магнитного поля
        11 | lc-circuit | Электромагнитные колебания
        11 | ac | Переменный ток и трансформатор
        11 | maxwell | Электромагнитные волны и уравнения Максвелла
        12 | conductors | Проводники и метод изображений
        12 | dielectrics | Диэлектрики и поляризация
        12 | biot-savart | Закон Био — Савара и теорема о циркуляции
        12 | magnetics | Магнетики
        12 | transients | Переходные процессы и импеданс
        12 | maxwell-equations | Система уравнений Максвелла
        12 | poynting | Энергия и импульс электромагнитного поля
        13 | multipoles | Мультипольное разложение
        13 | boundary-problems | Краевые задачи электростатики
        13 | gauge | Потенциалы и калибровочная инвариантность
        13 | radiation | Излучение движущихся зарядов
        13 | waveguides | Волноводы и резонаторы
        13 | covariant | Ковариантная электродинамика
        13 | macroscopic-media | Электродинамика сплошных сред
    """),
    _section("optics", "Оптика", """
        8 | light-rays | Прямолинейное распространение света
        8 | mirrors | Отражение света и плоские зеркала
        8 | refraction | Преломление света и линзы
        8 | eye | Глаз и оптические приборы
        11 | thin-lens | Формула тонкой линзы
        11 | total-reflection | Полное внутреннее отражение
        11 | wave-optics | Волновая оптика: интерференция и дифракция
        11 | dispersion | Дисперсия и поляризация света
        12 | geometric-matrix | Матричная оптика и аберрации
        12 | interferometers | Интерферометры и когерентность
        12 | fresnel-fraunhofer | Дифракция Френеля и Фраунгофера
        12 | gratings | Дифракционные решётки и разрешающая способность
        12 | fresnel-formulas | Формулы Френеля и поляризация
        12 | crystals | Оптика кристаллов
        12 | lasers | Лазеры
        13 | fourier-optics | Фурье-оптика и голография
        13 | nonlinear-optics | Нелинейная оптика
    """),
    _section("relativity", "Теория относительности", """
        11 | postulates | Постулаты специальной теории относительности
        11 | relativistic-energy | Релятивистская энергия и импульс
        12 | lorentz | Преобразования Лоренца
        12 | relativistic-dynamics | Релятивистская динамика и столкновения
        13 | minkowski | Пространство Минковского и четырёхвекторы
        13 | equivalence | Принцип эквивалентности и кривизна
        13 | einstein-equations | Уравнения Эйнштейна
        13 | schwarzschild | Метрика Шварцшильда и чёрные дыры
        13 | gravitational-waves | Гравитационные волны
    """),
    _section("quantum", "Квантовая физика", """
        11 | photoeffect | Фотоэффект и уравнение Эйнштейна
        11 | photons | Фотоны и давление света
        11 | bohr | Модель Бора и спектры
        11 | de-broglie | Волны де Бройля и соотношение неопределённостей
        12 | black-body | Тепловое излучение и формула Планка
        12 | compton | Эффект Комптона
        12 | schrodinger-1d | Уравнение Шрёдингера и потенциальные ямы
        12 | tunnelling | Туннельный эффект
        12 | hydrogen | Атом водорода и спин
        12 | many-electron | Многоэлектронные атомы и таблица Менделеева
        13 | operators | Операторы и постулаты квантовой механики
        13 | harmonic-oscillator | Квантовый гармонический осциллятор
        13 | angular-momentum-quantum | Момент импульса и сложение моментов
        13 | perturbation | Теория возмущений
        13 | variational | Вариационный метод и квазиклассика
        13 | identical-particles | Тождественные частицы
        13 | scattering | Квантовая теория рассеяния
        13 | density-matrix | Матрица плотности и запутанность
        13 | dirac | Уравнение Дирака
        13 | field-quantization | Вторичное квантование
    """),
    _section("nuclear", "Ядерная физика и элементарные частицы", """
        9 | atom | Строение атома и радиоактивность
        9 | nucleus | Состав ядра и ядерные силы
        11 | binding-energy | Энергия связи и ядерные реакции
        11 | fission-fusion | Деление, синтез и ядерная энергетика
        11 | particles | Элементарные частицы
        12 | nuclear-models | Модели атомного ядра
        12 | decays | Законы радиоактивных распадов
        12 | detectors | Ускорители и детекторы
        13 | standard-model | Стандартная модель
        13 | qed | Квантовая электродинамика и диаграммы Фейнмана
    """),
    _section("condensed", "Физика конденсированного состояния", """
        12 | crystal-lattice | Кристаллическая решётка и дифракция
        12 | phonons | Фононы и теплоёмкость твёрдых тел
        12 | band-theory | Зонная теория
        13 | bloch | Электроны в периодическом потенциале
        13 | superconductivity | Сверхпроводимость
        13 | magnetism-order | Магнитное упорядочение
        13 | superfluidity | Сверхтекучесть и конденсат Бозе — Эйнштейна
    """),
    _section("astro", "Астрофизика и космология", """
        9 | solar-system | Солнечная система
        11 | stars | Звёзды и их эволюция
        11 | galaxies | Галактики и расширение Вселенной
        12 | stellar-structure | Внутреннее строение звёзд
        12 | compact-objects | Белые карлики, нейтронные звёзды и чёрные дыры
        13 | cosmology | Модель Фридмана и ранняя Вселенная
    """),
)

ENTRIES = tuple(entry for section in SECTIONS for entry in section.entries)
BY_TITLE = {entry.title: entry for entry in ENTRIES}
BY_SLUG = {entry.slug: entry for entry in ENTRIES}
POSITION = {entry.slug: index for index, entry in enumerate(ENTRIES)}
