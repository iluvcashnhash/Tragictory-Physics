"""Editorial checks shared by the test suite and lesson authors.

    python -m src.model.content_check                 # every lesson
    python -m src.model.content_check mechanics.newton  # selected slugs
"""
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .curriculum import BY_SLUG, BY_TITLE

# Must stay in step with the sanitiser in assets/lab/content.js.
ALLOWED_TAGS = set(
    "h2 h3 h4 p ul ol li i b strong em sup sub br table thead tbody tr th td "
    "figure figcaption details summary div svg g path line circle ellipse rect "
    "polyline polygon text tspan".split()
)
VOID_TAGS = {"br"}
ALLOWED_CLASSES = set("note key axis line dash accent force warm soft fill".split())
MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
NUMBER = re.compile(
    r"([-−–]?\d[\d\u00a0\u202f ]*(?:[.,]\d+)?)(?:\s*(?:·|\\cdot|\\times|×)\s*10"
    r"(?:\^\{?\s*([-−–+]?\d+)\s*\}?|<sup>\s*([-−–+]?\d+)\s*</sup>))?"
)


class _Markup(HTMLParser):
    """Collect unknown tags, unknown classes and unbalanced elements."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.issues = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in ALLOWED_TAGS:
            self.issues.append(f"недопустимый тег <{tag}>")
        for name, value in attrs:
            if name.startswith("on") or name in {"style", "href", "src"}:
                self.issues.append(f"недопустимый атрибут {name}")
            if name == "class" and not set((value or "").split()) <= ALLOWED_CLASSES:
                self.issues.append(f"неизвестный класс {value!r}")
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.stack.pop()

    def handle_endtag(self, tag):
        if not self.stack or self.stack.pop() != tag:
            self.issues.append(f"нарушена вложенность </{tag}>")


def markup_issues(html: str) -> list[str]:
    parser = _Markup()
    parser.feed(html)
    parser.close()
    if parser.stack:
        parser.issues.append(f"не закрыты теги {parser.stack}")
    if html.count(r"\(") != html.count(r"\)") or html.count(r"\[") != html.count(r"\]"):
        parser.issues.append("не закрыта формула")
    if re.search(r"[\x07\x08\x09\x0b\x0c]", html):
        parser.issues.append("управляющий символ: используйте r-строки для LaTeX")
    if "$" in html:
        parser.issues.append(r"вместо $ используйте \( \) или \[ \]")
    return parser.issues


def numbers_in(html: str) -> list[float]:
    """Numbers written the Russian way: ``1 200``, ``0,15``, ``3·10^8``."""
    text = html.replace("{,}", ",").replace(r"\,", " ").replace("&nbsp;", " ")
    found = []
    for mantissa, power, sup in NUMBER.findall(text):
        clean = re.sub(r"[\s\u00a0\u202f]", "", mantissa).replace(",", ".")
        clean = re.sub("[−–]", "-", clean)
        exponent = re.sub("[−–]", "-", power or sup or "0")
        found.append(float(clean) * 10 ** int(exponent))
    return found


def lesson_issues(lesson: dict, complete: bool = True) -> list[str]:
    """Return human-readable problems; an empty list means the lesson is ready.

    ``complete`` additionally demands the full set of parts promised by the spec.
    """
    issues = []
    entry = BY_TITLE.get(lesson["title"])
    if entry is None:
        return [f"темы «{lesson['title']}» нет в src/model/curriculum.py"]
    if entry.grade != lesson["grade"]:
        issues.append(f"уровень {lesson['grade']}, в программе {entry.grade}")
    for slug in lesson["prerequisites"]:
        if slug not in BY_SLUG or slug == entry.slug:
            issues.append(f"неизвестная предшествующая тема {slug}")

    parts = [("теория", lesson["theory"])]
    for formula in lesson["formulas"]:
        if not formula["formula_latex"].strip().strip("$").strip() or not formula["description"]:
            issues.append("пустая формула")
    for index, question in enumerate(lesson["questions"], 1):
        options = question["options"]
        if len(set(options)) != len(options) or len(options) < 2:
            issues.append(f"вопрос {index}: повторяются или отсутствуют варианты")
        if not 0 <= question["correct_index"] < len(options):
            issues.append(f"вопрос {index}: неверный correct_index")
        if complete and not question.get("explanation"):
            issues.append(f"вопрос {index}: нет пояснения")
        parts += [(f"вопрос {index}", value) for value in
                  (question["text"], *options, question.get("explanation", ""))]
    for index, example in enumerate(lesson["examples"], 1):
        parts += [(f"пример {index}", example[key]) for key in ("task", "solution")]
    ids = [problem["id"] for problem in lesson["problems"]]
    if len(set(ids)) != len(ids):
        issues.append("повторяются id задач")
    for problem in lesson["problems"]:
        name, answer = f"задача {problem['id']}", problem["answer"]
        parts += [(name, value) for value in
                  (problem["text"], problem["solution"], *problem["hints"])]
        if not isinstance(answer, (int, float)) or not math.isfinite(answer):
            issues.append(f"{name}: ответ не число")
            continue
        tolerance = problem.get("tolerance", 0.03)
        if not any(math.isclose(value, answer, rel_tol=tolerance, abs_tol=1e-12)
                   for value in numbers_in(problem["solution"])):
            issues.append(f"{name}: в решении нет вычисленного ответа {answer:.6g}")
        if not problem["hints"]:
            issues.append(f"{name}: нет подсказок")
    for name, html in parts:
        issues += [f"{name}: {issue}" for issue in markup_issues(html)]

    if complete:
        if not 5 <= len(lesson["questions"]) <= 8:
            issues.append(f"вопросов {len(lesson['questions'])}, нужно 5–8")
        indices = [question["correct_index"] for question in lesson["questions"]]
        if indices and max(indices.count(i) for i in set(indices)) > (len(indices) + 1) // 2:
            issues.append("правильный ответ слишком часто стоит на одном месте")
        for key, least, label in (("examples", 2, "примеров"), ("problems", 3, "задач"),
                                  ("outcomes", 2, "результатов"), ("formulas", 1, "формул")):
            if len(lesson[key]) < least:
                issues.append(f"мало: {label} {len(lesson[key])}, нужно от {least}")
        if r"\(" not in lesson["theory"] and r"\[" not in lesson["theory"]:
            issues.append("в тексте теории нет формул")
        if "<figure" not in lesson["theory"]:
            issues.append("в теории нет рисунка или таблицы")
    return issues


def formulas_of(lesson: dict) -> list[str]:
    """Every LaTeX fragment of a lesson."""
    texts = [lesson["theory"]]
    for question in lesson["questions"]:
        texts += [question["text"], question.get("explanation", ""), *question["options"]]
    for example in lesson["examples"]:
        texts += [example["task"], example["solution"]]
    for problem in lesson["problems"]:
        texts += [problem["text"], problem["solution"], *problem["hints"]]
    inline = [a or b for text in texts for a, b in MATH.findall(text)]
    return inline + [f["formula_latex"].strip().strip("$") for f in lesson["formulas"]]


def latex_issues(formulas: list[str]) -> list[str]:
    """Render with the bundled KaTeX when Node.js is available."""
    if not shutil.which("node"):
        return []
    katex = Path(__file__).resolve().parents[2] / "assets/katex/katex.min.js"
    script = """
      const katex = require(process.argv[1]); const bad = [];
      const unescape = s => s.replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
      for (const f of JSON.parse(require('fs').readFileSync(0, 'utf8'))) {
        try { katex.renderToString(unescape(f), {throwOnError: true, strict: 'ignore'}); }
        catch (e) { bad.push(f + ' → ' + e.message); }
      }
      console.log(JSON.stringify(bad));"""
    run = subprocess.run(["node", "-e", script, str(katex)], input=json.dumps(formulas),
                         capture_output=True, encoding="utf-8", check=True)
    return json.loads(run.stdout)


def main(slugs: list[str]) -> int:
    from .content import CONTENT_REGISTRY

    # Windows consoles with a legacy code page cannot print every symbol.
    sys.stdout.reconfigure(errors="replace")
    lessons = {BY_TITLE[x["title"]].slug if x["title"] in BY_TITLE else x["title"]: x
               for x in CONTENT_REGISTRY}
    failed = False
    for slug in slugs or lessons:
        if slug not in lessons:
            found = ["урок не зарегистрирован"]
        else:
            found = lesson_issues(lessons[slug]) + latex_issues(formulas_of(lessons[slug]))
        failed |= bool(found)
        print(f"{'✗' if found else '✓'} {slug}")
        for issue in found:
            print("   ", issue)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
