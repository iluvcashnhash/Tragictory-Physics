"""Stable content hash used to tell shipped lessons from locally edited ones."""
import hashlib
import json


def lesson_fingerprint(title: str, has_simulation, theory: str, formulas, questions,
                       details: str = "") -> str:
    """Hash everything a reader could have edited in a lesson.

    Args:
        formulas: iterable of ``(latex, description)``.
        questions: iterable of ``(text, options_json, correct_index, explanation)``.
        details: canonical JSON of prerequisites, examples and problems.
    """
    payload = json.dumps(
        [title, int(bool(has_simulation)), theory or "",
         [list(row) for row in formulas], [list(row) for row in questions], details or ""],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
