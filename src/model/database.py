"""Location, schema and migrations of the reader's SQLite database."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import sys

FILE_NAME = "physics_data.sqlite"

# 1: databases of release 0.1, which did not store a version.
# 2: lesson details, explanations, course updates, progress and lab reports.
SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS grades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    number INTEGER NOT NULL UNIQUE,
    description TEXT);
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    grade_id INTEGER NOT NULL REFERENCES grades (id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    is_simulation_available BOOLEAN DEFAULT 0);
CREATE TABLE IF NOT EXISTS theory_blocks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
    content_html TEXT);
CREATE TABLE IF NOT EXISTS formulas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
    formula_latex TEXT NOT NULL,
    description TEXT);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
    question_text TEXT NOT NULL,
    options_json TEXT NOT NULL,
    correct_index INTEGER NOT NULL);
-- What was delivered from the shipped course. topic_id deliberately has no
-- foreign key: a dangling row means the reader deleted the lesson.
CREATE TABLE IF NOT EXISTS course_items (
    slug TEXT PRIMARY KEY,
    topic_id INTEGER NOT NULL,
    fingerprint TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
    item_key TEXT NOT NULL,
    correct BOOLEAN NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS attempts_by_item ON attempts (topic_id, item_key, id);
CREATE TABLE IF NOT EXISTS visits (
    topic_id INTEGER PRIMARY KEY REFERENCES topics (id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS lab_reports (
    topic_id INTEGER PRIMARY KEY REFERENCES topics (id) ON DELETE CASCADE,
    report_json TEXT NOT NULL);
"""
_ADDED_COLUMNS = (("topics", "details_json"), ("questions", "explanation"))


def get_db_path() -> Path:
    """``TRAGICTORY_DATA_DIR``, then an old in-repository file, then the user profile."""
    if folder := os.getenv("TRAGICTORY_DATA_DIR"):
        return Path(folder) / FILE_NAME
    in_repository = Path(__file__).resolve().parents[2] / "data" / FILE_NAME
    if not getattr(sys, "frozen", False) and in_repository.is_file():
        return in_repository
    from PyQt6.QtCore import QStandardPaths
    location = QStandardPaths.StandardLocation.GenericDataLocation
    return Path(QStandardPaths.writableLocation(location)) / "Tragictory Physics" / FILE_NAME


def connect() -> sqlite3.Connection:
    """Open the database, creating or migrating it when necessary."""
    path = get_db_path()
    if not path.exists():
        initialize_db()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_db() -> None:
    """Create the database or migrate an older one in a single transaction."""
    path = get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Closing without a commit rolls an interrupted migration back.
    with closing(sqlite3.connect(path)) as conn:
        if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'topics'").fetchone():
            _backup_first_version(conn, path)
        conn.execute("BEGIN IMMEDIATE")
        for statement in _SCHEMA.split(";\n"):
            conn.execute(statement)
        for table, column in _ADDED_COLUMNS:
            if column not in [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()


def _backup_first_version(conn: sqlite3.Connection, path: Path) -> None:
    """Keep the original file once, before a 0.1 database is changed."""
    target = path.with_name("physics_data.v1.sqlite")
    if target.exists():
        return
    partial = target.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    with closing(sqlite3.connect(partial)) as copy:
        conn.backup(copy)
    partial.replace(target)
