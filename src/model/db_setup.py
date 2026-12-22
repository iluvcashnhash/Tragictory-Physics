"""
Database setup module for Tragictory Physics.

This module handles the initialization of the SQLite database with all required
tables for the physics education application.
"""

import sqlite3
from pathlib import Path
import os
import sys

# 1: databases of release 0.1, which did not store a version.
# 2: lesson details, explanations, course updates, progress and lab reports.
SCHEMA_VERSION = 2


def get_db_path() -> Path:
    """Get the path to the database file.
    
    Returns:
        Path: The path to the SQLite database file.
    """
    override = os.getenv("TRAGICTORY_DATA_DIR")
    if override:
        return Path(override) / "physics_data.sqlite"
    legacy = Path(__file__).resolve().parents[2] / "data" / "physics_data.sqlite"
    if not getattr(sys, "frozen", False) and legacy.is_file():
        return legacy
    from PyQt6.QtCore import QStandardPaths
    root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(root) / "Tragictory Physics" / "physics_data.sqlite"


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS grades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        number INTEGER NOT NULL UNIQUE,
        description TEXT)""",
    """CREATE TABLE IF NOT EXISTS topics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        grade_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        is_simulation_available BOOLEAN DEFAULT 0,
        FOREIGN KEY (grade_id) REFERENCES grades (id) ON DELETE CASCADE)""",
    """CREATE TABLE IF NOT EXISTS theory_blocks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic_id INTEGER NOT NULL,
        content_html TEXT,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
    """CREATE TABLE IF NOT EXISTS formulas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic_id INTEGER NOT NULL,
        formula_latex TEXT NOT NULL,
        description TEXT,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
    """CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic_id INTEGER NOT NULL,
        question_text TEXT NOT NULL,
        options_json TEXT NOT NULL,
        correct_index INTEGER NOT NULL,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
    # What was delivered from the shipped course. topic_id deliberately has no
    # foreign key: a dangling row means the reader deleted the lesson.
    """CREATE TABLE IF NOT EXISTS course_items (
        slug TEXT PRIMARY KEY,
        topic_id INTEGER NOT NULL,
        fingerprint TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic_id INTEGER NOT NULL,
        item_key TEXT NOT NULL,
        correct BOOLEAN NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
    "CREATE INDEX IF NOT EXISTS attempts_by_item ON attempts (topic_id, item_key, id)",
    """CREATE TABLE IF NOT EXISTS visits (
        topic_id INTEGER PRIMARY KEY,
        sequence INTEGER NOT NULL,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
    """CREATE TABLE IF NOT EXISTS lab_reports (
        topic_id INTEGER PRIMARY KEY,
        report_json TEXT NOT NULL,
        FOREIGN KEY (topic_id) REFERENCES topics (id) ON DELETE CASCADE)""",
)
_ADDED_COLUMNS = (("topics", "details_json"), ("questions", "explanation"))


def _backup_first_version(conn: sqlite3.Connection, db_path: Path) -> None:
    """Keep the original file once, before a 0.1 database is changed."""
    target = db_path.with_name("physics_data.v1.sqlite")
    if target.exists():
        return
    partial = target.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    copy = sqlite3.connect(partial)
    try:
        conn.backup(copy)
    finally:
        copy.close()
    partial.replace(target)


def initialize_db() -> None:
    """Create the database or migrate an older one in a single transaction."""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        if conn.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'topics'").fetchone():
            _backup_first_version(conn, db_path)
        conn.execute("BEGIN IMMEDIATE")
        for statement in _SCHEMA:
            conn.execute(statement)
        for table, column in _ADDED_COLUMNS:
            if column not in [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    finally:
        # Closing without a commit rolls an interrupted migration back.
        conn.close()


def get_connection() -> sqlite3.Connection:
    """Get a database connection with foreign keys enabled.
    
    Returns:
        sqlite3.Connection: Database connection with foreign keys enabled.
    """
    db_path = get_db_path()
    
    if not db_path.exists():
        initialize_db()
    
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


if __name__ == "__main__":
    # Initialize database when run directly
    initialize_db()
    print(f"Database initialized at: {get_db_path()}")
