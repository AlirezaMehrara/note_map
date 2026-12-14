import json
import os
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS folders (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE, stamp TEXT, model TEXT, text TEXT, vector BLOB);
CREATE TABLE IF NOT EXISTS chunks (
    file_id INTEGER REFERENCES files(id) ON DELETE CASCADE, position INTEGER, text TEXT, vector BLOB);
CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(text, file_id UNINDEXED, position UNINDEXED);
CREATE TRIGGER IF NOT EXISTS files_deleted AFTER DELETE ON files BEGIN
    DELETE FROM search WHERE file_id = old.id; END;
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""

DEFAULTS = {
    "model": "intfloat/multilingual-e5-small",
    "categories": ["study notes", "work", "finance", "personal", "code and tech"],
    "clusters": 0,  # 0 = choose automatically
    "min_confidence": 0.3,
    "base_url": "http://localhost:8888/v1",
    "context_chars": 8000,  # how much note text goes to the LLM
    "ignore": ["node_modules", "venv", "__pycache__", "dist", "build", "requirements*.txt"],
    "api_key": "",
}


@contextmanager
def connect():
    con = sqlite3.connect(os.getenv("NOTEMAP_DB", "notemap.db"))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    try:
        with con:
            yield con
    finally:
        con.close()


def get_settings() -> dict:
    with connect() as con:
        saved = {r["key"]: json.loads(r["value"]) for r in con.execute("SELECT * FROM settings")}
    return DEFAULTS | saved


def save_settings(values: dict) -> None:
    with connect() as con:
        con.executemany("REPLACE INTO settings VALUES (?, ?)",
                        [(k, json.dumps(v)) for k, v in values.items()])
