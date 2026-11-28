"""Хранилище профилей (SQLite).

persons  — профиль человека (имя, примечание)
samples  — эталонные снимки профиля: эмбеддинг 128 float32 + миниатюра JPEG + метрики качества
events   — журнал распознаваний
meta     — служебная информация (модель, размерность эмбеддинга)
"""
import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from . import config
from .matching import Gallery

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS persons(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    info TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    thumbnail BLOB,
    source TEXT,
    det_score REAL,
    blur REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_person ON samples(person_id);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    person_id INTEGER,
    name TEXT,
    similarity REAL,
    source TEXT
);
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class DatabaseError(Exception):
    pass


class FaceDatabase:
    def __init__(self, path: str = config.DB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        # встроенный NOCASE в SQLite понимает только латиницу — добавляем casefold для кириллицы
        self.conn.create_function("CASEFOLD", 1, lambda v: v.casefold() if isinstance(v, str) else v,
                                  deterministic=True)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._check_model()

    def _check_model(self):
        row = self.conn.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if row is None:
            with self.conn:
                self.conn.execute("INSERT INTO meta VALUES('model', ?)", (config.MODEL_NAME,))
                self.conn.execute("INSERT INTO meta VALUES('dim', ?)", (str(config.EMBEDDING_DIM),))
        elif row["value"] != config.MODEL_NAME:
            raise DatabaseError(f"База создана моделью {row['value']}, а используется "
                                f"{config.MODEL_NAME}: эмбеддинги несовместимы.")

    def close(self):
        self.conn.close()

    # ---------------------------------------------------------- профили
    def add_person(self, name: str, info: str = "") -> int:
        name = name.strip()
        if self.find_person(name) is not None:
            raise DatabaseError(f"Профиль «{name}» уже существует")
        with self.conn:
            cur = self.conn.execute("INSERT INTO persons(name, info, created_at) VALUES(?,?,?)",
                                    (name, info.strip(), _now()))
        return int(cur.lastrowid)

    def find_person(self, name: str) -> Optional[int]:
        row = self.conn.execute("SELECT id FROM persons WHERE CASEFOLD(name) = ?",
                                (name.strip().casefold(),)).fetchone()
        return int(row["id"]) if row else None

    def update_person(self, person_id: int, name: str, info: str):
        other = self.find_person(name)
        if other is not None and other != person_id:
            raise DatabaseError(f"Профиль «{name.strip()}» уже существует")
        with self.conn:
            self.conn.execute("UPDATE persons SET name=?, info=? WHERE id=?",
                              (name.strip(), info.strip(), person_id))

    def delete_person(self, person_id: int):
        with self.conn:
            self.conn.execute("DELETE FROM persons WHERE id=?", (person_id,))

    def get_person(self, person_id: int) -> Optional[Dict]:
        row = self.conn.execute("SELECT * FROM persons WHERE id=?", (person_id,)).fetchone()
        return dict(row) if row else None

    def list_persons(self, query: str = "") -> List[Dict]:
        sql = """SELECT p.id, p.name, p.info, p.created_at, COUNT(s.id) AS n_samples,
                        (SELECT thumbnail FROM samples WHERE person_id=p.id ORDER BY id LIMIT 1) AS thumb
                 FROM persons p LEFT JOIN samples s ON s.person_id = p.id
                 WHERE INSTR(CASEFOLD(p.name), ?) > 0 GROUP BY p.id ORDER BY CASEFOLD(p.name)"""
        return [dict(r) for r in self.conn.execute(sql, (query.strip().casefold(),))]

    # ---------------------------------------------------------- снимки
    def add_sample(self, person_id: int, embedding: np.ndarray, thumbnail_jpg: bytes,
                   source: str = "", det_score: float = 0.0, blur: float = 0.0) -> int:
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if emb.shape[0] != config.EMBEDDING_DIM or not np.all(np.isfinite(emb)):
            raise DatabaseError("Некорректный эмбеддинг")
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO samples(person_id, embedding, thumbnail, source, det_score, blur, created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (person_id, emb.tobytes(), thumbnail_jpg, os.path.basename(source or ""),
                 float(det_score), float(blur), _now()))
        return int(cur.lastrowid)

    def delete_sample(self, sample_id: int):
        with self.conn:
            self.conn.execute("DELETE FROM samples WHERE id=?", (sample_id,))

    def get_samples(self, person_id: int) -> List[Dict]:
        rows = self.conn.execute("SELECT * FROM samples WHERE person_id=? ORDER BY id",
                                 (person_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32).copy()
            out.append(d)
        return out

    def stats(self) -> Dict[str, int]:
        p = self.conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
        s = self.conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        return {"persons": int(p), "samples": int(s)}

    def load_gallery(self) -> Gallery:
        rows = self.conn.execute(
            "SELECT s.person_id, p.name, s.embedding FROM samples s JOIN persons p ON p.id=s.person_id"
        ).fetchall()
        if not rows:
            return Gallery.empty()
        ids = [int(r["person_id"]) for r in rows]
        names = {int(r["person_id"]): r["name"] for r in rows}
        mat = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return Gallery(ids, names, mat)

    # ---------------------------------------------------------- журнал
    def log_event(self, person_id: Optional[int], name: str, similarity: float, source: str):
        with self.conn:
            self.conn.execute("INSERT INTO events(ts, person_id, name, similarity, source) VALUES(?,?,?,?,?)",
                              (_now(), person_id, name, float(similarity), source))

    def list_events(self, limit: int = 500) -> List[Dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))]

    def clear_events(self):
        with self.conn:
            self.conn.execute("DELETE FROM events")
