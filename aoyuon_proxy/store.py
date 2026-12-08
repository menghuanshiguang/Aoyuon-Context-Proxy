"""Fold ledger: stores original message ranges so compressed sections can be audited or restored."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path


class FoldStore:
    """SQLite-backed per-session fold ledger."""

    def __init__(self, path: str):
        self.path = str(Path(path))
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS folds (
                session_id TEXT NOT NULL,
                fold_id INTEGER NOT NULL,
                start_hash TEXT NOT NULL,
                end_hash TEXT NOT NULL,
                count INTEGER NOT NULL,
                summary TEXT NOT NULL,
                original TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (session_id, fold_id)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                folds INTEGER NOT NULL DEFAULT 0,
                folded_messages INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.commit()

    def list_folds(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT fold_id, start_hash, end_hash, count, summary, created_at "
                "FROM folds WHERE session_id=? ORDER BY fold_id",
                (session_id,),
            ).fetchall()
        return [
            {
                "fold_id": r[0],
                "start_hash": r[1],
                "end_hash": r[2],
                "count": r[3],
                "summary": r[4],
                "created_at": r[5],
            }
            for r in rows
        ]

    def add_fold(
        self,
        session_id: str,
        start_hash: str,
        end_hash: str,
        count: int,
        summary: str,
        original: list[dict],
    ) -> int:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock:
            cur = self._conn.execute(
                "SELECT COALESCE(MAX(fold_id), 0) + 1 FROM folds WHERE session_id=?",
                (session_id,),
            )
            fold_id = int(cur.fetchone()[0])
            self._conn.execute(
                "INSERT INTO folds(session_id, fold_id, start_hash, end_hash, count, summary, original, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    fold_id,
                    start_hash,
                    end_hash,
                    count,
                    summary,
                    json.dumps(original, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.execute(
                "INSERT INTO sessions(session_id, updated_at, folds, folded_messages) VALUES (?,?,1,?) "
                "ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at, "
                "folds=folds+1, folded_messages=folded_messages+excluded.folded_messages",
                (session_id, now, count),
            )
            self._conn.commit()
        return fold_id

    def get_fold(self, session_id: str, fold_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT fold_id, start_hash, end_hash, count, summary, original, created_at "
                "FROM folds WHERE session_id=? AND fold_id=?",
                (session_id, fold_id),
            ).fetchone()
        if not row:
            return None
        return {
            "fold_id": row[0],
            "start_hash": row[1],
            "end_hash": row[2],
            "count": row[3],
            "summary": row[4],
            "original": json.loads(row[5]),
            "created_at": row[6],
        }

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM folds WHERE session_id=?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            self._conn.commit()

    def search(self, session_id: str, query: str, limit: int = 20) -> list[dict]:
        like = f"%{query}%"
        with self._lock:
            rows = self._conn.execute(
                "SELECT fold_id, count, summary, created_at FROM folds "
                "WHERE session_id=? AND (summary LIKE ? OR original LIKE ?) "
                "ORDER BY fold_id DESC LIMIT ?",
                (session_id, like, like, limit),
            ).fetchall()
        return [
            {"fold_id": r[0], "count": r[1], "summary": r[2], "created_at": r[3]}
            for r in rows
        ]

    def stats(self, session_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT updated_at, folds, folded_messages FROM sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        if not row:
            return {"session_id": session_id, "folds": 0, "folded_messages": 0}
        return {
            "session_id": session_id,
            "updated_at": row[0],
            "folds": row[1],
            "folded_messages": row[2],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
