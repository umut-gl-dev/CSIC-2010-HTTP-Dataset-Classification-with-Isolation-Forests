import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB_PATH = Path("data") / "access_logs.db"


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """SQLite veritabanını ve erişim log tablosunu oluşturur."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS access_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                remote_addr TEXT,
                method TEXT NOT NULL,
                url TEXT NOT NULL,
                path TEXT NOT NULL,
                query TEXT,
                protocol TEXT,
                headers_json TEXT,
                body TEXT,
                body_length INTEGER DEFAULT 0,
                header_count INTEGER DEFAULT 0,
                content_type TEXT,
                content_length TEXT,
                scenario TEXT DEFAULT 'unknown',
                true_label INTEGER,
                if_pred INTEGER NOT NULL,
                if_score REAL NOT NULL,
                rule_triggered TEXT,
                final_pred INTEGER NOT NULL,
                status_code INTEGER NOT NULL
            )
            """
        )
        conn.commit()
    return path


def insert_access_log(
    entry: dict,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Tek bir HTTP erişim log kaydını SQLite veritabanına ekler."""
    path = Path(db_path)
    timestamp = entry.get("timestamp") or datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO access_logs (
                timestamp, remote_addr, method, url, path, query, protocol,
                headers_json, body, body_length, header_count, content_type,
                content_length, scenario, true_label, if_pred, if_score,
                rule_triggered, final_pred, status_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                entry.get("remote_addr"),
                entry["method"],
                entry["url"],
                entry["path"],
                entry.get("query") or "",
                entry.get("protocol") or "HTTP/1.1",
                json.dumps(entry.get("headers") or {}, ensure_ascii=False),
                entry.get("body") or "",
                int(entry.get("body_length") or 0),
                int(entry.get("header_count") or 0),
                entry.get("content_type"),
                entry.get("content_length"),
                entry.get("scenario") or "unknown",
                entry.get("true_label"),
                int(entry["if_pred"]),
                float(entry["if_score"]),
                ",".join(entry.get("rule_triggered") or []),
                int(entry["final_pred"]),
                int(entry["status_code"]),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_logs(
    limit: int | None = None,
    only_labeled: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict]:
    """SQLite veritabanındaki erişim loglarını sözlük listesi olarak döndürür."""
    path = Path(db_path)
    if not path.exists():
        return []

    query = "SELECT * FROM access_logs"
    clauses = []
    params: list = []
    if only_labeled:
        clauses.append("true_label IS NOT NULL")
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id ASC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def clear_logs(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Test öncesi log tablosunu temizler."""
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM access_logs")
        conn.commit()
