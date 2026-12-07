"""

Persistent SQLite Database Engine for Multi-Agent Research RAG.

Stores documents, research runs, and LangGraph traces persistently in data/workspace.db.

Survives server restarts and worker reloads with zero external dependencies.

"""



from __future__ import annotations



import datetime

import json

import os

import sqlite3

import threading

import uuid

from contextlib import contextmanager
from typing import Any, Optional



from core.config import settings

from utils.logger import logger



DB_PATH = os.path.join(settings.BASE_DIR, "data", "workspace.db")


def _migrate_orphan_runs(cursor: sqlite3.Cursor):
    """Groups existing orphan runs that lack a session_id into sessions."""
    try:
        cursor.execute("SELECT id, question, created_at, document_id FROM research_runs WHERE session_id IS NULL ORDER BY created_at ASC")
        orphans = cursor.fetchall()
        if not orphans:
            return
        doc_session_map = {}
        for r in orphans:
            r_id = r["id"] if isinstance(r, sqlite3.Row) else r[0]
            question = r["question"] if isinstance(r, sqlite3.Row) else r[1]
            created_at = r["created_at"] if isinstance(r, sqlite3.Row) else r[2]
            doc_id = r["document_id"] if isinstance(r, sqlite3.Row) else r[3]
            s_key = doc_id or f"single_{r_id}"
            if s_key not in doc_session_map:
                sess_id = f"session_{uuid.uuid4().hex[:10]}"
                clean_title = (question or "Cuộc trò chuyện").strip()
                if clean_title.startswith("/"):
                    clean_title = clean_title.lstrip("/").replace("-", " ").capitalize()
                if len(clean_title) > 60:
                    clean_title = clean_title[:57] + "..."
                cursor.execute("""
                    INSERT OR IGNORE INTO chat_sessions (id, title, created_at, updated_at, document_id)
                    VALUES (?, ?, ?, ?, ?)
                """, (sess_id, clean_title or "Đoạn nghiên cứu", created_at, created_at, doc_id))
                doc_session_map[s_key] = sess_id
            target_sess_id = doc_session_map[s_key]
            cursor.execute("UPDATE research_runs SET session_id = ? WHERE id = ?", (target_sess_id, r_id))
    except Exception as e:
        logger.warning(f"Session migration notice: {e}")


def _create_tables(conn: sqlite3.Connection):

    """Creates tables if they do not exist."""

    cursor = conn.cursor()



    # 1. Documents Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS documents (

            id TEXT PRIMARY KEY,

            name TEXT NOT NULL,

            path TEXT NOT NULL,

            size INTEGER DEFAULT 0,

            doc_type TEXT DEFAULT 'pdf',

            uploaded_at TEXT NOT NULL,

            metadata TEXT DEFAULT '{}'

        );

    """)



    # 2. Research Runs Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS research_runs (

            id TEXT PRIMARY KEY,

            question TEXT NOT NULL,

            status TEXT DEFAULT 'processing',

            created_at TEXT NOT NULL,

            final_report TEXT,

            verified_claims TEXT DEFAULT '[]',

            rejected_claims TEXT DEFAULT '[]',

            evidence_spans TEXT DEFAULT '[]',

            reasoning_trace TEXT DEFAULT '[]',

            error TEXT,

            document_id TEXT,

            session_id TEXT,

            execution_mode TEXT

        );
    """)
    try:
        cursor.execute("ALTER TABLE research_runs ADD COLUMN document_id TEXT")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE research_runs ADD COLUMN session_id TEXT")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE research_runs ADD COLUMN execution_mode TEXT")
    except Exception:
        pass

    # 2b. Chat Sessions Table (Conversations / Đoạn chat)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            document_id TEXT
        );
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_session ON research_runs(session_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_runs_doc ON research_runs(document_id);")

    _migrate_orphan_runs(cursor)




    # 3. LLM Semantic & Prompt Cache Table

    cursor.execute("""

        CREATE TABLE IF NOT EXISTS llm_cache (

            prompt_hash TEXT PRIMARY KEY,

            prompt TEXT NOT NULL,

            response TEXT NOT NULL,

            created_at TEXT NOT NULL

        );

    """)

    # 4. API Usage Logs Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS api_usage_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL,
            model TEXT,
            endpoint TEXT,
            timestamp TEXT NOT NULL
        );
    """)

    conn.commit()





_db_initialized = False
_db_init_lock = threading.Lock()


def get_db_connection() -> sqlite3.Connection:
    """Creates a thread-safe connection with dictionary-like row factory and WAL concurrency mode."""
    global _db_initialized
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    if not _db_initialized:
        with _db_init_lock:
            if not _db_initialized:
                _create_tables(conn)
                _db_initialized = True
    return conn


@contextmanager
def db_session():
    """Context manager guaranteeing SQLite connection closing and statement finalization."""
    conn = get_db_connection()
    try:
        yield conn
    finally:
        try:
            conn.close()
        except Exception:
            pass


def init_db():
    """Initializes tables for documents, research runs, and system settings once at startup."""
    global _db_initialized
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
    except Exception:
        pass
    with _db_init_lock:
        _create_tables(conn)
        _db_initialized = True
    conn.close()
    logger.info("Initialized persistent SQLite workspace database at: " + DB_PATH)





# ==================== DOCUMENT OPERATIONS ====================



def save_document(doc_id: str, name: str, path: str, size: int, doc_type: str = "pdf", metadata: dict = None) -> dict[str, Any]:

    conn = get_db_connection()

    cursor = conn.cursor()

    now = datetime.datetime.now().isoformat()

    meta_json = json.dumps(metadata or {}, ensure_ascii=False)



    cursor.execute("""

        INSERT OR REPLACE INTO documents (id, name, path, size, doc_type, uploaded_at, metadata)

        VALUES (?, ?, ?, ?, ?, ?, ?)

    """, (doc_id, name, path, size, doc_type, now, meta_json))



    conn.commit()

    conn.close()



    return {

        "id": doc_id,

        "name": name,

        "path": path,

        "size": size,

        "type": doc_type,

        "uploaded_at": now,

    }





def get_document(doc_id: str) -> Optional[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))

    row = cursor.fetchone()

    if not row:

        # Resilient fallback: support prefix, name match, or path match

        cursor.execute(

            "SELECT * FROM documents WHERE ? LIKE id || '%' OR id LIKE ? || '%' OR name LIKE ? OR path LIKE ? LIMIT 1",

            (doc_id, doc_id, f"%{doc_id}%", f"%{doc_id}%")

        )

        row = cursor.fetchone()

    conn.close()

    if not row:

        return None

    return dict(row)





def list_documents() -> list[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM documents ORDER BY uploaded_at DESC")

    rows = cursor.fetchall()

    conn.close()

    return [dict(r) for r in rows]





def delete_document(doc_id: str) -> bool:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    deleted = cursor.rowcount > 0

    conn.commit()

    conn.close()

    return deleted


def sync_uploads_to_db(upload_dir: Optional[str] = None) -> int:
    """Register any PDF/TXT/MD files in upload_dir that are missing from the documents table."""
    import hashlib
    import re

    target_dir = upload_dir or settings.UPLOAD_DIR
    if not target_dir or not os.path.isdir(target_dir):
        return 0

    existing_paths = {
        os.path.abspath(d.get("path", "")).lower()
        for d in list_documents()
        if d.get("path")
    }
    existing_ids = {d.get("id") for d in list_documents() if d.get("id")}

    added = 0
    allowed_exts = {".pdf", ".txt", ".md"}
    for fname in sorted(os.listdir(target_dir)):
        if fname.startswith("."):
            continue
        full_path = os.path.join(target_dir, fname)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(fname)[1].lower()
        if ext not in allowed_exts:
            continue
        norm_path = os.path.abspath(full_path).lower()
        if norm_path in existing_paths:
            continue

        m = re.match(r"^(doc_[0-9a-fA-F]{8})_(.+)$", fname)
        if m:
            doc_id = m.group(1)
            display_name = m.group(2)
        else:
            doc_id = f"doc_{hashlib.sha1(fname.encode('utf-8')).hexdigest()[:10]}"
            display_name = fname

        if doc_id in existing_ids:
            doc_id = f"doc_{hashlib.sha1(norm_path.encode('utf-8')).hexdigest()[:10]}"

        try:
            size = os.path.getsize(full_path)
            save_document(
                doc_id=doc_id,
                name=display_name,
                path=full_path,
                size=size,
                doc_type=ext.lstrip("."),
                metadata={"restored_from_uploads": True},
            )
            existing_paths.add(norm_path)
            existing_ids.add(doc_id)
            added += 1
        except Exception as exc:
            logger.warning(f"[DB Sync] Failed to register '{fname}': {exc}")

    if added:
        logger.info(f"[DB Sync] Restored {added} document(s) from '{target_dir}' into workspace.db.")
    return added





# ==================== RUN OPERATIONS ====================



def _infer_execution_mode_from_traces(traces: list[Any]) -> Optional[str]:
    """Best-effort inference of execution_mode from reasoning_trace for legacy runs."""
    if not traces:
        return None
    for t in traces:
        if not isinstance(t, dict):
            continue
        act = str(t.get("action") or "").lower()
        for m_prefix in ("gpu_finetune", "gpu_max", "cpu_min", "cpu_max", "hybrid", "gemini"):
            if act.startswith(m_prefix):
                return m_prefix
    return None


def _deserialize_run_row(row: sqlite3.Row) -> dict[str, Any]:
    """Converts a research_runs SQLite row into a normalized dictionary."""
    d = dict(row)
    d["verified_claims"] = json.loads(d.get("verified_claims") or "[]")
    d["rejected_claims"] = json.loads(d.get("rejected_claims") or "[]")
    d["evidence_spans"] = json.loads(d.get("evidence_spans") or "[]")
    d["reasoning_trace"] = json.loads(d.get("reasoning_trace") or "[]")
    if not d.get("execution_mode"):
        inferred = _infer_execution_mode_from_traces(d["reasoning_trace"])
        if inferred:
            d["execution_mode"] = inferred
    return d


def save_run(
    run_id: str,
    question: str,
    status: str = "processing",
    final_report: Optional[str] = None,
    verified_claims: list = None,
    rejected_claims: list = None,
    evidence_spans: list = None,
    reasoning_trace: list = None,
    error: Optional[str] = None,
    document_id: Optional[str] = None,
    session_id: Optional[str] = None,
    execution_mode: Optional[str] = None,
) -> dict[str, Any]:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.datetime.now().isoformat()

    if not session_id:
        session_id = f"session_{uuid.uuid4().hex[:10]}"

    cursor.execute("SELECT id FROM chat_sessions WHERE id = ?", (session_id,))
    if not cursor.fetchone():
        clean_title = (question or "Cuộc trò chuyện").strip()
        if clean_title.startswith("/"):
            clean_title = clean_title.lstrip("/").replace("-", " ").capitalize()
        if len(clean_title) > 60:
            clean_title = clean_title[:57] + "..."
        cursor.execute("""
            INSERT INTO chat_sessions (id, title, created_at, updated_at, document_id)
            VALUES (?, ?, ?, ?, ?)
        """, (session_id, clean_title or "Đoạn nghiên cứu", now, now, document_id))
    else:
        cursor.execute("""
            UPDATE chat_sessions SET updated_at = ?, document_id = COALESCE(?, document_id) WHERE id = ?
        """, (now, document_id, session_id))

    cursor.execute("""
        INSERT OR REPLACE INTO research_runs (
            id, question, status, created_at, final_report,
            verified_claims, rejected_claims, evidence_spans, reasoning_trace, error, document_id, session_id, execution_mode
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        run_id,
        question,
        status,
        now,
        final_report,
        json.dumps(verified_claims or [], ensure_ascii=False),
        json.dumps(rejected_claims or [], ensure_ascii=False),
        json.dumps(evidence_spans or [], ensure_ascii=False),
        json.dumps(reasoning_trace or [], ensure_ascii=False),
        error,
        document_id,
        session_id,
        execution_mode,
    ))

    conn.commit()
    conn.close()

    return get_run(run_id)





def update_run_result(

    run_id: str,

    status: str,

    final_report: str = "",

    verified_claims: list = None,

    rejected_claims: list = None,

    evidence_spans: list = None,

    reasoning_trace: list = None,

    error: Optional[str] = None,

    execution_mode: Optional[str] = None,

):

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("""

        UPDATE research_runs SET

            status = ?,

            final_report = ?,

            verified_claims = ?,

            rejected_claims = ?,

            evidence_spans = ?,

            reasoning_trace = ?,

            error = ?,

            execution_mode = COALESCE(?, execution_mode)

        WHERE id = ?

    """, (

        status,

        final_report,

        json.dumps(verified_claims or [], ensure_ascii=False),

        json.dumps(rejected_claims or [], ensure_ascii=False),

        json.dumps(evidence_spans or [], ensure_ascii=False),

        json.dumps(reasoning_trace or [], ensure_ascii=False),

        error,

        execution_mode,

        run_id,

    ))

    conn.commit()

    conn.close()





def get_run(run_id: str) -> Optional[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM research_runs WHERE id = ?", (run_id,))

    row = cursor.fetchone()

    conn.close()

    if not row:

        return None

    return _deserialize_run_row(row)





def list_runs() -> list[dict[str, Any]]:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT * FROM research_runs ORDER BY created_at DESC, rowid DESC")

    rows = cursor.fetchall()

    conn.close()

    return [_deserialize_run_row(row) for row in rows]





def delete_run(run_id: str) -> bool:

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("DELETE FROM research_runs WHERE id = ?", (run_id,))

    deleted = cursor.rowcount > 0

    conn.commit()

    conn.close()

    return deleted


def clear_all_runs() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM research_runs")
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def cleanup_old_runs(retention_days: int = 30, keep_minimum: int = 200) -> int:
    """
    Cleans up old research runs older than retention_days while preserving at least keep_minimum recent runs.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        DELETE FROM research_runs 
        WHERE id NOT IN (
            SELECT id FROM research_runs ORDER BY created_at DESC LIMIT ?
        )
        AND datetime(created_at) < datetime('now', '-' || ? || ' days')
    """, (keep_minimum, retention_days))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted







# ==================== CHAT SESSION OPERATIONS ====================

def create_session(session_id: str, title: str, document_id: Optional[str] = None) -> dict[str, Any]:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.datetime.now().isoformat()
    cursor.execute("""
        INSERT OR REPLACE INTO chat_sessions (id, title, created_at, updated_at, document_id)
        VALUES (?, ?, ?, ?, ?)
    """, (session_id, title, now, now, document_id))
    conn.commit()
    conn.close()
    return get_session(session_id)


def get_session(session_id: str) -> Optional[dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return dict(row)


def list_sessions() -> list[dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id, s.title, s.created_at, s.updated_at, s.document_id,
               COUNT(r.id) as message_count
        FROM chat_sessions s
        LEFT JOIN research_runs r ON s.id = r.session_id
        GROUP BY s.id
        ORDER BY s.updated_at DESC, s.created_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def rename_session(session_id: str, new_title: str) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.datetime.now().isoformat()
    cursor.execute("""
        UPDATE chat_sessions SET title = ?, updated_at = ? WHERE id = ?
    """, (new_title.strip(), now, session_id))
    updated = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return updated


def delete_session(session_id: str) -> bool:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    sess_deleted = cursor.rowcount > 0
    cursor.execute("DELETE FROM research_runs WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()
    return sess_deleted


def clear_all_sessions() -> int:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_sessions")
    cursor.execute("DELETE FROM research_runs")
    count = cursor.rowcount
    conn.commit()
    conn.close()
    return count


def get_session_runs(session_id: str) -> list[dict[str, Any]]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM research_runs WHERE session_id = ? ORDER BY created_at ASC", (session_id,))
    rows = cursor.fetchall()
    conn.close()
    return [_deserialize_run_row(row) for row in rows]


# ==================== LLM CACHE OPERATIONS ====================



def get_cached_llm(prompt_hash: str) -> Optional[str]:

    """Retrieves cached LLM completion by prompt hash."""

    conn = get_db_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT response FROM llm_cache WHERE prompt_hash = ?", (prompt_hash,))

    row = cursor.fetchone()

    conn.close()

    return row["response"] if row else None





def set_cached_llm(prompt_hash: str, prompt: str, response: str):

    """Caches LLM response to eliminate redundant API calls."""

    conn = get_db_connection()

    cursor = conn.cursor()

    now = datetime.datetime.now().isoformat()

    cursor.execute("""

        INSERT OR REPLACE INTO llm_cache (prompt_hash, prompt, response, created_at)

        VALUES (?, ?, ?, ?)

    """, (prompt_hash, prompt, response, now))

    conn.commit()

    conn.close()







def log_api_usage(provider: str, model: str, endpoint: str = "generateContent", timestamp: Optional[str] = None):
    """Logs an external API request (e.g. Gemini API) into api_usage_logs for daily quota tracking."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        ts = timestamp or datetime.datetime.now().isoformat()
        cursor.execute(
            "INSERT INTO api_usage_logs (provider, model, endpoint, timestamp) VALUES (?, ?, ?, ?)",
            (provider, model, endpoint, ts),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"Failed to log API usage for {provider}/{model}: {e}")


# Initialize on import

init_db()

