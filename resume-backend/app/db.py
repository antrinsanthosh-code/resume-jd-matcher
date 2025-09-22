# app/db.py
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, List, Dict

from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row

load_dotenv()

# Prefer a single DATABASE_URL if provided; otherwise build one from PG* vars
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    PG_HOST = os.getenv("PGHOST", "localhost")
    PG_PORT = int(os.getenv("PGPORT", "5432"))
    PG_DB   = os.getenv("PGDATABASE", "resumeai")
    PG_USER = os.getenv("PGUSER", "resumeai")
    PG_PASS = os.getenv("PGPASSWORD", "resumeai")
    DATABASE_URL = f"postgresql://{PG_USER}:{PG_PASS}@{PG_HOST}:{PG_PORT}/{PG_DB}"

# We keep a single reusable connection (simple pool substitute).
# psycopg v3 will reconnect automatically if the connection is lost.
_conn: psycopg.Connection | None = None


def _ensure_conn() -> psycopg.Connection:
    """Create or reuse a single connection."""
    global _conn
    if _conn is None or _conn.closed:
        _conn = psycopg.connect(DATABASE_URL, autocommit=False)
    return _conn


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    """
    Context manager returning a live psycopg v3 connection.
    We don't close it on exit (acts like a tiny pool); callers should commit.
    """
    conn = _ensure_conn()
    try:
        yield conn
    finally:
        # keep the connection open for reuse
        pass


# ----- helpers ---------------------------------------------------------------

def _vec_literal(vec: List[float]) -> str:
    """
    Convert a Python list[float] into the pgvector textual literal, e.g. "[0.1,0.2]".
    We pass this as a string and cast to ::vector in SQL to avoid custom adapters.
    """
    # Keep a reasonable precision so vectors compare well
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


# ----- schema / init ---------------------------------------------------------

def init_db() -> None:
    """
    Ensure pgvector is enabled and our demo tables exist.

    NOTE: VECTOR(256) assumes your embedder returns 256-dim vectors.
          Change to 384/768/etc. to match your model.
    """
    with get_conn() as conn, conn.cursor() as cur:
        # Enable pgvector
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # Table for parsed resumes
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS resumes (
                id          BIGSERIAL PRIMARY KEY,
                name        TEXT,
                text        TEXT,
                embedding   VECTOR(256),
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )

        # Table for arbitrary documents (e.g., job postings you crawl & embed)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS docs (
                id          BIGSERIAL PRIMARY KEY,
                title       TEXT,
                url         TEXT,
                text        TEXT,
                embedding   VECTOR(256),
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )

        # ANN indexes (optional but recommended for speed)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS resumes_embedding_idx
            ON resumes USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS docs_embedding_idx
            ON docs USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
        """)

        conn.commit()


# ----- CRUD / queries --------------------------------------------------------

def upsert_resume(name: str, text: str, vec: List[float]) -> int:
    """
    Insert a resume row and return its id.
    """
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO resumes (name, text, embedding)
            VALUES (%s, %s, (%s)::vector)
            RETURNING id;
            """,
            (name, text, _vec_literal(vec)),
        )
        new_id = cur.fetchone()[0]
        conn.commit()
        return new_id


def search_docs_by_vector(vec: List[float], k: int = 10) -> List[Dict]:
    """
    Return top-k docs ordered by L2 distance to the query vector.

    Use "<->" for L2; switch to "<#>" for inner product or "<=>" for cosine
    if you've created the appropriate index/operator class.
    """
    with get_conn() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT id, title, url, text,
                   (embedding <-> (%s)::vector) AS distance
            FROM docs
            ORDER BY embedding <-> (%s)::vector
            LIMIT %s;
            """,
            (_vec_literal(vec), _vec_literal(vec), k),
        )
        return list(cur.fetchall())
