"""
Database layer — SQLAlchemy + PostgreSQL for persistent research history.

Replaces the ephemeral `_history: list[dict]` in server.py.

Design decisions:
  • Repository pattern: callers never touch SQLAlchemy sessions directly.
  • Graceful degradation: falls back to an in-memory list when DATABASE_URL
    is not set (dev/test), so the app works without a database.
  • Connection pooling: pool_size=5, max_overflow=10 for concurrent requests.
  • Index on (session_id, timestamp) for fast per-user recency queries.

To enable PostgreSQL, set DATABASE_URL in .env:
  DATABASE_URL=postgresql://user:password@localhost:5432/raxus

Add to requirements.txt:
  sqlalchemy>=2.0
  psycopg2-binary   # or asyncpg for async driver
"""
import os
import time
import uuid
from typing import Optional

DATABASE_URL: Optional[str] = os.getenv("DATABASE_URL")

# ── ORM setup ─────────────────────────────────────────────────────────────────

try:
    from sqlalchemy import (
        Column, String, Float, Integer, Text,
        create_engine, Index,
    )
    from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session as _Session

    class Base(DeclarativeBase):
        pass

    class ResearchSession(Base):
        """
        Persists one completed research interaction.

        Columns:
          id           — UUID primary key
          session_id   — frontend session identifier (indexed)
          query        — the raw user query
          resolved     — the resolved query (after follow-up expansion)
          final_report — the full markdown report produced by the summarizer
          iterations   — how many critic→researcher loops ran
          timestamp    — unix epoch float, used for recency ordering
        """
        __tablename__  = "research_sessions"
        __table_args__ = (
            Index("ix_rs_session_ts", "session_id", "timestamp"),
        )

        id           = Column(String(36),  primary_key=True, default=lambda: str(uuid.uuid4()))
        session_id   = Column(String(64),  nullable=False, index=True)
        query        = Column(Text,         nullable=False)
        resolved     = Column(Text,         nullable=True)
        final_report = Column(Text,         nullable=True)
        iterations   = Column(Integer,      default=0)
        timestamp    = Column(Float,        nullable=False, default=time.time)

    _ORM_AVAILABLE = True

except ImportError:
    _ORM_AVAILABLE = False


# ── Repository ────────────────────────────────────────────────────────────────

class HistoryRepository:
    """
    Repository over ResearchSession records.

    Public interface:
      add(record: dict)        → persist one research entry
      list(limit: int)         → newest-first list of dicts
      clear()                  → wipe all entries
      is_db_backed: bool       → True when PostgreSQL is active

    All persistence details (sessions, commits, rollbacks) are encapsulated
    here; callers work only with plain Python dicts.
    """

    def __init__(self) -> None:
        self._engine:       Optional[object] = None
        self._SessionLocal: Optional[object] = None
        self._memory:       list[dict]        = []   # in-process fallback
        self.is_db_backed:  bool              = False
        self._init_db()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        if not _ORM_AVAILABLE:
            print("⚠ SQLAlchemy not installed — history stored in-process only")
            return
        if not DATABASE_URL:
            print("⚠ DATABASE_URL not set — history stored in-process only")
            return
        try:
            self._engine = create_engine(
                DATABASE_URL,
                pool_pre_ping=True,   # validate connections before use
                pool_size=5,          # base pool for concurrent requests
                max_overflow=10,      # extra connections under high load
            )
            Base.metadata.create_all(self._engine)
            self._SessionLocal = sessionmaker(
                bind=self._engine,
                expire_on_commit=False,
            )
            self.is_db_backed = True
            print("✅ PostgreSQL history store connected")
        except Exception as e:
            print(f"⚠ DB init failed ({e}) — falling back to in-process history")

    def _get_session(self) -> Optional["_Session"]:
        return self._SessionLocal() if self._SessionLocal else None

    # ── Public interface ──────────────────────────────────────────────────────

    def add(self, record: dict) -> None:
        """Persist a research session record. Falls back to in-memory on error."""
        if self.is_db_backed:
            try:
                with self._get_session() as s:
                    obj = ResearchSession(
                        id           = record.get("id",           str(uuid.uuid4())),
                        session_id   = record.get("session_id",   "default"),
                        query        = record.get("query",        ""),
                        resolved     = record.get("resolved",     ""),
                        final_report = record.get("final_report", ""),
                        iterations   = record.get("iterations",   0),
                        timestamp    = record.get("timestamp",    time.time()),
                    )
                    s.add(obj)
                    s.commit()
                return
            except Exception as e:
                print(f"⚠ DB write failed: {e}")

        # In-memory fallback — cap at 200 to avoid unbounded growth
        self._memory.append(record)
        if len(self._memory) > 200:
            self._memory = self._memory[-200:]

    def list(self, limit: int = 20) -> list[dict]:
        """Return at most `limit` entries ordered newest first."""
        if self.is_db_backed:
            try:
                with self._get_session() as s:
                    rows = (
                        s.query(ResearchSession)
                         .order_by(ResearchSession.timestamp.desc())
                         .limit(limit)
                         .all()
                    )
                    return [
                        {
                            "id":           r.id,
                            "session_id":   r.session_id,
                            "query":        r.query,
                            "resolved":     r.resolved     or "",
                            "final_report": r.final_report or "",
                            "iterations":   r.iterations,
                            "timestamp":    r.timestamp,
                        }
                        for r in rows
                    ]
            except Exception as e:
                print(f"⚠ DB read failed: {e}")

        items = sorted(self._memory, key=lambda x: x["timestamp"], reverse=True)
        return items[:limit]

    def clear(self) -> None:
        """Delete all history records."""
        if self.is_db_backed:
            try:
                with self._get_session() as s:
                    s.query(ResearchSession).delete()
                    s.commit()
                return
            except Exception as e:
                print(f"⚠ DB clear failed: {e}")
        self._memory.clear()


# ── Singleton ─────────────────────────────────────────────────────────────────

_repo: Optional[HistoryRepository] = None


def get_history_repo() -> HistoryRepository:
    """Return the process-wide HistoryRepository singleton."""
    global _repo
    if _repo is None:
        _repo = HistoryRepository()
    return _repo