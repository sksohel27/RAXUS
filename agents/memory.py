"""
Memory manager — maintains conversation context across interactions.

Provides:
  • ConversationMemory : in-process sliding-window memory (last N turns)
  • MemoryStore        : optional Redis-backed persistent memory
  • get_memory_store() : factory — Redis if available, else in-process

Memory is keyed by session_id so multiple users/sessions stay isolated.
Each stored turn contains: role, content, timestamp, intent, query_topic.

The memory context injected into research/chat prompts is a compact summary
of recent turns — not a raw dump — to stay within token budgets.
"""
import os
import time
import json
from collections import deque
from typing import Optional


# ── In-process sliding-window memory ────────────────────────────────────────

class ConversationMemory:
    """
    Simple in-process conversation memory with a configurable window size.
    Thread-safe for single-process async use (asyncio is single-threaded).
    """

    def __init__(self, max_turns: int = 20):
        self._sessions: dict[str, deque] = {}
        self.max_turns = max_turns

    def _get_session(self, session_id: str) -> deque:
        if session_id not in self._sessions:
            self._sessions[session_id] = deque(maxlen=self.max_turns * 2)
        return self._sessions[session_id]

    def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = "",
        topic: str = "",
    ) -> None:
        """Append a single turn to the session's memory."""
        session = self._get_session(session_id)
        session.append({
            "role":      role,
            "content":   content,
            "intent":    intent,
            "topic":     topic,
            "timestamp": time.time(),
        })

    def get_history(self, session_id: str) -> list[dict]:
        """Return full history for a session as a list of dicts."""
        session = self._get_session(session_id)
        return list(session)

    def get_recent(self, session_id: str, n_turns: int = 6) -> list[dict]:
        """Return the last n_turns (user+assistant pairs) for a session."""
        history = self.get_history(session_id)
        return history[-(n_turns * 2):]

    def get_last_topic(self, session_id: str) -> str:
        """Return the most recent non-empty topic discussed."""
        history = self.get_history(session_id)
        for turn in reversed(history):
            if turn.get("topic"):
                return turn["topic"]
        return ""

    def get_last_user_query(self, session_id: str) -> str:
        """Return the most recent user message content."""
        history = self.get_history(session_id)
        for turn in reversed(history):
            if turn.get("role") == "user" and turn.get("content"):
                return turn["content"]
        return ""

    def clear(self, session_id: str) -> None:
        """Clear all memory for a session."""
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    def build_context_string(
        self,
        session_id: str,
        n_turns: int = 4,
        max_content_len: int = 250,
    ) -> str:
        """
        Build a compact context string for injection into prompts.
        Truncates long messages to avoid token bloat.
        """
        recent = self.get_recent(session_id, n_turns)
        if not recent:
            return ""

        lines = []
        for turn in recent:
            role    = turn.get("role", "")
            content = turn.get("content", "").strip()
            topic   = turn.get("topic", "")

            if not content:
                continue

            if len(content) > max_content_len:
                content = content[:max_content_len] + "..."

            if role == "user":
                label = "User"
                if topic:
                    label += f" (topic: {topic})"
            elif role in ("assistant", "raxus"):
                label = "Assistant"
            elif role == "summarizer":
                label = "Research Report"
            else:
                continue

            lines.append(f"{label}: {content}")

        return "\n".join(lines)

    def to_langchain_messages(
        self,
        session_id: str,
        n_turns: int = 6,
    ) -> list:
        """
        Convert recent history to LangChain message objects for LLM calls.
        """
        from langchain_core.messages import HumanMessage, AIMessage

        recent   = self.get_recent(session_id, n_turns)
        messages = []
        for turn in recent:
            role    = turn.get("role", "")
            content = turn.get("content", "")
            if not content:
                continue
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role in ("assistant", "raxus", "summarizer"):
                messages.append(AIMessage(content=content))
        return messages


# ── Redis-backed persistent memory (optional) ────────────────────────────────

class RedisMemoryStore:
    """
    Redis-backed memory store for persistent cross-restart memory.
    Falls back gracefully if Redis is not available.
    Each session is stored as a JSON list under key "raxus:memory:{session_id}".
    TTL defaults to 24 hours.
    """

    def __init__(
        self,
        redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379"),
        ttl: int = 86400,
    ):
        self.redis_url = redis_url
        self.ttl       = ttl
        self._client   = None
        self._available: Optional[bool] = None
        self.max_turns = 40

    async def _get_client(self):
        if self._available is False:
            return None
        if self._client is not None:
            return self._client
        try:
            import redis.asyncio as aioredis
            client = aioredis.from_url(self.redis_url, decode_responses=True)
            await client.ping()
            self._client    = client
            self._available = True
            print(f"✅ Redis memory store connected ({self.redis_url})")
            return client
        except Exception as e:
            self._available = False
            print(f"⚠ Redis not available — using in-process memory ({e})")
            return None

    def _key(self, session_id: str) -> str:
        return f"raxus:memory:{session_id}"

    async def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = "",
        topic: str = "",
    ) -> None:
        client = await self._get_client()
        if client is None:
            return
        try:
            key  = self._key(session_id)
            raw  = await client.get(key)
            data = json.loads(raw) if raw else []
            data.append({
                "role":      role,
                "content":   content,
                "intent":    intent,
                "topic":     topic,
                "timestamp": time.time(),
            })
            if len(data) > self.max_turns * 2:
                data = data[-(self.max_turns * 2):]
            await client.setex(key, self.ttl, json.dumps(data))
        except Exception as e:
            print(f"⚠ Redis write failed: {e}")

    async def get_history(self, session_id: str) -> list[dict]:
        client = await self._get_client()
        if client is None:
            return []
        try:
            raw = await client.get(self._key(session_id))
            return json.loads(raw) if raw else []
        except Exception:
            return []

    async def clear(self, session_id: str) -> None:
        client = await self._get_client()
        if client:
            try:
                await client.delete(self._key(session_id))
            except Exception:
                pass


# ── Unified memory interface ──────────────────────────────────────────────────

class UnifiedMemory:
    """
    Wraps both in-process ConversationMemory and optional RedisMemoryStore.
    Always writes to in-process memory; also writes to Redis when available.
    Reads from Redis first (more complete), falls back to in-process.
    """

    def __init__(self):
        self._local = ConversationMemory(max_turns=20)
        self._redis = RedisMemoryStore()

    async def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = "",
        topic: str = "",
    ) -> None:
        self._local.add_turn(session_id, role, content, intent, topic)
        await self._redis.add_turn(session_id, role, content, intent, topic)

    async def get_history(self, session_id: str) -> list[dict]:
        redis_history = await self._redis.get_history(session_id)
        if redis_history:
            return redis_history
        return self._local.get_history(session_id)

    async def get_context_string(
        self,
        session_id: str,
        n_turns: int = 4,
    ) -> str:
        history = await self.get_history(session_id)
        if not history:
            return ""

        recent = history[-(n_turns * 2):]
        lines  = []
        for turn in recent:
            role    = turn.get("role", "")
            content = turn.get("content", "").strip()
            topic   = turn.get("topic", "")

            if not content:
                continue

            truncated = content[:250] + "..." if len(content) > 250 else content

            if role == "user":
                label = f"User (topic: {topic})" if topic else "User"
            elif role in ("assistant", "raxus", "summarizer"):
                label = "Assistant"
            else:
                continue

            lines.append(f"{label}: {truncated}")

        return "\n".join(lines)

    async def get_last_user_query(self, session_id: str) -> str:
        history = await self.get_history(session_id)
        for turn in reversed(history):
            if turn.get("role") == "user" and turn.get("content"):
                return turn["content"]
        return ""

    async def get_last_topic(self, session_id: str) -> str:
        history = await self.get_history(session_id)
        for turn in reversed(history):
            if turn.get("topic"):
                return turn["topic"]
        return ""

    async def clear(self, session_id: str) -> None:
        self._local.clear(session_id)
        await self._redis.clear(session_id)


# ── Singleton ─────────────────────────────────────────────────────────────────

_memory_instance: Optional[UnifiedMemory] = None


def get_memory() -> UnifiedMemory:
    """Return the global memory singleton."""
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = UnifiedMemory()
    return _memory_instance