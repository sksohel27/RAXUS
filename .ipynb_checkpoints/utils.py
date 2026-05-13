"""
Shared utilities — single source of truth for cross-module constants.

Fix (5): FOLLOWUP_RE defined here and imported everywhere else.
         Previously it was duplicated across intent.py and main.py,
         causing subtle divergence bugs.

Added: CircuitBreaker — formalises the ad-hoc model-blocking logic that
       was previously scattered across researcher.py, critic.py, and
       summarizer.py. Each external service (Groq, Tavily, Redis) can now
       have its own named breaker with independent state.
"""
import re
import time
import asyncio
from typing import Callable, Any, Optional


# ── Follow-up detection regex ─────────────────────────────────────────────────
# Matches vague follow-up phrases that reference prior context.
# Used by intent classifier (Tier 0) and query resolver in main.py.

FOLLOWUP_RE = re.compile(
    r"\b("
    r"research\s+it|research\s+that|research\s+this|research\s+more"
    r"|tell\s+me\s+more|more\s+details?|more\s+info(?:rmation)?"
    r"|elaborate|expand\s+on\s+(it|that|this)|dig\s+deeper"
    r"|go\s+deeper|go\s+further|more\s+on\s+(it|that|this)"
    r"|explain\s+(it|that|this)\s+more|more\s+about\s+(it|that|this)"
    r"|yes\s+(?:do\s+)?research|yes\s+look\s+it\s+up"
    r"|find\s+out\s+more|learn\s+more"
    r"|and\s+(?:also\s+)?(?:research|look\s+(?:into|up))\s+(it|that|this)"
    r")\b",
    re.IGNORECASE,
)


# ── Circuit Breaker ───────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Circuit breaker for external service calls (LLM APIs, Redis, Tavily, etc.).

    States:
      CLOSED    — normal operation; failures are counted
      OPEN      — service is failing; calls are rejected immediately
      HALF_OPEN — recovery probe; a fixed number of successes re-closes the circuit

    State transitions:
      CLOSED → OPEN      when failure_count >= failure_threshold
      OPEN   → HALF_OPEN after recovery_timeout seconds
      HALF_OPEN → CLOSED when success_count >= success_threshold
      HALF_OPEN → OPEN   on any failure

    Usage:
        breaker = CircuitBreaker("groq-api", failure_threshold=5)
        result  = await breaker.call(some_async_fn, arg1, arg2)

    This formalises the ad-hoc `_block_model` / `_is_model_blocked` logic
    in researcher.py with a standard, named fault-tolerance pattern.
    """

    CLOSED    = "CLOSED"
    OPEN      = "OPEN"
    HALF_OPEN = "HALF_OPEN"

    def __init__(
        self,
        name:              str,
        failure_threshold: int   = 5,
        recovery_timeout:  float = 60.0,
        success_threshold: int   = 2,
    ) -> None:
        self.name              = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout  = recovery_timeout
        self.success_threshold = success_threshold

        self._state:          str   = self.CLOSED
        self._failure_count:  int   = 0
        self._success_count:  int   = 0
        self._last_failure_t: float = 0.0

    # ── State machine ─────────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        """Return current state, automatically transitioning OPEN→HALF_OPEN."""
        if (
            self._state == self.OPEN
            and time.monotonic() - self._last_failure_t >= self.recovery_timeout
        ):
            self._state         = self.HALF_OPEN
            self._success_count = 0
            print(f"🟡 CircuitBreaker '{self.name}': OPEN → HALF_OPEN (probing)")
        return self._state

    def is_open(self) -> bool:
        return self.state == self.OPEN

    def record_success(self) -> None:
        if self._state == self.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.success_threshold:
                self._state         = self.CLOSED
                self._failure_count = 0
                print(f"✅ CircuitBreaker '{self.name}': HALF_OPEN → CLOSED")
        elif self._state == self.CLOSED:
            # Decay failure count on success to avoid hair-trigger opens
            self._failure_count = max(0, self._failure_count - 1)

    def record_failure(self) -> None:
        self._failure_count  += 1
        self._last_failure_t  = time.monotonic()

        if self._state == self.CLOSED and self._failure_count >= self.failure_threshold:
            self._state = self.OPEN
            print(
                f"🔴 CircuitBreaker '{self.name}': CLOSED → OPEN "
                f"(failures={self._failure_count})"
            )
        elif self._state == self.HALF_OPEN:
            self._state = self.OPEN
            print(f"🔴 CircuitBreaker '{self.name}': HALF_OPEN → OPEN")

    # ── Call wrapper ──────────────────────────────────────────────────────────

    async def call(self, coro_fn: Callable, *args: Any, **kwargs: Any) -> Any:
        """
        Execute coro_fn(*args, **kwargs) with circuit breaker protection.

        - If OPEN: raises RuntimeError immediately (fast fail).
        - If CLOSED or HALF_OPEN: awaits the coroutine, records
          success/failure, and propagates exceptions to the caller.
        """
        if self.is_open():
            raise RuntimeError(
                f"CircuitBreaker '{self.name}' is OPEN — call rejected. "
                f"Will probe again in ~{self.recovery_timeout:.0f}s."
            )
        try:
            result = await coro_fn(*args, **kwargs)
            self.record_success()
            return result
        except Exception:
            self.record_failure()
            raise

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(name={self.name!r}, state={self.state}, "
            f"failures={self._failure_count}/{self.failure_threshold})"
        )


# ── Pre-built breakers (import and use in other modules as needed) ─────────────

groq_breaker   = CircuitBreaker("groq-api",   failure_threshold=5, recovery_timeout=120.0)
tavily_breaker = CircuitBreaker("tavily-api", failure_threshold=3, recovery_timeout=60.0)
redis_breaker  = CircuitBreaker("redis",      failure_threshold=3, recovery_timeout=30.0)