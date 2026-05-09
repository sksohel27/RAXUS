"""
Circuit breaker — per-model fault isolation using pybreaker.

Fix #6 applied:
  listener.success(breaker) → listener.success(breaker, _time.time())
  pybreaker's CircuitBreakerListener.success() signature is:
    success(cb: CircuitBreaker, time: float)
  Calling it with one argument raised TypeError silently swallowed by the
  except block, meaning successful calls never reset the failure counter.

States:
  CLOSED    — normal operation, calls go through
  OPEN      — too many failures, calls blocked immediately
  HALF-OPEN — probe phase after reset_timeout, one call allowed through

State is stored in Redis so ALL Celery workers share the same circuit state.
Falls back to in-memory if Redis is unavailable.
"""
import os
import time as _time
import asyncio
import pybreaker


# ── Redis-backed storage ───────────────────────────────────────────────────────

class RedisCircuitBreakerStorage(pybreaker.CircuitBreakerStorage):
    """
    Stores circuit breaker counters and state in Redis.
    All Celery workers share the same keys so a breaker opened by worker-1
    is immediately visible to worker-2.
    """

    def __init__(self, name: str):
        super().__init__(name)
        self._r        = None
        self._fallback = {
            "state":     pybreaker.STATE_CLOSED,
            "counter":   0,
            "opened_at": None,
        }
        self._init_redis()

    def _init_redis(self):
        try:
            import redis
            self._r = redis.from_url(
                os.getenv("REDIS_URL", "redis://localhost:6379"),
                decode_responses=True,
                socket_connect_timeout=2,
            )
            self._r.ping()
        except Exception as e:
            print(f"⚠ CircuitBreaker: Redis unavailable ({e}), using in-memory state")
            self._r = None

    def _key(self, field: str) -> str:
        return f"cb:{self.name}:{field}"

    # ── state ─────────────────────────────────────────────────────────────────
    @property
    def state(self) -> str:
        if self._r:
            try:
                return self._r.get(self._key("state")) or pybreaker.STATE_CLOSED
            except Exception:
                pass
        return self._fallback["state"]

    @state.setter
    def state(self, value: str):
        if self._r:
            try:
                self._r.set(self._key("state"), value)
                return
            except Exception:
                pass
        self._fallback["state"] = value

    # ── counter ───────────────────────────────────────────────────────────────
    @property
    def counter(self) -> int:
        if self._r:
            try:
                return int(self._r.get(self._key("counter")) or 0)
            except Exception:
                pass
        return self._fallback["counter"]

    @counter.setter
    def counter(self, value: int):
        if self._r:
            try:
                self._r.set(self._key("counter"), value)
                return
            except Exception:
                pass
        self._fallback["counter"] = value

    def increment_counter(self):
        if self._r:
            try:
                self._r.incr(self._key("counter"))
                return
            except Exception:
                pass
        self._fallback["counter"] += 1

    def reset_counter(self):
        self.counter = 0

    # ── opened_at ─────────────────────────────────────────────────────────────
    @property
    def opened_at(self):
        if self._r:
            try:
                v = self._r.get(self._key("opened_at"))
                return float(v) if v else None
            except Exception:
                pass
        return self._fallback["opened_at"]

    @opened_at.setter
    def opened_at(self, value):
        if self._r:
            try:
                if value is not None:
                    self._r.set(self._key("opened_at"), float(value))
                else:
                    self._r.delete(self._key("opened_at"))
                return
            except Exception:
                pass
        self._fallback["opened_at"] = value


# ── Breaker registry ──────────────────────────────────────────────────────────

_breakers: dict[str, pybreaker.CircuitBreaker] = {}


def get_breaker(model_name: str) -> pybreaker.CircuitBreaker:
    """
    Return (or create) a circuit breaker for a given model.
      fail_max=3       — open after 3 consecutive failures
      reset_timeout=60 — probe after 60 seconds
    """
    if model_name not in _breakers:
        _breakers[model_name] = pybreaker.CircuitBreaker(
            fail_max=3,
            reset_timeout=60,
            state_storage=RedisCircuitBreakerStorage(model_name),
            name=model_name,
        )
    return _breakers[model_name]


# ── Protected async LLM call ──────────────────────────────────────────────────

async def protected_llm_call(llm, messages: list, model_name: str = "unknown"):
    """
    Invoke an LLM with circuit breaker protection.

    - OPEN circuit  → raises CircuitBreakerError immediately (no call made)
    - Success       → records success; closes a HALF-OPEN circuit
    - Failure       → records failure; may open the circuit

    FIX #6: listener.success() now receives 2 args (cb, time) matching
    pybreaker's CircuitBreakerListener.success(cb, time) signature.
    Previously called with 1 arg, causing TypeError that silently prevented
    the failure counter from ever being reset on success.
    """
    breaker = get_breaker(model_name)

    if breaker.current_state == pybreaker.STATE_OPEN:
        raise pybreaker.CircuitBreakerError(
            f"Circuit breaker OPEN for {model_name} — skipping call"
        )

    try:
        result = await llm.ainvoke(messages)

        # FIX #6: pass both required arguments (cb, time)
        for listener in breaker.listeners:
            listener.success(breaker, _time.time())

        breaker._state_storage.reset_counter()
        if breaker.current_state == pybreaker.STATE_HALF_OPEN:
            breaker._state_storage.state = pybreaker.STATE_CLOSED
            print(f"✅ Circuit CLOSED for {model_name} (recovered)")
        return result

    except pybreaker.CircuitBreakerError:
        raise  # don't double-count

    except Exception as exc:
        breaker._state_storage.increment_counter()
        if breaker._state_storage.counter >= breaker.fail_max:
            breaker._state_storage.state     = pybreaker.STATE_OPEN
            breaker._state_storage.opened_at = _time.time()
            print(
                f"⚡ Circuit OPENED for {model_name} "
                f"({breaker.fail_max} failures) — will retry in {breaker.reset_timeout}s"
            )
        raise