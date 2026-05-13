"""
LangGraph workflow — dispatches agent tasks via Celery with direct fallback.

Fix #4 applied:
  asyncio.get_event_loop() replaced with asyncio.get_running_loop() in
  _dispatch_task(). get_event_loop() is deprecated in Python 3.10+ when
  called from an async context and raises DeprecationWarning (will become
  an error in a future release).

FIX #6 (hang fix):
  _dispatch_task() timeout reduced from 120 s → 25 s.
  A new _celery_available() fast-path check pings the broker before
  dispatching; if the broker is unreachable it skips Celery immediately
  instead of waiting for the 25 s timeout.  Total worst-case overhead
  per node dropped from 120 s to ~3 s.

Fallback chain per node:
  1. Celery task (distributed worker) — only attempted if broker is reachable
  2. Direct async call (in-process, original behaviour)
"""

import asyncio
from langgraph.graph import StateGraph, END
from typing import TypedDict, List


class ResearchState(TypedDict):
    query:            str
    research:         str
    critique:         str
    approved:         bool
    final_report:     str
    messages:         List[dict]
    iteration:        int
    model_outputs:    List[str]
    # FIX #5 support: these keys are set by researcher.py
    models_succeeded: List[str]
    models_failed:    List[str]
    history:          List[dict]


# ── Routing ───────────────────────────────────────────────────────────────────

def should_continue(state: ResearchState) -> str:
    if state.get("approved", False):
        return "summarize"
    if state.get("iteration", 0) >= 3:
        return "summarize"
    return "research"


# ── Celery broker fast-check ──────────────────────────────────────────────────

_celery_broker_ok: bool | None = None   # None = unchecked


async def _celery_available() -> bool:
    """
    FIX #6: Ping the Celery broker (Redis) before attempting task dispatch.
    Caches the result for the lifetime of the process.  This avoids the
    full 25 s timeout on every node when Celery is simply not running.
    """
    global _celery_broker_ok
    if _celery_broker_ok is not None:
        return _celery_broker_ok
    try:
        import os
        import redis
        url = os.getenv("REDIS_URL", "redis://localhost:6379")
        r   = redis.from_url(url, socket_connect_timeout=2)
        r.ping()
        _celery_broker_ok = True
        print("✅ Celery broker reachable — using distributed workers")
    except Exception as e:
        _celery_broker_ok = False
        print(f"⚠ Celery broker not reachable ({e}) — using direct in-process calls")
    return _celery_broker_ok


# ── Celery dispatch helper ────────────────────────────────────────────────────

async def _dispatch_task(task_fn, state: dict, timeout: int = 25) -> dict:
    """
    Dispatch a Celery task and await its result.
    Falls back to direct async call if Celery is unavailable.

    FIX #4: asyncio.get_event_loop() → asyncio.get_running_loop()
    FIX #6: timeout reduced 120 → 25 s; broker pre-check added so we skip
            Celery entirely (and avoid any wait) when Redis is unreachable.
    """
    if not await _celery_available():
        raise RuntimeError("Celery broker unavailable — using direct fallback")

    try:
        task = task_fn.delay(state)
        # FIX #4: use get_running_loop() — safe from within async context
        result = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: task.get(timeout=timeout),
        )
        return result
    except Exception as e:
        print(f"⚠ Celery dispatch failed ({e}) — falling back to direct call")
        fn_name = task_fn.name  # e.g. "tasks.run_research"
        if "research" in fn_name:
            from agents.researcher import research
            return await research(state)
        elif "critique" in fn_name:
            from agents.critic import critique
            return await critique(state)
        elif "summarize" in fn_name:
            from agents.summarizer import summarize
            return await summarize(state)
        raise


# ── Nodes ─────────────────────────────────────────────────────────────────────

async def research_node(state: ResearchState) -> ResearchState:
    updated              = dict(state)
    updated["iteration"] = state.get("iteration", 0) + 1

    try:
        from tasks import run_research_task
        result = await _dispatch_task(run_research_task, updated)
    except Exception:
        from agents.researcher import research
        result = await research(updated)

    return {**result, "iteration": updated["iteration"]}


async def critique_node(state: ResearchState) -> ResearchState:
    try:
        from tasks import run_critique_task
        return await _dispatch_task(run_critique_task, dict(state))
    except Exception:
        from agents.critic import critique
        return await critique(state)


async def summarize_node(state: ResearchState) -> ResearchState:
    try:
        from tasks import run_summarize_task
        return await _dispatch_task(run_summarize_task, dict(state))
    except Exception:
        from agents.summarizer import summarize
        return await summarize(state)


# ── Build ─────────────────────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    workflow = StateGraph(ResearchState)

    workflow.add_node("research",  research_node)
    workflow.add_node("critique",  critique_node)
    workflow.add_node("summarize", summarize_node)

    workflow.set_entry_point("research")
    workflow.add_edge("research", "critique")
    workflow.add_conditional_edges(
        "critique",
        should_continue,
        {"research": "research", "summarize": "summarize"},
    )
    workflow.add_edge("summarize", END)

    return workflow