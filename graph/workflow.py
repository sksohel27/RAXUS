"""
LangGraph workflow — dispatches agent tasks via Celery with direct fallback.

Fix #4 applied:
  asyncio.get_event_loop() replaced with asyncio.get_running_loop() in
  _dispatch_task(). get_event_loop() is deprecated in Python 3.10+ when
  called from an async context and raises DeprecationWarning (will become
  an error in a future release).

Fallback chain per node:
  1. Celery task (distributed worker)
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


# ── Celery dispatch helper ────────────────────────────────────────────────────

async def _dispatch_task(task_fn, state: dict, timeout: int = 120) -> dict:
    """
    Dispatch a Celery task and await its result.
    Falls back to direct async call if Celery is unavailable.

    FIX #4: asyncio.get_event_loop() → asyncio.get_running_loop()
    get_event_loop() is deprecated in Python 3.10+ inside async functions.
    """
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