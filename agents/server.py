"""
RAXUS — FastAPI server.

Changes vs previous version:
  • _history (ephemeral in-process list) replaced with HistoryRepository from db.py.
    When DATABASE_URL is set, history now persists across restarts in PostgreSQL.
    Falls back to in-memory list when no DB is configured (dev/test unchanged).
  • /health endpoint reports is_db_backed flag so frontend can show DB status.
  • All history reads/writes go through get_history_repo() singleton.

Endpoints expected by the frontend:
  GET  /health                    → { redis, db_backed, model_count, models[] }
  POST /research/stream           → SSE stream of pipeline events
  GET  /history?limit=N           → list of past research sessions
  DELETE /history                 → clear all history
  DELETE /memory/{session_id}     → clear backend memory for a session

SSE event shapes emitted to the frontend:
  { type:"start",         intent, resolved_query }
  { type:"node_complete", node:"research",  model_count, models_used[], models_failed[] }
  { type:"node_complete", node:"critique",  iteration, approved }
  { type:"node_complete", node:"summarize", final_report }
  { type:"error",         message }
  { type:"done" }
"""
import asyncio
import json
import os
import time
import uuid
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents.chat       import chat
from agents.intent     import classify_intent
from agents.memory     import get_memory
from agents.researcher import (
    _active_models,
    _invoke_with_retry,
    GROQ_PRIMARY_MODELS,
    GROQ_EXTENDED_MODELS,
    GROQ_FALLBACK_MODELS,
)
from graph.workflow import build_workflow, ResearchState
from main import _resolve_query, _extract_topic
from db import get_history_repo   # ← replaces the old _history list

app = FastAPI(title="RAXUS", version="2.1.0")


# ── Request model ─────────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query:      str
    session_id: Optional[str] = "default"
    mode:       Optional[str] = "auto"   # "auto" | "chat" | "research"


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    Returns:
      redis       — whether Redis is reachable
      db_backed   — whether PostgreSQL history store is active
      model_count — total models in the pool
      models      — list of model strings
    """
    redis_ok = False
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        await r.ping()
        redis_ok = True
    except Exception:
        pass

    all_models = (
        [f"groq/{m}" for m in GROQ_PRIMARY_MODELS]
        + [f"groq/{m}" for m in GROQ_EXTENDED_MODELS]
    )
    if os.getenv("GOOGLE_API_KEY"):
        all_models += ["google/gemini-1.5-flash", "google/gemini-2.0-flash-exp"]
    all_models += [f"groq/{m}" for m in GROQ_FALLBACK_MODELS]

    return {
        "status":      "ok",
        "redis":       redis_ok,
        "db_backed":   get_history_repo().is_db_backed,   # new field
        "model_count": len(all_models),
        "models":      all_models,
    }


# ── SSE helper ────────────────────────────────────────────────────────────────

def sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ── Research / chat stream ────────────────────────────────────────────────────

async def _stream_pipeline(req: ResearchRequest) -> AsyncGenerator[str, None]:
    """Core SSE generator. Handles both chat and research intents."""
    session_id = req.session_id or "default"
    memory     = get_memory()
    history    = await memory.get_history(session_id)

    if req.mode == "chat":
        intent = "chat"
    elif req.mode == "research":
        intent = "research"
    else:
        intent = await classify_intent(req.query, history=history)

    resolved = await _resolve_query(req.query, history, session_id)

    yield sse({
        "type":           "start",
        "intent":         intent,
        "resolved_query": resolved,
    })

    topic = await _extract_topic(resolved)
    await memory.add_turn(session_id, "user", req.query, intent=intent, topic=topic)

    # ── Chat branch ───────────────────────────────────────────────────────────
    if intent == "chat":
        try:
            response = await chat(query=resolved, history=history)
            await memory.add_turn(session_id, "assistant", response, intent="chat", topic=topic)
            yield sse({
                "type":         "node_complete",
                "node":         "summarize",
                "final_report": response,
            })
        except Exception as e:
            yield sse({"type": "error", "message": str(e)})
        finally:
            yield sse({"type": "done"})
        return

    # ── Research branch ───────────────────────────────────────────────────────
    active_models = await _active_models()

    initial_state: ResearchState = {
        "query":         resolved,
        "research":      "",
        "critique":      "",
        "approved":      False,
        "final_report":  "",
        "messages":      [],
        "iteration":     0,
        "model_outputs": [],
        "history":       history,
    }

    last_iteration = 0
    last_research  = ""

    try:
        workflow = build_workflow()
        app_wf   = workflow.compile()

        async for event in app_wf.astream(initial_state, stream_mode="values"):
            iter_now = event.get("iteration", 0)
            research = event.get("research", "")
            critique = event.get("critique", "")
            approved = event.get("approved", False)
            report   = event.get("final_report", "")

            if research and research != last_research:
                last_research = research
                model_count   = len(event.get("model_outputs", []))
                all_model_names = [f"{p}/{m}" for p, m in active_models]
                yield sse({
                    "type":          "node_complete",
                    "node":          "research",
                    "iteration":     iter_now,
                    "model_count":   model_count,
                    "models_used":   all_model_names[:model_count],
                    "models_failed": all_model_names[model_count:],
                })

            if critique and iter_now != last_iteration:
                last_iteration = iter_now
                yield sse({
                    "type":      "node_complete",
                    "node":      "critique",
                    "iteration": iter_now,
                    "approved":  approved,
                })

            if report:
                await memory.add_turn(
                    session_id, "summarizer", report, intent="research", topic=topic
                )
                # Persist via HistoryRepository (PostgreSQL or in-memory fallback)
                get_history_repo().add({
                    "id":           str(uuid.uuid4()),
                    "session_id":   session_id,
                    "query":        req.query,
                    "resolved":     resolved,
                    "final_report": report,
                    "iterations":   iter_now,
                    "timestamp":    time.time(),
                })
                yield sse({
                    "type":         "node_complete",
                    "node":         "summarize",
                    "final_report": report,
                })
                break

    except Exception as e:
        yield sse({"type": "error", "message": str(e)})
    finally:
        yield sse({"type": "done"})


@app.post("/research/stream")
async def research_stream(req: ResearchRequest):
    return StreamingResponse(
        _stream_pipeline(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── History ───────────────────────────────────────────────────────────────────

@app.get("/history")
async def get_history(limit: int = 20):
    """Return most recent research sessions, newest first."""
    return get_history_repo().list(limit=limit)


@app.delete("/history")
async def delete_history():
    get_history_repo().clear()
    return {"deleted": True}


# ── Memory ────────────────────────────────────────────────────────────────────

@app.delete("/memory/{session_id}")
async def delete_memory(session_id: str):
    """Clear backend memory for a session (called by frontend CLEAR MEMORY button)."""
    memory = get_memory()
    await memory.clear(session_id)
    return {"deleted": True, "session_id": session_id}


# ── Static files ──────────────────────────────────────────────────────────────

app.mount("/", StaticFiles(directory="static", html=True), name="static")