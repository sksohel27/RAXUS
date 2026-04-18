"""
RAXUS — FastAPI server.

Endpoints expected by the frontend:
  GET  /health                    → { redis, model_count, models[] }
  POST /research/stream           → SSE stream of pipeline events
  GET  /history?limit=N           → list of past research sessions
  DELETE /history                 → clear all history
  DELETE /memory/{session_id}     → clear backend memory for a session  ← NEW

SSE event shapes emitted to the frontend:
  { type:"start",         intent, resolved_query }
  { type:"node_complete", node:"research",  model_count, models_used[], models_failed[] }
  { type:"node_complete", node:"critique",  iteration, approved }
  { type:"node_complete", node:"summarize", final_report }
  { type:"error",         message }
  { type:"done" }

Changes vs old server:
  • /health now returns model_count and models[] list
  • /research/stream reads session_id from body (not history array)
  • /research/stream emits resolved_query in "start" event
  • /research/stream emits models_used/models_failed in "research" node_complete
  • DELETE /memory/{session_id} endpoint added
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

app = FastAPI(title="RAXUS", version="2.0.0")

# ── History store (in-process for now; swap for DB as needed) ─────────────────
_history: list[dict] = []


# ── Request model ─────────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    query:      str
    session_id: Optional[str] = "default"   # FIX: frontend now sends this
    mode:       Optional[str] = "auto"       # "auto" | "chat" | "research"
    # history field removed — backend reads its own memory store instead


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    FIX: now returns model_count and models[] so the frontend badge
    shows real model count instead of hardcoded "2 MODELS ONLINE".
    """
    redis_ok = False
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        await r.ping()
        redis_ok = True
    except Exception:
        pass

    # Build the full model list (same logic as _active_models but synchronously)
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
        "model_count": len(all_models),
        "models":      all_models,
    }


# ── SSE helper ────────────────────────────────────────────────────────────────

def sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ── Research / chat stream ────────────────────────────────────────────────────

async def _stream_pipeline(req: ResearchRequest) -> AsyncGenerator[str, None]:
    """
    Core SSE generator. Handles both chat and research intents.
    """
    session_id = req.session_id or "default"
    memory     = get_memory()
    history    = await memory.get_history(session_id)

    # Classify intent — backend reads its own memory; no need for frontend history
    if req.mode == "chat":
        intent = "chat"
    elif req.mode == "research":
        intent = "research"
    else:
        intent = await classify_intent(req.query, history=history)

    # Resolve follow-up queries
    resolved = await _resolve_query(req.query, history, session_id)

    # Emit start event — include resolved_query so UI can update the input field
    yield sse({
        "type":           "start",
        "intent":         intent,
        "resolved_query": resolved,
    })

    # Extract topic for memory
    topic = await _extract_topic(resolved)

    # Store user turn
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

    # Track which nodes have been seen for SSE emission
    last_iteration = 0
    last_research  = ""

    try:
        workflow = build_workflow()
        app_wf   = workflow.compile()

        # Stream events via astream_events (LangGraph ≥ 0.1)
        async for event in app_wf.astream(initial_state, stream_mode="values"):
            # event is the full state snapshot after each node
            iter_now = event.get("iteration", 0)
            research = event.get("research", "")
            critique = event.get("critique", "")
            approved = event.get("approved", False)
            report   = event.get("final_report", "")

            # Researcher node completed (new research content)
            if research and research != last_research:
                last_research = research
                model_count   = len(event.get("model_outputs", []))
                # Build succeeded/failed lists from model_outputs
                all_model_names = [f"{p}/{m}" for p, m in active_models]
                models_used_count = model_count
                yield sse({
                    "type":         "node_complete",
                    "node":         "research",
                    "iteration":    iter_now,
                    "model_count":  models_used_count,
                    "models_used":  all_model_names[:models_used_count],
                    "models_failed": all_model_names[models_used_count:],
                })

            # Critique node completed
            if critique and iter_now != last_iteration:
                last_iteration = iter_now
                yield sse({
                    "type":      "node_complete",
                    "node":      "critique",
                    "iteration": iter_now,
                    "approved":  approved,
                })

            # Summarize node completed
            if report:
                await memory.add_turn(
                    session_id, "summarizer", report, intent="research", topic=topic
                )
                # Save to history store
                _history.append({
                    "id":           str(uuid.uuid4()),
                    "query":        req.query,
                    "resolved":     resolved,
                    "final_report": report,
                    "iterations":   iter_now,
                    "timestamp":    time.time(),
                    "session_id":   session_id,
                })
                yield sse({
                    "type":         "node_complete",
                    "node":         "summarize",
                    "final_report": report,
                })
                break  # Pipeline complete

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
            "Cache-Control":   "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── History ───────────────────────────────────────────────────────────────────

@app.get("/history")
async def get_history(limit: int = 20):
    """Return most recent research sessions, newest first."""
    items = sorted(_history, key=lambda x: x["timestamp"], reverse=True)
    return items[:limit]


@app.delete("/history")
async def delete_history():
    _history.clear()
    return {"deleted": True}


# ── Memory (NEW) ──────────────────────────────────────────────────────────────

@app.delete("/memory/{session_id}")
async def delete_memory(session_id: str):
    """
    FIX: Clear backend memory for a session.
    Frontend's "CLEAR MEMORY" button calls this so users can start fresh
    without reloading the page or generating a new session_id.
    """
    memory = get_memory()
    await memory.clear(session_id)
    return {"deleted": True, "session_id": session_id}


# ── Static files ──────────────────────────────────────────────────────────────

app.mount("/", StaticFiles(directory="static", html=True), name="static")