"""
RAXUS — Multi-Agent Research API

Fix (4): _resolve_query now explicitly prefers the most recent *user* message
         when extracting the topic for follow-up resolution.

Fix (5): FOLLOWUP_RE is now imported from utils.py — single source of truth.

Fix (6): Redis is now optional — falls back to MemorySaver if Redis is
         unavailable (e.g. on Railway free tier without Redis Stack).
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from graph.workflow import build_workflow
from contextlib import asynccontextmanager
from utils import FOLLOWUP_RE
import uuid, os, json
from datetime import datetime

load_dotenv()

graph        = None
_redis_saver = None
redis_client = None   # None means Redis is unavailable — all guarded below


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph, _redis_saver, redis_client

    from langgraph.checkpoint.memory import MemorySaver

    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")

    try:
        import redis.asyncio as aioredis
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        redis_client = aioredis.from_url(redis_url, decode_responses=True)
        await redis_client.ping()   # quick reachability test — fails fast if down

        _redis_saver = AsyncRedisSaver.from_conn_string(redis_url)
        checkpointer = await _redis_saver.__aenter__()
        print("✅ Redis checkpointer ready")

    except Exception as e:
        print(f"⚠  Redis unavailable ({e})")
        print("⚠  Falling back to in-memory checkpointer (no cross-session history)")
        _redis_saver = None
        redis_client = None
        checkpointer = MemorySaver()

    graph = build_workflow().compile(checkpointer=checkpointer)
    print("✅ Graph compiled successfully")
    yield

    if _redis_saver is not None:
        try:
            import redis.asyncio as aioredis
            await redis_client.aclose()
            await _redis_saver.__aexit__(None, None, None)
        except Exception:
            pass


app = FastAPI(title="RAXUS — Multi-Agent Research API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Models ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query:   str
    history: list[dict] | None = None
    mode:    str | None        = None   # "chat" | "research" | None (auto)


class ResearchResponse(BaseModel):
    session_id:   str
    final_report: str
    messages:     list
    iterations:   int


# ─── Static files ─────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse("static/index.html")


# ─── Follow-up query resolver ─────────────────────────────────────────────────

async def _resolve_query(query: str, history: list[dict] | None) -> str:
    """
    Replace vague follow-ups ('research it', 'tell me more') with the actual
    topic extracted from conversation history.

    FIX (4): Explicitly prefers the most recent *user* message for topic
    extraction instead of the assistant's (often very long) last response.
    """
    if not FOLLOWUP_RE.search(query.strip()) or not history:
        return query

    source_content: str | None = None

    # Pass 1 — most recent user turn
    for turn in reversed(history):
        if turn.get("role") == "user" and len(turn.get("content", "").strip()) > 10:
            source_content = turn["content"].strip()
            break

    # Pass 2 — fall back to most recent assistant turn
    if source_content is None:
        for turn in reversed(history):
            if turn.get("role") in ("assistant", "raxus") and len(turn.get("content", "").strip()) > 10:
                source_content = turn["content"].strip()
                break

    if source_content is None:
        return query

    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage, SystemMessage
        from agents.researcher import _invoke_with_retry
        llm  = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
        resp = await _invoke_with_retry(llm, [
            SystemMessage(content=(
                "Extract the core research topic from the message below. "
                "Return ONLY the topic as a short noun phrase — no extra words, no punctuation."
            )),
            HumanMessage(content=source_content[:300]),
        ])
        topic = resp.content.strip()
        print(f"🔗 Follow-up resolved: '{query}' → '{topic}'")
        return topic
    except Exception as e:
        print(f"⚠ Follow-up resolution failed ({e}), using original query")
        return query


# ─── Shared history writer ────────────────────────────────────────────────────

async def _save_history(session_id: str, query: str, final_report: str, iterations: int):
    """Write a history entry to Redis only if Redis is available."""
    if redis_client is None:
        return
    try:
        entry = {
            "session_id":   session_id,
            "query":        query,
            "final_report": final_report,
            "iterations":   iterations,
            "timestamp":    datetime.utcnow().isoformat(),
        }
        await redis_client.lpush("research:history", json.dumps(entry))
        await redis_client.ltrim("research:history", 0, 49)
    except Exception as e:
        print(f"⚠ History save failed: {e}")


# ─── Shared SSE event generator ───────────────────────────────────────────────

async def _research_event_generator(request: QueryRequest, session_id: str):
    from agents.intent import classify_intent
    from agents.chat   import chat

    try:
        pre_resolved = await _resolve_query(request.query, request.history)

        if request.mode in ("chat", "research"):
            intent = request.mode
            print(f"🎯 Mode forced: {intent.upper()}")
        else:
            intent = await classify_intent(pre_resolved)
            print(f"🧠 Intent classified: {intent.upper()} — '{pre_resolved[:60]}'")

        yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'intent': intent})}\n\n"

        # ── Chat branch ────────────────────────────────────────────────────
        if intent == "chat":
            reply = await chat(pre_resolved, history=request.history)
            event = {
                "type":         "node_complete",
                "node":         "summarize",
                "final_report": reply,
                "session_id":   session_id,
                "iteration":    0,
                "approved":     True,
            }
            yield f"data: {json.dumps(event)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'session_id': session_id})}\n\n"
            return

        # ── Research branch ────────────────────────────────────────────────
        resolved_query = pre_resolved
        if resolved_query != request.query:
            print(f"🔗 Query rewritten: '{request.query}' → '{resolved_query}'")

        config = {"configurable": {"thread_id": session_id}}
        initial_state = {
            "query":         resolved_query,
            "research":      "",
            "critique":      "",
            "approved":      False,
            "final_report":  "",
            "messages":      [],
            "iteration":     0,
            "model_outputs": [],
        }

        async for chunk in graph.astream(initial_state, config, stream_mode="updates"):
            for node_name, update in chunk.items():
                event: dict = {
                    "type":      "node_complete",
                    "node":      node_name,
                    "iteration": update.get("iteration", 0),
                    "approved":  update.get("approved", False),
                }
                if node_name == "critique":
                    event["critique"] = update.get("critique", "")
                if node_name == "research":
                    event["model_count"] = len(update.get("model_outputs", []))
                if node_name == "summarize":
                    final_report          = update.get("final_report", "")
                    event["final_report"] = final_report
                    event["session_id"]   = session_id
                    await _save_history(
                        session_id, resolved_query,
                        final_report, update.get("iteration", 0)
                    )
                yield f"data: {json.dumps(event)}\n\n"

        yield f"data: {json.dumps({'type': 'done', 'session_id': session_id})}\n\n"

    except Exception as e:
        print(f"❌ Stream error: {e}")
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"


# ─── Streaming endpoint (primary) ────────────────────────────────────────────

@app.post("/research/stream")
async def stream_research(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    session_id = str(uuid.uuid4())
    return StreamingResponse(
        _research_event_generator(request, session_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":        "keep-alive",
        },
    )


# ─── Dedicated chat endpoint ──────────────────────────────────────────────────

@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    from agents.chat import chat
    reply = await chat(request.query, history=request.history)
    return {"reply": reply}


# ─── Non-streaming research fallback ─────────────────────────────────────────

@app.post("/research", response_model=ResearchResponse)
async def run_research(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    session_id    = str(uuid.uuid4())
    config        = {"configurable": {"thread_id": session_id}}
    resolved      = await _resolve_query(request.query, request.history)
    initial_state = {
        "query":         resolved,
        "research":      "",
        "critique":      "",
        "approved":      False,
        "final_report":  "",
        "messages":      [],
        "iteration":     0,
        "model_outputs": [],
    }
    result = await graph.ainvoke(initial_state, config)
    await _save_history(
        session_id, resolved,
        result.get("final_report", ""),
        result.get("iteration", 0)
    )
    return ResearchResponse(
        session_id=session_id,
        final_report=result.get("final_report", ""),
        messages=result.get("messages", []),
        iterations=result.get("iteration", 0),
    )


# ─── History ──────────────────────────────────────────────────────────────────

@app.get("/history")
async def get_history(limit: int = 15):
    if redis_client is None:
        return []
    try:
        entries = await redis_client.lrange("research:history", 0, limit - 1)
        return [json.loads(e) for e in entries]
    except Exception:
        return []

@app.delete("/history")
async def clear_history():
    if redis_client is not None:
        try:
            await redis_client.delete("research:history")
        except Exception:
            pass
    return {"message": "History cleared"}


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    redis_ok = False
    if redis_client is not None:
        try:
            await redis_client.ping()
            redis_ok = True
        except Exception:
            pass
    return {
        "status": "ok",
        "redis":  redis_ok,
        "graph":  graph is not None,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)