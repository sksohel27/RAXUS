"""
Researcher agent — Strict 3 models parallel with smart fallback
Fully compatible with server.py
"""

import asyncio
import os
import time
from typing import List, Tuple, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ── Keep all original variable names for compatibility with server.py ───────

GROQ_PRIMARY_MODELS = [
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
]

GROQ_EXTENDED_MODELS = []   # Empty - we are not using extra models

# Deduplicated fallback list — no overlap with primary to avoid double-spending quota
GROQ_FALLBACK_MODELS = [
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",   # kept as last resort if primary slot fails
]

# 70b model intentionally excluded — it burns the most TPD tokens and is the
# first to hit daily limits. Synthesis uses smaller, cheaper models only.
SYNTHESIS_MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
]

_MAX_OUTPUT_CHARS = 2200
_MAX_CONCURRENT_CALLS = 3
_TPD_BLOCK_TTL = 3600 * 6   # Block TPD-exhausted models for 6 hours

_ollama_available: Optional[bool] = None
_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_CALLS)
_blocked_models: set = set()   # In-memory fallback if Redis unavailable

# ── Redis client (shared with server.py) ─────────────────────────────────────

_redis_client = None

def _get_redis():
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    try:
        import redis
        url = os.getenv("REDIS_URL", "redis://localhost:6379")
        _redis_client = redis.from_url(url, decode_responses=True)
        _redis_client.ping()
        return _redis_client
    except Exception as e:
        print(f"⚠ Redis unavailable for block tracking: {e}")
        return None


def _is_model_blocked(model: str) -> bool:
    """Check Redis first, fall back to in-memory set."""
    r = _get_redis()
    if r:
        try:
            return r.exists(f"blocked_model:{model}") == 1
        except Exception:
            pass
    return model in _blocked_models


def _block_model(model: str, ttl: int = _TPD_BLOCK_TTL) -> None:
    """Persist block in Redis with TTL so it survives restarts."""
    _blocked_models.add(model)
    r = _get_redis()
    if r:
        try:
            r.setex(f"blocked_model:{model}", ttl, "1")
            print(f"🔒 {model} blocked in Redis for {ttl//3600}h")
            return
        except Exception as e:
            print(f"⚠ Could not persist block to Redis: {e}")
    print(f"🔒 {model} blocked in-memory only (Redis unavailable)")


# ── Ollama Health Check ──────────────────────────────────────────────────────

async def _check_ollama() -> bool:
    global _ollama_available
    if _ollama_available is not None:
        return _ollama_available

    try:
        import httpx
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_HOST}/api/tags")
            if r.status_code != 200:
                _ollama_available = False
                return False

            data = r.json()
            available = [m.get("name", "") for m in data.get("models", [])]
            base = OLLAMA_MODEL.split(":")[0]
            if any(base in name or OLLAMA_MODEL in name for name in available):
                _ollama_available = True
                print(f"✅ Ollama reachable — model: {OLLAMA_MODEL}")
                return True
    except Exception as e:
        print(f"⚠ Ollama not reachable: {e}")

    _ollama_available = False
    return False


def reset_ollama_cache() -> None:
    global _ollama_available
    _ollama_available = None


# ── LLM Factory ──────────────────────────────────────────────────────────────

def _make_llm(provider: str, model: str, temperature: float = 0.7):
    if provider == "groq":
        return ChatGroq(model=model, temperature=temperature)
    if provider == "ollama":
        return ChatOllama(model=model, temperature=temperature, base_url=OLLAMA_HOST)
    raise ValueError(f"Unknown provider: {provider}")


# ── Retry Helper ─────────────────────────────────────────────────────────────

async def _invoke_with_retry(llm, messages, max_retries: int = 4, base_delay: float = 3.0):
    for attempt in range(max_retries):
        try:
            async with _semaphore:
                return await llm.ainvoke(messages)
        except Exception as e:
            err_str = str(e).lower()
            if any(x in err_str for x in ["429", "rate_limit", "quota", "tokens per day", "tpd"]):
                if attempt < max_retries - 1:
                    wait = base_delay * (2 ** attempt)
                    print(f"⏳ Rate limit — retrying in {wait:.1f}s (attempt {attempt+1})")
                    await asyncio.sleep(wait)
                    continue
            print(f"❌ Model failed: {e}")
            raise
    raise RuntimeError("All retries exhausted")


# ── Active Models — hard cap at 3 total (Groq + Ollama combined) ─────────────

async def _active_models() -> List[Tuple[str, str]]:
    models: List[Tuple[str, str]] = []

    ollama_ok = await _check_ollama()

    # Reserve 1 slot for Ollama if available, so Groq gets max 2 slots
    groq_slots = 2 if ollama_ok else 3

    for m in GROQ_PRIMARY_MODELS:
        if len(models) >= groq_slots:
            break
        if not _is_model_blocked(m):
            models.append(("groq", m))

    if ollama_ok:
        models.append(("ollama", OLLAMA_MODEL))

    print(f"🤖 Running {len(models)} models in parallel: {[m for _, m in models]}")
    return models


# ── Research with Fallback ───────────────────────────────────────────────────

async def _get_research_from_model(
    provider: str, model_name: str, query: str,
    web_context: str = "", critique: str = "", memory_context: str = ""
) -> str:
    try:
        llm = _make_llm(provider, model_name, temperature=0.7)

        msgs = [
            SystemMessage(content="You are an expert researcher. Provide detailed, accurate, well-organised findings with clear ## sections."),
            HumanMessage(content=f"""Research this topic thoroughly: {query}

Conversation Context:
{memory_context if memory_context else "None"}

Web Search Results:
{web_context if web_context else "None"}

Critique to address:
{critique if critique and critique.strip().upper() != "APPROVED" else "None"}
""")
        ]

        response = await _invoke_with_retry(llm, msgs)
        return f"--- From {provider}/{model_name} ---\n{response.content}\n"

    except Exception as e:
        err_lower = str(e).lower()
        if any(x in err_lower for x in ["429", "rate_limit", "quota", "tokens per day", "tpd"]):
            print(f"⚠ {model_name} hit daily limit → blocking")
            _block_model(model_name)

            for fallback in GROQ_FALLBACK_MODELS:
                if _is_model_blocked(fallback) or fallback == model_name:
                    continue
                print(f"🔄 Trying fallback: {fallback}")
                try:
                    return await _get_research_from_model(
                        "groq", fallback, query, web_context, critique, memory_context
                    )
                except Exception:
                    continue
        raise


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_memory_context(history: list, max_turns: int = 4) -> str:
    if not history:
        return ""
    recent = history[-(max_turns * 2):]
    lines = []
    for turn in recent:
        role = turn.get("role", "")
        content = turn.get("content", "")[:280]
        if role == "user":
            lines.append(f"User: {content}")
        elif role in ("assistant", "researcher"):
            lines.append(f"Assistant: {content}...")
    return "\n".join(lines)


def _truncate_outputs(outputs: List[str]) -> List[str]:
    return [
        out[:_MAX_OUTPUT_CHARS] + "\n...[truncated]" if len(out) > _MAX_OUTPUT_CHARS else out
        for out in outputs
    ]


async def fetch_web_context(query: str) -> str:
    if not os.getenv("TAVILY_API_KEY"):
        return ""
    try:
        from langchain_tavily import TavilySearch
        tool = TavilySearch(max_results=4)
        results = await asyncio.to_thread(tool.invoke, {"query": query})
        items = results if isinstance(results, list) else results.get("results", [])
        parts = [
            f"**{r.get('title','')}**\n{r.get('content','')[:400]}\nSource: {r.get('url','')}"
            for r in items
        ]
        print(f"🌐 Tavily: {len(items)} web results fetched")
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        print(f"⚠ Tavily failed: {e}")
        return ""


# ── Main Research Function ───────────────────────────────────────────────────

async def research(state: dict) -> dict:
    query = state["query"]
    iteration = state.get("iteration", 0)
    previous_critique = state.get("critique", "")
    history = state.get("history", [])

    print(f"🔍 Research iteration {iteration} for: {query}")

    memory_context = _build_memory_context(history)
    if memory_context:
        print(f"🧠 Memory context injected")

    web_context, active_models = await asyncio.gather(
        fetch_web_context(query), _active_models()
    )

    tasks = [
        _get_research_from_model(p, m, query, web_context, previous_critique, memory_context)
        for p, m in active_models
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    valid_results: List[str] = []
    for i, result in enumerate(results):
        p, m = active_models[i]
        if isinstance(result, Exception):
            print(f"⚠ Model {p}/{m} failed: {result}")
        else:
            valid_results.append(result)
            print(f"✓ Model {p}/{m} succeeded")

    if len(valid_results) < 2:
        print("⚠ Forcing extra fallback...")
        for fm in GROQ_FALLBACK_MODELS:
            if _is_model_blocked(fm):
                continue
            try:
                res = await _get_research_from_model(
                    "groq", fm, query, web_context, previous_critique, memory_context
                )
                valid_results.append(res)
                break
            except Exception:
                continue

    # Synthesis
    truncated = _truncate_outputs(valid_results)
    combined = "\n\n".join(truncated)

    synthesis_prompt = f"""Synthesise the research outputs below into one high-quality, coherent, comprehensive final report.
Remove duplicates. Use clear markdown ## sections.
Directly answer the user's query: "{query}"

Conversation Context:
{memory_context if memory_context else "None"}

Critic Feedback:
{previous_critique if previous_critique and previous_critique.strip().upper() != "APPROVED" else "None"}

Raw Model Outputs:
{combined}

Final Synthesised Research:"""

    final_research = None

    if _ollama_available:
        try:
            ollama_llm = _make_llm("ollama", OLLAMA_MODEL, temperature=0.3)
            resp = await _invoke_with_retry(ollama_llm, [HumanMessage(content=synthesis_prompt)])
            final_research = resp.content
            print(f"✅ Synthesis complete via ollama/{OLLAMA_MODEL}")
        except Exception as e:
            print(f"⚠ Ollama synthesis failed ({type(e).__name__}: {e}) — falling back to Groq")
            reset_ollama_cache()  # Force re-check on next request

    if not final_research:
        available = [m for m in SYNTHESIS_MODELS if not _is_model_blocked(m)]
        print(f"🔄 Groq synthesis fallback — candidates: {available}")
        for model_name in SYNTHESIS_MODELS:
            if _is_model_blocked(model_name):
                continue
            try:
                llm = ChatGroq(model=model_name, temperature=0.3)
                resp = await _invoke_with_retry(llm, [HumanMessage(content=synthesis_prompt)])
                final_research = resp.content
                print(f"✅ Synthesis complete via groq/{model_name}")
                break
            except Exception as e:
                print(f"⚠ Synthesis {model_name} failed: {e}")

    if not final_research and valid_results:
        final_research = valid_results[0]

    print(f"✅ Research iteration {iteration} complete ({len(valid_results)} models succeeded)")

    return {
        "research": final_research,
        "model_outputs": valid_results,
        "messages": state.get("messages", []) + [{"role": "researcher", "content": final_research}]
    }