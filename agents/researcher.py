"""
Researcher agent — Strict 3 models parallel with smart fallback.

Fixes applied:
  • _active_models() now includes Google Gemini models when GOOGLE_API_KEY is set
    (previously listed in /health but never actually used in the pipeline)
  • research() now returns "models_succeeded" and "models_failed" lists so
    server.py can emit accurate SSE model tracking (not a slice guess)
  • Circuit breaker integration via protected_llm_call (graceful if pybreaker missing)

FIX #6 (hang fix — ROOT CAUSE):
  • asyncio.wait_for(..., timeout=call_timeout) added around every llm.ainvoke()
    and protected_llm_call() call in _invoke_with_retry().
    Previously, if a Groq/Google/Ollama API connection was established but the
    server stopped sending data (silent TCP hang), ainvoke() would block forever.
    With max_retries=4 and the first attempt never returning the pipeline stalled
    for hours. Now each call is hard-capped at 45 s (synthesis: 60 s).
  • asyncio.TimeoutError is caught separately: retried up to max_retries times
    with a short fixed delay, then raised so the caller can try a fallback model.
  • fetch_web_context() wrapped with a 15 s asyncio.wait_for so a slow Tavily
    response cannot delay the whole research step.
"""

import asyncio
import os
import time
from typing import List, Tuple, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

# ── Circuit breaker import (graceful if pybreaker not installed) ───────────────
try:
    from circuit_breakers import protected_llm_call, get_breaker
    import pybreaker
    _CB_AVAILABLE = True
except ImportError:
    _CB_AVAILABLE = False
    print("⚠ pybreaker not installed — circuit breakers disabled")

OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

GROQ_PRIMARY_MODELS = [
    "llama-3.1-8b-instant",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
]

GROQ_EXTENDED_MODELS = []

GROQ_FALLBACK_MODELS = [
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]

SYNTHESIS_MODELS = [
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
]

_MAX_OUTPUT_CHARS     = 2200
_MAX_CONCURRENT_CALLS = 3
_TPD_BLOCK_TTL        = 3600 * 6

# FIX #6: per-call hard timeouts (seconds)
_LLM_CALL_TIMEOUT      = 45.0   # research / critique calls
_SYNTHESIS_TIMEOUT     = 60.0   # synthesis step gets a little more room
_WEB_FETCH_TIMEOUT     = 15.0   # Tavily web-context fetch

_ollama_available: Optional[bool] = None
_semaphore   = asyncio.Semaphore(_MAX_CONCURRENT_CALLS)
_blocked_models: set = set()


# ── Redis client ──────────────────────────────────────────────────────────────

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
    if _CB_AVAILABLE:
        try:
            breaker = get_breaker(model)
            if breaker.current_state == pybreaker.STATE_OPEN:
                return True
        except Exception:
            pass
    r = _get_redis()
    if r:
        try:
            return r.exists(f"blocked_model:{model}") == 1
        except Exception:
            pass
    return model in _blocked_models


def _block_model(model: str, ttl: int = _TPD_BLOCK_TTL) -> None:
    _blocked_models.add(model)
    r = _get_redis()
    if r:
        try:
            r.setex(f"blocked_model:{model}", ttl, "1")
            print(f"🔒 {model} blocked in Redis for {ttl // 3600}h")
            return
        except Exception as e:
            print(f"⚠ Could not persist block to Redis: {e}")
    print(f"🔒 {model} blocked in-memory only (Redis unavailable)")


# ── Ollama Health Check ───────────────────────────────────────────────────────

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
            data      = r.json()
            available = [m.get("name", "") for m in data.get("models", [])]
            base      = OLLAMA_MODEL.split(":")[0]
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


# ── LLM Factory ───────────────────────────────────────────────────────────────

def _make_llm(provider: str, model: str, temperature: float = 0.7):
    if provider == "groq":
        return ChatGroq(model=model, temperature=temperature)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)
    if provider == "ollama":
        return ChatOllama(model=model, temperature=temperature, base_url=OLLAMA_HOST)
    raise ValueError(f"Unknown provider: {provider}")


# ── Retry Helper ──────────────────────────────────────────────────────────────

async def _invoke_with_retry(
    llm,
    messages,
    model_name: str = "unknown",
    max_retries: int = 4,
    base_delay: float = 3.0,
    call_timeout: float = _LLM_CALL_TIMEOUT,   # FIX #6: hard per-call cap
):
    """
    Invoke an LLM with retry + exponential backoff for rate limits.

    FIX #6: Every ainvoke() / protected_llm_call() is now wrapped in
    asyncio.wait_for(timeout=call_timeout).  A silent TCP hang (connection
    established, server stops sending) previously caused the pipeline to
    block indefinitely.  TimeoutError is retried up to max_retries times;
    the last timeout propagates so the caller can choose a fallback model.
    """
    for attempt in range(max_retries):
        try:
            async with _semaphore:
                # FIX #6: hard timeout around the actual network call
                if _CB_AVAILABLE:
                    return await asyncio.wait_for(
                        protected_llm_call(llm, messages, model_name=model_name),
                        timeout=call_timeout,
                    )
                else:
                    return await asyncio.wait_for(
                        llm.ainvoke(messages),
                        timeout=call_timeout,
                    )

        except asyncio.TimeoutError:
            # FIX #6: treat timeout as a retriable transient error
            print(
                f"⏱ {model_name} timed out after {call_timeout:.0f}s "
                f"(attempt {attempt + 1}/{max_retries})"
            )
            if attempt < max_retries - 1:
                await asyncio.sleep(2.0)   # brief pause before retry
                continue
            raise RuntimeError(
                f"{model_name} timed out on all {max_retries} attempts"
            )

        except Exception as e:
            err_str = str(e).lower()

            if _CB_AVAILABLE and "circuit breaker open" in err_str:
                print(f"⚡ {model_name} circuit open — aborting retries")
                raise

            if any(x in err_str for x in ["429", "rate_limit", "quota", "tokens per day", "tpd"]):
                if attempt < max_retries - 1:
                    wait = base_delay * (2 ** attempt)
                    print(f"⏳ Rate limit on {model_name} — retrying in {wait:.1f}s (attempt {attempt + 1})")
                    await asyncio.sleep(wait)
                    continue
            print(f"❌ {model_name} failed: {e}")
            raise

    raise RuntimeError(f"All retries exhausted for {model_name}")


# ── Active Models ─────────────────────────────────────────────────────────────

async def _active_models() -> List[Tuple[str, str]]:
    """
    FIX #2: Now includes Google Gemini models when GOOGLE_API_KEY is set.
    Previously they appeared in /health but were never added to the pool.
    """
    models: List[Tuple[str, str]] = []
    ollama_ok  = await _check_ollama()
    google_ok  = bool(os.getenv("GOOGLE_API_KEY"))

    # Reserve one slot for Google/Ollama if either is available
    groq_slots = 2 if (ollama_ok or google_ok) else 3

    for m in GROQ_PRIMARY_MODELS:
        if len(models) >= groq_slots:
            break
        if not _is_model_blocked(m):
            models.append(("groq", m))

    # Add Google model if available
    if google_ok and not _is_model_blocked("gemini-1.5-flash"):
        models.append(("google", "gemini-1.5-flash"))

    # Add Ollama model if available (Google takes priority if both present)
    if ollama_ok and not google_ok:
        models.append(("ollama", OLLAMA_MODEL))

    print(f"🤖 Running {len(models)} models in parallel: {[m for _, m in models]}")
    return models


# ── Research with Fallback ────────────────────────────────────────────────────

async def _get_research_from_model(
    provider: str, model_name: str, query: str,
    web_context: str = "", critique: str = "", memory_context: str = "",
) -> str:
    try:
        llm  = _make_llm(provider, model_name, temperature=0.7)
        msgs = [
            SystemMessage(content=(
                "You are an expert researcher. Provide detailed, accurate, "
                "well-organised findings with clear ## sections."
            )),
            HumanMessage(content=(
                f"Research this topic thoroughly: {query}\n\n"
                f"Conversation Context:\n{memory_context or 'None'}\n\n"
                f"Web Search Results:\n{web_context or 'None'}\n\n"
                f"Critique to address:\n"
                f"{critique if critique and critique.strip().upper() != 'APPROVED' else 'None'}"
            )),
        ]
        response = await _invoke_with_retry(llm, msgs, model_name=model_name)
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_memory_context(history: list, max_turns: int = 4) -> str:
    if not history:
        return ""
    recent = history[-(max_turns * 2):]
    lines  = []
    for turn in recent:
        role    = turn.get("role", "")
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
        # FIX #6: hard timeout so a slow Tavily response cannot stall research
        results = await asyncio.wait_for(
            asyncio.to_thread(tool.invoke, {"query": query}),
            timeout=_WEB_FETCH_TIMEOUT,
        )
        items = results if isinstance(results, list) else results.get("results", [])
        parts = [
            f"**{r.get('title', '')}**\n{r.get('content', '')[:400]}\nSource: {r.get('url', '')}"
            for r in items
        ]
        print(f"🌐 Tavily: {len(items)} web results fetched")
        return "\n\n---\n\n".join(parts)
    except asyncio.TimeoutError:
        print(f"⚠ Tavily timed out after {_WEB_FETCH_TIMEOUT:.0f}s — continuing without web context")
        return ""
    except Exception as e:
        print(f"⚠ Tavily failed: {e}")
        return ""


# ── Main Research Function ────────────────────────────────────────────────────

async def research(state: dict) -> dict:
    query             = state["query"]
    iteration         = state.get("iteration", 0)
    previous_critique = state.get("critique", "")
    history           = state.get("history", [])

    print(f"🔍 Research iteration {iteration} for: {query}")

    memory_context = _build_memory_context(history)
    if memory_context:
        print("🧠 Memory context injected")

    web_context, active_models = await asyncio.gather(
        fetch_web_context(query), _active_models()
    )

    ollama_in_pool  = any(p == "ollama"  for p, _ in active_models)
    google_in_pool  = any(p == "google"  for p, _ in active_models)

    tasks = [
        _get_research_from_model(p, m, query, web_context, previous_critique, memory_context)
        for p, m in active_models
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    valid_results: List[str] = []
    # FIX #5: track which models actually succeeded / failed
    models_succeeded: List[str] = []
    models_failed:    List[str] = []

    for i, result in enumerate(results):
        p, m = active_models[i]
        label = f"{p}/{m}"
        if isinstance(result, Exception):
            print(f"⚠ Model {label} failed: {result}")
            models_failed.append(label)
        else:
            valid_results.append(result)
            models_succeeded.append(label)
            print(f"✓ Model {label} succeeded")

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
                models_succeeded.append(f"groq/{fm}")
                break
            except Exception:
                models_failed.append(f"groq/{fm}")
                continue

    # ── Synthesis ─────────────────────────────────────────────────────────────
    truncated = _truncate_outputs(valid_results)
    combined  = "\n\n".join(truncated)

    synthesis_prompt = (
        f'Synthesise the research outputs below into one high-quality, coherent, '
        f'comprehensive final report.\nRemove duplicates. Use clear markdown ## sections.\n'
        f'Directly answer the user\'s query: "{query}"\n\n'
        f"Conversation Context:\n{memory_context or 'None'}\n\n"
        f"Critic Feedback:\n"
        f"{previous_critique if previous_critique and previous_critique.strip().upper() != 'APPROVED' else 'None'}\n\n"
        f"Raw Model Outputs:\n{combined}\n\nFinal Synthesised Research:"
    )

    final_research = None

    if ollama_in_pool:
        try:
            ollama_llm = _make_llm("ollama", OLLAMA_MODEL, temperature=0.3)
            resp = await _invoke_with_retry(
                ollama_llm,
                [HumanMessage(content=synthesis_prompt)],
                model_name=f"ollama/{OLLAMA_MODEL}",
                call_timeout=_SYNTHESIS_TIMEOUT,   # FIX #6: longer cap for synthesis
            )
            final_research = resp.content
            print(f"✅ Synthesis complete via ollama/{OLLAMA_MODEL}")
        except Exception as e:
            print(f"⚠ Ollama synthesis failed ({type(e).__name__}: {e}) — falling back to Groq")
            reset_ollama_cache()

    if not final_research and google_in_pool:
        try:
            google_llm = _make_llm("google", "gemini-1.5-flash", temperature=0.3)
            resp = await _invoke_with_retry(
                google_llm,
                [HumanMessage(content=synthesis_prompt)],
                model_name="google/gemini-1.5-flash",
                call_timeout=_SYNTHESIS_TIMEOUT,   # FIX #6
            )
            final_research = resp.content
            print("✅ Synthesis complete via google/gemini-1.5-flash")
        except Exception as e:
            print(f"⚠ Google synthesis failed: {e}")

    if not final_research:
        available = [m for m in SYNTHESIS_MODELS if not _is_model_blocked(m)]
        print(f"🔄 Groq synthesis fallback — candidates: {available}")
        for model_name in SYNTHESIS_MODELS:
            if _is_model_blocked(model_name):
                continue
            try:
                llm  = ChatGroq(model=model_name, temperature=0.3)
                resp = await _invoke_with_retry(
                    llm,
                    [HumanMessage(content=synthesis_prompt)],
                    model_name=model_name,
                    call_timeout=_SYNTHESIS_TIMEOUT,   # FIX #6
                )
                final_research = resp.content
                print(f"✅ Synthesis complete via groq/{model_name}")
                break
            except Exception as e:
                print(f"⚠ Synthesis {model_name} failed: {e}")

    if not final_research and valid_results:
        final_research = valid_results[0]

    print(f"✅ Research iteration {iteration} complete ({len(valid_results)} models succeeded)")

    return {
        "research":          final_research,
        "model_outputs":     valid_results,
        # FIX #5: expose accurate succeeded/failed lists for server.py SSE
        "models_succeeded":  models_succeeded,
        "models_failed":     models_failed,
        "messages":          state.get("messages", []) + [
            {"role": "researcher", "content": final_research}
        ],
    }