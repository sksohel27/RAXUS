"""
Researcher agent — Groq models + optional local Ollama, all in parallel.

Model lineup:
  • groq/llama-3.1-8b-instant    — fast, low-latency first pass
  • groq/llama-3.3-70b-versatile — high-quality, more capable pass
  • ollama/<OLLAMA_MODEL>         — local model (added when reachable)

Ollama is checked once at startup; the result is cached for the process lifetime.
To use Ollama, make sure it is running on your PC with:
    OLLAMA_HOST=0.0.0.0 ollama serve
and that docker-compose.yml has:
    extra_hosts:
      - "host.docker.internal:host-gateway"

Fix (1): critique is now forwarded to every individual research model so each
         model addresses the critic's specific gaps directly, not just the
         synthesizer. Previously models researched blind on revision iterations.

Fix (2): synthesis now uses llama-3.3-70b-versatile instead of the 8b model,
         so the stronger model both researches AND combines results.
"""
import asyncio, os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ── Groq model pool ───────────────────────────────────────────────────────────
GROQ_MODELS = [
    "llama-3.1-8b-instant",    # fast & cheap   — always runs first
    "llama-3.3-70b-versatile", # more capable   — great synthesis quality
]

# FIX (2): use the stronger model for synthesis so it can properly
# combine and improve upon 70b-quality research outputs.
SYNTHESIS_MODEL = "llama-3.3-70b-versatile"

# None = not yet checked, True/False = cached after first attempt
_ollama_available: bool | None = None


# ── Ollama health check ───────────────────────────────────────────────────────

async def _check_ollama() -> bool:
    """
    Ping Ollama once and cache the result for the process lifetime.
    Returns True only if Ollama is reachable AND the configured model is pulled.
    """
    global _ollama_available
    if _ollama_available is not None:
        return _ollama_available

    try:
        import httpx
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{OLLAMA_HOST}/api/tags")
            if r.status_code != 200:
                _ollama_available = False
                print(f"⚠ Ollama responded {r.status_code} — skipping")
                return False

            data        = r.json()
            model_names = [m.get("name", "") for m in data.get("models", [])]
            # Normalise — Ollama tags may include ":latest" suffix
            normalised  = [n.split(":")[0] for n in model_names]
            model_base  = OLLAMA_MODEL.split(":")[0]

            if model_base not in normalised and OLLAMA_MODEL not in model_names:
                _ollama_available = False
                print(
                    f"⚠ Ollama is running but '{OLLAMA_MODEL}' is not pulled.\n"
                    f"  Available: {model_names or 'none'}\n"
                    f"  Fix:  ollama pull {OLLAMA_MODEL}"
                )
                return False

            _ollama_available = True
            print(f"✅ Ollama reachable at {OLLAMA_HOST} — model: {OLLAMA_MODEL}")
            return True

    except Exception as e:
        _ollama_available = False
        print(f"⚠ Ollama not reachable at {OLLAMA_HOST} — Groq-only mode ({e})")
        return False


def reset_ollama_cache() -> None:
    """Reset the Ollama availability cache (useful in tests)."""
    global _ollama_available
    _ollama_available = None


# ── LLM factory ───────────────────────────────────────────────────────────────

def _make_llm(provider: str, model: str, temperature: float = 0.7):
    if provider == "groq":
        return ChatGroq(model=model, temperature=temperature)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature, base_url=OLLAMA_HOST)
    raise ValueError(f"Unknown provider: {provider}")


# ── Retry helper ──────────────────────────────────────────────────────────────

async def _invoke_with_retry(llm, messages, max_retries: int = 3, base_delay: float = 2.0):
    """Exponential-backoff retry on 429 / rate-limit errors."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            return await llm.ainvoke(messages)
        except Exception as e:
            last_exc = e
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                if attempt < max_retries - 1:
                    wait = base_delay * (2 ** attempt)
                    print(f"⏳ Rate limit — retrying in {wait:.1f}s "
                          f"(attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(wait)
                else:
                    raise
            else:
                raise
    # This line is now reachable only if max_retries == 0 (shouldn't happen in practice)
    raise last_exc or RuntimeError("All retry attempts exhausted")


# ── Optional web context via Tavily ──────────────────────────────────────────

async def fetch_web_context(query: str) -> str:
    if not os.getenv("TAVILY_API_KEY"):
        return ""
    try:
        from langchain_tavily import TavilySearch
        tool    = TavilySearch(max_results=4)
        results = await asyncio.to_thread(tool.invoke, {"query": query})
        items   = results if isinstance(results, list) else results.get("results", [])
        parts   = [
            f"**{r.get('title','')}**\n{r.get('content','')[:350]}\nSource: {r.get('url','')}"
            for r in items
        ]
        print(f"🌐 Tavily: {len(items)} web results fetched")
        return "\n\n---\n\n".join(parts)
    except Exception as e:
        print(f"⚠ Tavily search failed: {e}")
        return ""


# ── Build the active model list for this request ─────────────────────────────

async def _active_models() -> list[tuple[str, str]]:
    """
    Returns [(provider, model_name), ...] for every reachable model.
    Groq models are always included; Ollama is appended when healthy.
    """
    models: list[tuple[str, str]] = [("groq", m) for m in GROQ_MODELS]
    if await _check_ollama():
        models.append(("ollama", OLLAMA_MODEL))
    return models


# ── Single-model research pass ────────────────────────────────────────────────

async def _get_research_from_model(
    provider: str,
    model_name: str,
    query: str,
    web_context: str = "",
    critique: str = "",          # FIX (1): added — forwarded from research()
) -> str:
    """
    Run one model's research pass.

    FIX (1): `critique` is now included in every model's prompt on revision
    iterations. Previously only the synthesizer saw the critic's feedback,
    meaning the raw model outputs still had the same gaps. Now each model
    directly addresses what the critic flagged before the synthesizer combines
    them.
    """
    llm = _make_llm(provider, model_name, temperature=0.7)

    context_block = (
        f"\n\n## Live Web Search Results\n{web_context}" if web_context else ""
    )

    # Only inject the critique block on revision iterations (non-empty, not APPROVED)
    revision_block = ""
    if critique and critique.strip().upper() != "APPROVED":
        revision_block = (
            f"\n\n## Critic's Specific Feedback — You MUST address ALL of these gaps:\n"
            f"{critique}"
        )

    msgs = [
        SystemMessage(content=(
            "You are an expert researcher. Provide detailed, accurate, "
            "and well-organised research findings with clear sections."
        )),
        HumanMessage(content=(
            f"Research this topic thoroughly: {query}"
            f"{context_block}"
            f"{revision_block}"
        )),
    ]
    response = await _invoke_with_retry(llm, msgs)
    return f"--- From {provider}/{model_name} ---\n{response.content}\n"


# ── Main research node ────────────────────────────────────────────────────────

async def research(state: dict) -> dict:
    query             = state["query"]
    iteration         = state.get("iteration", 0)
    previous_critique = state.get("critique", "")

    print(f"🔍 Research iteration {iteration} for: {query}")

    # Fetch web context and build model list concurrently
    web_context, active_models = await asyncio.gather(
        fetch_web_context(query),
        _active_models(),
    )

    # FIX (1): pass previous_critique into every model so each one addresses
    # the specific gaps the critic identified, not just the synthesizer.
    tasks = [
        _get_research_from_model(p, m, query, web_context, previous_critique)
        for p, m in active_models
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    valid_results: list[str] = []
    for i, r in enumerate(results):
        provider, model = active_models[i]
        if isinstance(r, Exception):
            print(f"⚠ Model {provider}/{model} failed: {r}")
        else:
            valid_results.append(r)
            print(f"✓ Model {provider}/{model} succeeded")

    # Absolute fallback — every model failed, try once more with the fast model
    if not valid_results:
        print("⚠ All models failed — using single fallback model")
        llm  = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
        resp = await _invoke_with_retry(llm, [
            SystemMessage(content="You are an expert researcher. Provide detailed findings."),
            HumanMessage(content=f"Research this topic thoroughly: {query}"),
        ])
        valid_results = [resp.content]

    combined = "\n\n".join(valid_results)

    revision_note = ""
    if previous_critique and previous_critique.strip().upper() != "APPROVED":
        revision_note = (
            f"\n\n## Critic's Revision Request (ensure ALL gaps are addressed)\n"
            f"{previous_critique}"
        )

    # FIX (2): synthesise with the stronger 70b model so the combination step
    # matches the quality of the individual research outputs.
    synthesizer = ChatGroq(model=SYNTHESIS_MODEL, temperature=0.3)
    synthesis_prompt = (
        f"Synthesise research from {len(valid_results)} model(s) into one high-quality, "
        f"coherent, comprehensive document.\n"
        f"Remove duplicates, organise into clear ## sections, use markdown formatting.\n"
        f"{revision_note}\n\n"
        f"## Raw Model Outputs\n{combined}\n\n"
        f"## Final Synthesised Research:"
    )
    final_response = await _invoke_with_retry(
        synthesizer, [HumanMessage(content=synthesis_prompt)]
    )
    final_research = final_response.content

    print(f"✅ Research iteration {iteration} complete "
          f"({len(valid_results)}/{len(active_models)} models succeeded)")

    return {
        "research":      final_research,
        "model_outputs": valid_results,
        "messages":      state.get("messages", []) + [
            {"role": "researcher", "content": final_research}
        ],
    }