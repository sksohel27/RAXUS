# RAXUS — Fault-Tolerant Distributed Multi-Agent Research Engine

> A production-grade distributed backend system built with FastAPI, LangGraph, Celery, and RabbitMQ.
> Features parallel async LLM orchestration, Redis-backed circuit breakers, a durable AMQP message bus,
> iterative critique loops, and SSE-streamed results — all designed around graceful degradation under failure.

---

## What It Does

You submit a query. RAXUS dispatches **3 LLM workers in parallel**, synthesises their outputs, runs them through an **autonomous critic agent** (up to 3 revision loops), and delivers a **structured markdown report** — streamed live to the browser via SSE. A 5-tier intent classifier routes casual queries to a lightweight chat agent without triggering the full pipeline.

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│ Intent          │  5-tier decision tree (keyword rules → LLM fallback)
│ Classifier      │  chat / research / follow-up
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────────────────────────┐
│ UnifiedMemory   │◄────►│ Redis (persistent, 24h TTL per       │
│                 │      │ session) + in-process sliding window │
│                 │      │ (20-turn fallback)                   │
└────────┬────────┘      └──────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│                    LangGraph Workflow (StateGraph)            │
│                                                              │
│  ┌────────────┐    ┌────────────┐    ┌──────────────────┐   │
│  │ Researcher │───►│  Critic    │───►│  Summarizer      │   │
│  │            │    │            │    │                  │   │
│  │ 3 models   │    │ 5-criteria │    │ Structured       │   │
│  │ in parallel│    │ evaluator  │    │ final report     │   │
│  │ + Tavily   │◄───│ ≤3 loops   │    │ max_tokens=6000  │   │
│  └────────────┘    └────────────┘    └──────────────────┘   │
│        │                                                     │
│  Celery Workers (Redis broker)                               │
│  RabbitMQ AMQP (durable queues, correlation-ID routing)      │
└──────────────────────────────────────────────────────────────┘
         │
         ▼
    FastAPI SSE Stream → Browser
```

---

## Key Engineering Decisions

### 1. Decoupled Inter-Agent Communication via RabbitMQ AMQP

Each agent (Research, Critique, Summarize) runs as an independent Celery worker. Communication uses RabbitMQ AMQP with:

- **Durable queues** (`raxus.research`, `raxus.critique`, `raxus.summarize`, `raxus.results`) — messages survive broker restarts
- **Correlation-ID routing** — every dispatched task carries a UUID; results are matched back exactly to the caller via `raxus.results`
- **Graceful degradation** — if RabbitMQ is unreachable, `MessageBus.available` is `False` and the pipeline falls back to direct in-process async calls transparently

```python
# Publish side (server.py)
corr_id = await bus.publish("research", state)
result  = await bus.wait_for_result(corr_id, timeout=90)

# Consumer side (workers/agent_worker.py)
await bus.consume("research", research_handler)
```

### 2. Redis-Backed Per-Model Circuit Breakers

Circuit breakers prevent cascading failures when an LLM provider degrades. State is stored in Redis so **all Celery workers share the same breaker state** — a model tripped by worker-1 is immediately blocked for worker-2.

```
States:
  CLOSED    → normal operation, calls go through
  OPEN      → fail_max=3 failures reached, calls blocked immediately
  HALF-OPEN → probe phase after reset_timeout=60s, one call allowed
```

Each model gets its own `CircuitBreaker` with `RedisCircuitBreakerStorage`:

```python
_breakers[model_name] = pybreaker.CircuitBreaker(
    fail_max=3,
    reset_timeout=60,
    state_storage=RedisCircuitBreakerStorage(model_name),
)
# Redis keys: cb:<model>:state, cb:<model>:counter, cb:<model>:opened_at
```

Falls back to in-memory state if Redis is unavailable — the circuit breaker always functions, just without cross-worker synchronisation.

### 3. Hard Call Timeouts to Prevent Silent TCP Hangs

**Root cause of bug #6:** If a Groq/Google/Ollama connection is established but the server stops sending data mid-stream, `llm.ainvoke()` blocks indefinitely. With `max_retries=4`, the entire pipeline stalled for hours in early testing.

**Fix:** Every LLM call is wrapped in `asyncio.wait_for()` with a hard cap:

```python
return await asyncio.wait_for(
    protected_llm_call(llm, messages, model_name=model_name),
    timeout=call_timeout,   # 45s for research/critique, 60s for synthesis
)
```

`asyncio.TimeoutError` is caught separately and retried up to `max_retries` times with a 2s fixed delay before propagating to trigger a fallback model.

Tavily web-context fetches are also hard-capped at 15s so a slow search result cannot stall the research step.

### 4. Template Method Pattern for Agent Abstraction

All agents share a single execution contract via `BaseAgent` — the Template Method pattern:

```
BaseAgent.run(state)
    ├── _build_messages(state)    ← subclass defines prompt construction
    ├── _ordered_models()         ← filters blocked/rate-limited models
    ├── _invoke_with_retry(...)   ← shared retry/backoff/circuit-break logic
    └── _parse_response(...)      ← subclass defines output parsing
```

This eliminated ~75 lines of duplicated retry/fallback/circuit-check code previously spread across the Research, Critique, and Summarize agent classes.

### 5. Rate-Limit Aware Model Blocking (Redis TTL)

When any model returns a 429 / rate-limit / TPD-exhausted error:

1. Added to in-memory `_blocked_models` set immediately
2. Persisted to Redis with a **6-hour TTL** (`setex("blocked_model:<name>", 21600, "1")`) — survives server restarts, visible to all workers

`_ordered_models()` checks both the circuit breaker state and the Redis block key before including a model in the pool. Each agent has its own fallback chain:

| Agent | Primary | Fallbacks |
|-------|---------|-----------|
| Researcher | llama-3.1-8b-instant | qwen/qwen3-32b → llama-3.1-8b-instant |
| Critic | llama-3.1-8b-instant | openai/gpt-oss-20b → qwen/qwen3-32b |
| Summarizer | llama-3.3-70b-versatile | openai/gpt-oss-20b → qwen/qwen3-32b → llama-3.1-8b-instant |

### 6. Celery Broker Fast-Check

Before dispatching any Celery task, the system pings the Redis broker. Result is cached for the process lifetime:

```python
async def _celery_available() -> bool:
    r = redis.from_url(url, socket_connect_timeout=2)
    r.ping()   # fast-fail if broker down
```

If unreachable, the dispatch is skipped entirely instead of waiting for the 25s task timeout. This cut worst-case fallback overhead from **120s → ~3s**.

### 7. Parallel LLM Ensemble with Asyncio

Research is dispatched to up to 3 models simultaneously via `asyncio.gather()`:

```python
tasks = [
    _get_research_from_model("groq",   "llama-3.1-8b-instant",    query, ...),
    _get_research_from_model("groq",   "openai/gpt-oss-20b",       query, ...),
    _get_research_from_model("google", "gemini-1.5-flash",          query, ...),
]
results = await asyncio.gather(*tasks, return_exceptions=True)
```

An `asyncio.Semaphore(3)` caps concurrent provider calls. `return_exceptions=True` ensures one model's failure doesn't cancel the others. If fewer than 2 succeed, a forced fallback model is tried before synthesis.

### 8. Three-Layer Memory System

| Layer | Storage | TTL | Scope |
|-------|---------|-----|-------|
| `ConversationMemory` | In-process dict | Process lifetime | Per session |
| `RedisMemoryStore` | Redis key-value | 24 hours | Per session, persistent |
| `UnifiedMemory` | Writes both; reads Redis first | — | Unified interface |

Sessions are isolated by `session_id` (UUID generated per browser tab in `sessionStorage`). If Redis is down, the pipeline reads from the in-process store without any error surfacing to the client.

### 9. 5-Tier Intent Classifier (LLM as Last Resort)

The classifier avoids an LLM call for 80%+ of queries using a cascade of cheap checks:

| Tier | Condition | Intent | LLM? |
|------|-----------|--------|-------|
| 0 | Vague follow-up ("tell me more", "research it") | research | No |
| 1 | Greeting / chitchat (≤6 words) | chat | No |
| 2 | Deep research keyword present | research | No |
| 3 | Quick factual lookup pattern | chat | No |
| 4 | Very short query (≤5 words) | chat | No |
| 5 | Long / ambiguous | LLM decides | Yes |

---

## Production Bugs Diagnosed and Fixed

| # | Root Cause | Fix Applied |
|---|-----------|-------------|
| 1 | `asyncio.get_event_loop()` deprecated in Python 3.10+ async contexts | Replaced with `asyncio.get_running_loop()` in `_dispatch_task()` |
| 2 | Google Gemini listed in `/health` but never added to model pool | Fixed `_active_models()` to include Gemini when `GOOGLE_API_KEY` is set |
| 3 | `listener.success(breaker)` — wrong arg count for pybreaker's listener API | Fixed to `listener.success(breaker, time.time())` — failure counter never reset on success before this |
| 4 | `clear_session()` used `startswith(session_id)` on SHA-256 cache keys | Added session index (`dict[session_id → set[key]]`); prefix match on hashed keys never worked |
| 5 | `models_succeeded`/`models_failed` were estimated slice guesses | Fixed to track actual success/failure per model in `asyncio.gather()` results |
| 6 | Silent TCP hang on `llm.ainvoke()` stalling pipeline for hours | Wrapped all calls in `asyncio.wait_for()` with hard per-call timeouts (45s research, 60s synthesis, 15s Tavily) |

---

## Agent Reference

### Researcher (`agents/researcher.py`)

Runs up to 3 models in parallel. Each independently researches the query with optional Tavily web context injected. Outputs are synthesised by Ollama (local, prefers) or Groq fallback.

- Hard concurrency cap: `asyncio.Semaphore(3)`
- Hard per-call timeout: `asyncio.wait_for(..., timeout=45s)`
- Exponential backoff on 429: delays of 3s, 6s, 12s, 24s (up to 4 retries)
- Rate-limited models blocked in Redis for 6 hours, survive restarts

### Critic (`agents/critic.py`)

Evaluates research against 5 criteria: query coverage, depth, structure, completeness, accuracy. Returns `APPROVED` or a specific revision request routed back to the researcher.

- Uses `llama-3.1-8b-instant` (fast; preserves 70b quota for summarizer)
- Auto-approves if all models fail — prevents pipeline deadlock
- Maximum 3 research → critique loops before forcing summarization

### Summarizer (`agents/summarizer.py`)

Generates the final structured report: Executive Summary, Background, deep-dive sections, Key Takeaways, Recommendations, Further Reading.

- Uses `llama-3.3-70b-versatile` as primary (best output quality)
- `_clean_output()` detects and trims repetition loops at the tail
- `max_tokens=6000`, `temperature=0.5` — reduces repetition while maintaining coherence

### Memory (`agents/memory.py`)

Three-layer memory: in-process `ConversationMemory` (sliding window, 20 turns) → `RedisMemoryStore` (24h TTL) → `UnifiedMemory` (writes both, reads Redis first with in-process fallback).

### Intent Classifier (`agents/intent.py`)

5-tier decision tree. LLM only fires on long, ambiguous queries. All other cases are resolved via keyword rules in O(1).

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Server | FastAPI + SSE streaming |
| Workflow Engine | LangGraph (StateGraph, conditional routing) |
| Task Queue | Celery 5.x |
| Message Broker | Redis (Celery broker) + RabbitMQ (AMQP pub/sub) |
| Circuit Breakers | pybreaker + Redis-backed shared storage |
| LLMs | Groq (LLaMA, GPT-OSS, Qwen) + Google Gemini + Ollama |
| Web Search | Tavily (optional) |
| Memory | Redis + in-process fallback |
| Frontend | Vanilla JS + SSE + Marked.js + KaTeX |
| Testing | pytest + pytest-asyncio (fully mocked, no API keys needed) |
| Deployment | Docker / Docker Compose / Railway |

---

## Project Structure

```
raxus/
├── agents/
│   ├── base.py           # Template Method abstract base — shared retry/fallback/circuit logic
│   ├── chat.py           # Conversational agent (llama-3.1-8b-instant)
│   ├── critic.py         # 5-criteria evaluator with fallback chain + auto-approve
│   ├── intent.py         # 5-tier intent classifier (keyword rules → LLM fallback)
│   ├── memory.py         # UnifiedMemory: Redis (24h TTL) + in-process sliding window
│   ├── researcher.py     # Parallel multi-model research + synthesis + web context
│   └── summarizer.py     # Structured report generator with repetition guard
├── graph/
│   └── workflow.py       # LangGraph DAG — conditional routing, Celery dispatch, broker fast-check
├── workers/
│   └── agent_worker.py   # RabbitMQ AMQP consumer workers
├── circuit_breakers.py   # Redis-backed per-model circuit breakers (OPEN/HALF-OPEN/CLOSED)
├── message_bus.py        # Async RabbitMQ pub/sub — durable queues, correlation-ID routing
├── tasks.py              # Celery task definitions with exponential backoff retry
├── celery_app.py         # Celery app config
├── server.py             # FastAPI app + SSE stream endpoint
├── main.py               # CLI entry point + interactive REPL
├── utils.py              # Shared constants
├── tests/
│   ├── conftest.py       # Shared fixtures and LLM mocks
│   ├── test_pipeline.py  # Full pipeline integration + unit tests (no API keys)
│   └── test_workflow.py  # LangGraph routing and iteration limit tests
└── docker-compose.yml
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker (for Redis + RabbitMQ)
- [Groq API key](https://console.groq.com/) — free tier works
- Optional: [Ollama](https://ollama.ai/) running locally
- Optional: [Tavily API key](https://tavily.com/) for web search

### Installation

```bash
git clone https://github.com/sksohel27/RAXUS.git
cd RAXUS
pip install -r requirements.txt
```

### Environment Variables

```env
GROQ_API_KEY=your_groq_api_key
REDIS_URL=redis://localhost:6379
RABBITMQ_URL=amqp://guest:guest@localhost/
TAVILY_API_KEY=your_tavily_api_key    # optional
GOOGLE_API_KEY=your_google_api_key   # optional
OLLAMA_HOST=http://host.docker.internal:11434   # optional
OLLAMA_MODEL=llama3.2                # optional
```

### Run Locally

```bash
# Start infrastructure
docker-compose up -d   # Redis + RabbitMQ

# Start Celery workers
celery -A celery_app worker --loglevel=info

# Start API server
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000)

### CLI Mode

```bash
python main.py
```

Interactive REPL with session memory. Type `history` to inspect turns, `clear` to reset memory, `quit` to exit.

### Docker Compose

```bash
docker-compose up --build
```

---

## Testing

All tests are fully mocked — no API keys or running services required:

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

Coverage: critic approval logic, summarizer report generation, parallel researcher calls, workflow routing and max-iteration cap, memory session isolation and Redis fallback, Ollama reachability and cache, chat history injection, all 5 intent classifier tiers, and a full pipeline integration smoke test.

---

## API Reference

### `GET /health`

```json
{
  "status": "ok",
  "redis": true,
  "model_count": 5,
  "models": ["groq/llama-3.1-8b-instant", "groq/openai/gpt-oss-20b", "..."]
}
```

### `POST /research/stream`

```json
{
  "query": "How does transformer attention work?",
  "session_id": "fe-abc12345",
  "mode": "auto"
}
```

Streams SSE events:

```
data: {"type": "start",        "intent": "research", "resolved_query": "..."}
data: {"type": "node_complete", "node": "research",  "model_count": 3, "models_used": [...], "models_failed": [...]}
data: {"type": "node_complete", "node": "critique",  "iteration": 1,   "approved": false}
data: {"type": "node_complete", "node": "summarize", "final_report": "## Executive Summary..."}
data: {"type": "done"}
```

### `GET /history?limit=20`
Returns recent research sessions, newest first.

### `DELETE /history`
Clears all research history.

### `DELETE /memory/{session_id}`
Clears backend memory for a session — resets conversation context.

---

## Rate Limit Handling

RAXUS automatically manages Groq free-tier TPD (tokens per day) exhaustion:

- When a model hits its daily limit it is **blocked in Redis for 6 hours** (persists across restarts)
- Blocked models are skipped by all agents — researcher, critic, and summarizer
- Each agent has its own fallback chain of cheaper/alternative models
- The pipeline never crashes — it degrades to available models and auto-approves if all fail

---

## Deployment (Railway)

1. Push to GitHub — Railway auto-deploys on push to `main`
2. Add a Redis service in Railway
3. Set environment variables in your RAXUS service

```
REDIS_URL=${{Redis.REDIS_URL}}
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
```

4. Start command:

```
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## License

MIT