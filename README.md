# RAXUS — Multi-Agent Research Intelligence Platform

> A production-grade, self-healing multi-agent research pipeline built with LangGraph, FastAPI, and Groq.  
> RAXUS runs parallel LLM inference, iterative critique loops, and structured report generation — all streamed live to the browser via SSE.

---

## What It Does

You type a question. RAXUS spins up **3 models in parallel**, synthesises their outputs, runs them through an **autonomous critic**, revises if needed (up to 3 iterations), and delivers a **structured markdown report** — complete with executive summary, deep-dive sections, key takeaways, and recommendations.

Chat mode handles casual conversation with full memory context. Research mode triggers the full multi-agent pipeline.

---

## Architecture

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
┌─────────────────┐      ┌──────────────────────────────────┐
│ UnifiedMemory   │◄────►│ Redis (persistent, 24h TTL)      │
│                 │      │ + In-process sliding window      │
│                 │      │   (20-turn fallback)             │
└────────┬────────┘      └──────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────┐
│                   LangGraph Workflow                      │
│                                                          │
│  ┌────────────┐    ┌────────────┐    ┌────────────────┐  │
│  │ Researcher │───►│  Critic    │───►│  Summarizer    │  │
│  │            │    │            │    │                │  │
│  │ 3 models   │    │ Evaluates  │    │ Structured     │  │
│  │ in parallel│    │ 5 criteria │    │ final report   │  │
│  │ + Tavily   │    │ ≤3 loops   │    │ max_tokens=6000│  │
│  │ web search │◄───│            │    │                │  │
│  └────────────┘    └────────────┘    └────────────────┘  │
│                                                          │
└──────────────────────────────────────────────────────────┘
         │
         ▼
    SSE Stream → Browser
```

**Models used:**
- `groq/llama-3.1-8b-instant` — fast research, chat, and critic
- `groq/openai/gpt-oss-20b` — mid-tier research and synthesis
- `groq/llama-3.3-70b-versatile` — summarizer primary (best output quality)
- `ollama/llama3.2` — local synthesis when available
- `groq/qwen/qwen3-32b` — fallback across all agents

---

## Project Structure

```
raxus/
├── agents/
│   ├── chat.py           # Conversational agent (llama-3.1-8b-instant)
│   ├── critic.py         # Research evaluator with fallback chain
│   ├── intent.py         # 5-tier intent classifier (keyword + LLM)
│   ├── memory.py         # UnifiedMemory: Redis + in-process fallback
│   ├── researcher.py     # Parallel multi-model researcher + synthesis
│   └── summarizer.py     # Final report generator with repetition guard
├── graph/
│   └── workflow.py       # LangGraph DAG — conditional routing, ≤3 iterations
├── tests/
│   ├── conftest.py       # Shared fixtures and LLM mocks
│   └── test_pipeline.py  # Full test suite (fully mocked, no API keys needed)
├── static/
│   └── index.html        # Frontend (vanilla JS + SSE + Marked.js + KaTeX)
├── server.py             # FastAPI app + SSE stream endpoint
├── main.py               # CLI entry point + query resolver
└── utils.py              # Shared constants (FOLLOWUP_RE)
```

---

## How Each Agent Works

### Researcher (`agents/researcher.py`)

Runs up to 3 models in parallel (2 Groq + 1 Ollama when available). Each model independently researches the query with web context injected from Tavily. Outputs are synthesised by Ollama (local) or a Groq fallback.

- Hard concurrency cap via `asyncio.Semaphore(3)` — prevents thundering-herd on provider APIs
- Hard per-call timeout (`asyncio.wait_for`, 45 s) — eliminates silent TCP hangs
- TPD-exhausted models blocked in Redis with a 6-hour TTL — survives restarts
- Exponential backoff retry on 429 rate limits (up to 4 attempts: 3 s, 6 s, 12 s, 24 s)
- Fallback chain: `qwen/qwen3-32b` → `llama-3.1-8b-instant`

### Critic (`agents/critic.py`)

Evaluates research against 5 criteria: query coverage, depth, structure, completeness, and accuracy. Returns `APPROVED` or a specific revision request routed back to the researcher.

- Uses `llama-3.1-8b-instant` (fast, preserves 70b quota for summarizer)
- Fallback chain: `openai/gpt-oss-20b` → `qwen/qwen3-32b`
- Auto-approves if all models fail — prevents pipeline deadlock
- Maximum 3 research → critique loops before forcing summarization

### Summarizer (`agents/summarizer.py`)

Generates the final structured report: Executive Summary, Background & Context, deep-dive sections, Key Takeaways, Recommendations, and Further Reading.

- Uses `llama-3.3-70b-versatile` as primary
- Fallback: `openai/gpt-oss-20b` → `qwen/qwen3-32b` → `llama-3.1-8b-instant`
- `_clean_output()` detects and trims repetition loops at the tail
- `max_tokens=6000`, temperature `0.5` — reduces repetition while maintaining coherence

### Memory (`agents/memory.py`)

Three-layer memory system:
- `ConversationMemory` — in-process sliding window (20 turns)
- `RedisMemoryStore` — Redis-backed persistent store (24-hour TTL per session)
- `UnifiedMemory` — writes to both; reads Redis first with fallback to in-process

Sessions are isolated by `session_id`. The frontend generates a UUID per tab stored in `sessionStorage`.

### Intent Classifier (`agents/intent.py`)

5-tier decision tree — LLM only fires on ambiguous long queries:

| Tier | Condition | Intent | LLM? |
|------|-----------|--------|------|
| 0 | Vague follow-up ("tell me more", "research it") | research | No |
| 1 | Greeting / chitchat (≤6 words) | chat | No |
| 2 | Deep research keyword present | research | No |
| 3 | Quick factual lookup pattern | chat | No |
| 4 | Very short (≤5 words) | chat | No |
| 5 | Long / ambiguous | LLM decides | Yes |

---

## Distributed Systems Design Decisions

- **Semaphore-limited concurrency** — `asyncio.Semaphore(3)` caps parallel LLM calls per request
- **Hard LLM call timeouts** — `asyncio.wait_for(llm.ainvoke(), timeout=45s)` eliminates indefinite hangs on silent TCP stalls
- **Redis-persisted model blocking** — rate-limited models are skipped for 6 hours across all agents and server restarts
- **Immutable state passing** through LangGraph nodes — avoids shared mutable state bugs in concurrent execution
- **Auto-approval fallback** in the critic — ensures the pipeline always terminates even under total model failure
- **Graceful degradation at every layer** — Redis down → in-process memory; Groq TPD → fallback model; no hard dependency on any single service

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker (for local Redis)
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

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
REDIS_URL=redis://localhost:6379
TAVILY_API_KEY=your_tavily_api_key    # optional
OLLAMA_HOST=http://host.docker.internal:11434    # optional
OLLAMA_MODEL=llama3.2    # optional
```

### Run Locally

```bash
# Start Redis
docker run -d -p 6379:6379 redis:latest

# Start the server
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

All tests are fully mocked — no API keys required:

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

Coverage includes: critic approval logic, summarizer report generation, parallel researcher calls, workflow routing and max-iteration handling, memory session isolation and Redis fallback, Ollama reachability and caching, chat history injection, all 5 intent classifier tiers, and a full pipeline integration smoke test.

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
data: {"type": "start", "intent": "research", "resolved_query": "..."}
data: {"type": "node_complete", "node": "research", "model_count": 3, "models_used": [...]}
data: {"type": "node_complete", "node": "critique", "iteration": 1, "approved": false}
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

RAXUS automatically manages Groq free-tier TPD (tokens per day) limits:

- When a model hits its daily limit it is blocked in Redis for 6 hours
- Blocked models are skipped across all agents (researcher, critic, summarizer)
- Blocks survive server restarts (Redis-persisted)
- Each agent has its own fallback chain of cheaper/alternative models
- The pipeline never crashes — it degrades gracefully to available models

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Server | FastAPI + SSE streaming |
| Workflow Engine | LangGraph (DAG-based conditional routing) |
| LLMs | Groq (Llama, GPT-OSS, Qwen) + Ollama |
| Web Search | Tavily |
| Memory | Redis + in-process fallback |
| Frontend | Vanilla JS + Marked.js + KaTeX |
| Testing | pytest + pytest-asyncio (fully mocked) |
| Deployment | Docker / Docker Compose / Railway |

---

## Deployment (Railway)

1. Push to GitHub — Railway auto-deploys on push to `main`
2. Add a Redis service in Railway
3. Add environment variables in your RAXUS service:

```
REDIS_URL=${{Redis.REDIS_URL}}
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
```

4. Set the start command:

```
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## License

MIT