# RAXUS — Multi-Agent Research Engine

> **A production-grade, self-healing multi-agent research pipeline built with LangGraph, FastAPI, and Groq.**  
> RAXUS runs parallel LLM inference, iterative critique loops, and structured report generation — all streamed live to the browser via SSE.

---

## ✨ What It Does

You type a question. RAXUS spins up **3 models in parallel**, synthesises their outputs, runs them through an **autonomous critic**, revises if needed, and delivers a **structured markdown report** — complete with executive summary, deep-dive sections, key takeaways, and recommendations.

Chat mode handles casual conversation with full memory context. Research mode triggers the full multi-agent pipeline.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────┐
│  Intent     │  Keyword rules → LLM fallback
│  Classifier │  chat / research / follow-up
└──────┬──────┘
       │
       ▼
┌─────────────┐      ┌──────────────────────────────────┐
│   Memory    │◄────►│  UnifiedMemory                   │
│   (Redis +  │      │  Redis (persistent) +            │
│  in-process)│      │  In-process (fallback)           │
└──────┬──────┘      └──────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────┐
│                  LangGraph Workflow                   │
│                                                      │
│  ┌────────────┐    ┌────────────┐    ┌────────────┐  │
│  │ Researcher │───►│  Critic    │───►│ Summarizer │  │
│  │            │    │            │    │            │  │
│  │ 3 models   │    │ Evaluates  │    │ Structured │  │
│  │ in parallel│    │ quality    │    │ report     │  │
│  │ + web      │    │ ≤3 loops   │    │ generation │  │
│  │ search     │◄───│            │    │            │  │
│  └────────────┘    └────────────┘    └────────────┘  │
│                                                      │
└──────────────────────────────────────────────────────┘
       │
       ▼
  SSE Stream → Browser
```

**Models used:**
- `groq/llama-3.1-8b-instant` — fast research + chat + critic
- `groq/openai/gpt-oss-20b` — mid-tier research + synthesis
- `groq/llama-3.3-70b-versatile` — final report (summarizer primary)
- `ollama/llama3.2` — local synthesis + report (if available)
- `groq/qwen/qwen3-32b` — fallback across all agents

---

## 📁 Project Structure

```
raxus/
├── agents/
│   ├── chat.py           # Conversational agent (llama-3.1-8b-instant)
│   ├── critic.py         # Research evaluator with fallback chain
│   ├── intent.py         # 5-tier intent classifier (keyword + LLM)
│   ├── memory.py         # UnifiedMemory: Redis + in-process
│   ├── researcher.py     # Parallel multi-model researcher + synthesis
│   └── summarizer.py     # Final report generator with repetition guard
├── graph/
│   └── workflow.py       # LangGraph DAG definition
├── tests/
│   ├── conftest.py       # Shared fixtures and LLM mocks
│   └── test_pipeline.py  # Full test suite (all mocked, no API keys needed)
├── static/
│   └── index.html        # Frontend (vanilla JS + SSE + KaTeX + Marked)
├── server.py             # FastAPI app + SSE stream endpoint
├── main.py               # CLI entry point + query resolver
└── utils.py              # Shared constants (FOLLOWUP_RE)
```

---

## ⚙️ How Each Agent Works

### 🔬 Researcher (`agents/researcher.py`)

Runs **up to 3 models in parallel** (2 Groq + 1 Ollama when available). Each model independently researches the query with web context injected from Tavily. Outputs are synthesised by Ollama (local, fast) or a Groq fallback.

Key behaviours:
- Hard cap of 3 concurrent models via `asyncio.Semaphore`
- Ollama reserves 1 slot; Groq gets the remaining 2
- TPD-exhausted models are blocked in **Redis with a 6-hour TTL** — survives restarts
- Exponential backoff retry on 429 rate limits (up to 4 attempts)
- Fallback chain: `qwen/qwen3-32b` → `llama-3.1-8b-instant`

### ⚖️ Critic (`agents/critic.py`)

Evaluates research against 5 criteria: query coverage, depth, structure, completeness, accuracy. Returns `APPROVED` or a specific revision request.

Key behaviours:
- Uses `llama-3.1-8b-instant` (cheap, preserves 70b quota)
- Falls back to `openai/gpt-oss-20b` → `qwen/qwen3-32b` if blocked
- Auto-approves if all models fail (prevents pipeline deadlock)
- Max 3 research→critique loops before forcing summarization

### 📋 Summarizer (`agents/summarizer.py`)

Generates the final structured report with Executive Summary, Background & Context, deep-dive sections, Key Takeaways, Recommendations, and Further Reading.

Key behaviours:
- Uses `llama-3.3-70b-versatile` as primary (best quality for final output)
- Fallback: `openai/gpt-oss-20b` → `qwen/qwen3-32b` → `llama-3.1-8b-instant`
- `_clean_output()` detects and trims repetition loops at the tail
- `max_tokens=6000` prevents runaway generation
- Temperature `0.5` reduces repetition while maintaining coherence

### 🧠 Memory (`agents/memory.py`)

Three-layer memory system:
- `ConversationMemory` — in-process sliding window (20 turns)
- `RedisMemoryStore` — Redis-backed persistent store (24h TTL per session)
- `UnifiedMemory` — writes to both, reads Redis first (falls back to in-process)

Sessions are isolated by `session_id`. The frontend generates a UUID per tab stored in `sessionStorage`.

### 🎯 Intent Classifier (`agents/intent.py`)

5-tier decision tree — LLM only fires for ambiguous long queries:

| Tier | Condition | Intent | LLM? |
|------|-----------|--------|------|
| 0 | Vague follow-up ("tell me more", "research it") | research | ❌ |
| 1 | Greeting / chitchat (≤6 words) | chat | ❌ |
| 2 | Deep research keyword present | research | ❌ |
| 3 | Quick factual lookup pattern | chat | ❌ |
| 4 | Very short (≤5 words) | chat | ❌ |
| 5 | Long/ambiguous | LLM decides | ✅ |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- Docker + Docker Compose (for local Redis)
- A [Groq API key](https://console.groq.com/) (free tier works)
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
# Required
GROQ_API_KEY=your_groq_api_key

# Required for persistent memory
REDIS_URL=redis://localhost:6379

# Optional — enables web search
TAVILY_API_KEY=your_tavily_api_key

# Optional — enables local Ollama model
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.2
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

### Run with Docker Compose

```bash
docker-compose up --build
```

---

## 🧪 Testing

All tests are fully mocked — no API keys required:

```bash
pip install pytest pytest-asyncio
pytest tests/ -v
```

Test coverage includes:

- **Critic**: required keys, approval logic, empty research guard, history context
- **Summarizer**: final report generation, message accumulation, history injection
- **Researcher**: parallel model calls, critique injection, memory context, web context fallback, retry logic
- **Workflow**: routing logic, max iteration handling, state schema validation
- **Memory**: sliding window, session isolation, Redis fallback, context string building
- **Ollama**: reachability, model normalisation, caching, tag matching
- **Chat**: history injection, None safety, summarizer turn handling
- **Intent**: all 5 routing tiers, LLM fallback, memory continuity
- **Integration**: full pipeline smoke test, LTIMindtree regression

---

## 🌐 API Reference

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

Request body:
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

Returns recent research sessions (newest first).

### `DELETE /history`

Clears all research history.

### `DELETE /memory/{session_id}`

Clears backend memory for a specific session (resets conversation context).

---

## ☁️ Deployment (Railway)

1. Push to GitHub — Railway auto-deploys on push to `main`
2. Add a Redis service in Railway
3. In your RAXUS service → Variables, add:

```
REDIS_URL=${{Redis.REDIS_URL}}
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key   # optional
```

4. Set the start command:

```
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## 🔒 Rate Limit Handling

RAXUS automatically manages Groq's free-tier TPD (tokens per day) limits:

- When a model hits its daily limit, it's **blocked in Redis for 6 hours**
- Blocked models are skipped across all agents (researcher, critic, summarizer)
- Blocks survive server restarts (Redis-persisted)
- Each agent has its own fallback chain of cheaper models
- The pipeline never crashes — it degrades gracefully to available models

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + SSE streaming |
| Orchestration | LangGraph (DAG-based agent workflow) |
| LLMs | Groq (Llama, GPT-OSS, Qwen) + Ollama |
| Web Search | Tavily |
| Memory | Redis + in-process fallback |
| Frontend | Vanilla JS + Marked.js + KaTeX |
| Testing | pytest + pytest-asyncio (fully mocked) |
| Deployment | Railway (Docker) |

---

## 📄 License

MIT
