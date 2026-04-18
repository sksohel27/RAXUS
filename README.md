# RAXUS — Multi-Agent Research AI

> **R**easoning **A**gent for e**X**haustive **U**nified **S**ynthesis

A production-grade, multi-agent research pipeline powered by **Groq** LLMs and **LangGraph**. RAXUS autonomously researches any topic using parallel AI models, critiques its own output, iterates until satisfied, and delivers a polished final report — all streamed in real time.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-latest-orange)
![Groq](https://img.shields.io/badge/Groq-LLaMA3-red)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)
![Railway](https://img.shields.io/badge/Deployed-Railway-purple)

---

## How It Works

RAXUS uses a **critic-researcher loop** — it doesn't just generate one answer and stop. It:

1. **Researches** your query in parallel using 2 Groq LLMs (+ optional local Ollama)
2. **Synthesizes** the outputs into one coherent document
3. **Critiques** its own work — identifies gaps, missing sections, inaccuracies
4. **Loops back** if the critique finds issues (up to 3 iterations)
5. **Summarizes** into a professional, markdown-formatted final report

```
Query → [Researcher × 2-3 models] → Synthesizer → Critic → ✅ Approve? → Summarizer → Report
                                                         ↘ ❌ Reject? → back to Researcher
```

---

## Features

- **Multi-model parallel research** — LLaMA 3.1 8B + LLaMA 3.3 70B run simultaneously
- **Self-critiquing pipeline** — the critic agent reviews and requests revisions
- **Real-time streaming** — results stream via Server-Sent Events (SSE)
- **Smart intent routing** — auto-detects chat vs. research (4-tier classifier, LLM fallback)
- **Follow-up resolution** — "tell me more" resolves to the actual prior topic
- **Web search integration** — optional Tavily search for live web context
- **Local Ollama support** — plug in any local model as a third research node
- **Chat mode** — general conversation without triggering the full pipeline
- **Graceful degradation** — works without Redis, without Ollama, without Tavily
- **Docker + Railway ready** — deploy in minutes

---

## Agent Architecture

| Agent | Model | Role |
|---|---|---|
| `researcher.py` | LLaMA 3.1 8B + 3.3 70B (parallel) | Multi-model research + synthesis |
| `critic.py` | LLaMA 3.1 8B | Quality evaluation & revision requests |
| `summarizer.py` | LLaMA 3.3 70B | Final polished report generation |
| `intent.py` | LLaMA 3.1 8B | Chat vs. research classification |
| `chat.py` | LLaMA 3.1 8B | General conversation handler |

---

## Project Structure

```
raxus/
├── agents/
│   ├── chat.py          # General conversation agent
│   ├── critic.py        # Research quality evaluator
│   ├── intent.py        # 4-tier intent classifier
│   ├── researcher.py    # Multi-model parallel researcher
│   └── summarizer.py    # Final report writer
├── graph/
│   └── workflow.py      # LangGraph state machine
├── static/
│   └── index.html       # Web UI (single-page app)
├── tests/
│   ├── conftest.py
│   ├── test_pipeline.py
│   └── test_workflow.py
├── main.py              # FastAPI app + SSE streaming
├── utils.py             # Shared utilities (regex, helpers)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- A [Groq API key](https://console.groq.com) (free)
- Optional: [Tavily API key](https://app.tavily.com) for web search

### Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/sksohel27/RAXUS.git
cd RAXUS

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create .env file
cp .env.example .env
# Edit .env and add your API keys

# 5. Run the app
python main.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### Docker Setup

```bash
# Build and run with Docker Compose (includes Redis)
docker-compose up --build
```

---

## Environment Variables

Create a `.env` file in the root directory:

```env
# Required
GROQ_API_KEY=your_groq_api_key_here

# Optional — enables live web search in research
TAVILY_API_KEY=your_tavily_api_key_here

# Optional — Redis for conversation history persistence
REDIS_URL=redis://localhost:6379

# Optional — local Ollama for a third research model
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.2
```

> **Note:** RAXUS works without Redis (uses in-memory fallback) and without Ollama (uses Groq-only mode). Only `GROQ_API_KEY` is required.

---

## API Reference

### `POST /research/stream`
Stream a full research pipeline via SSE.

```bash
curl -X POST http://localhost:8000/research/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "research the future of quantum computing"}'
```

### `POST /chat`
Send a conversational message.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Hello, what can you do?"}'
```

### `POST /research`
Non-streaming research (waits for full result).

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "analyse the pros and cons of renewable energy"}'
```

### `GET /history`
Retrieve recent research sessions (requires Redis).

### `GET /health`
Check service status.

```json
{"status": "ok", "redis": false, "graph": true}
```

---

## Intent Routing

RAXUS uses a **4-tier classifier** — the LLM is only called as a last resort:

| Tier | Trigger | Result |
|---|---|---|
| 0 | "research it", "tell me more", "elaborate" | Research (follow-up) |
| 1 | Greetings, "thanks", "bye" | Chat |
| 2 | "research", "analyse", "explain how", "compare" | Research |
| 3 | Quick facts ("what time", "who is", "price of") | Chat |
| 4 | Very short query (≤ 5 words) | Chat |
| 5 | Long/ambiguous query | LLM decides |

---

## Running Tests

```bash
# Run all tests (no API keys needed — all LLM calls are mocked)
pytest tests/ -v
```

---

## Deployment

### Railway (Recommended)

1. Fork this repo
2. Connect to [Railway](https://railway.app) via GitHub
3. Add environment variables in Railway → Variables tab:
   - `GROQ_API_KEY`
   - `TAVILY_API_KEY` (optional)
4. Railway auto-detects the `Dockerfile` and deploys

No Redis needed — RAXUS falls back to in-memory mode automatically.

---

## Tech Stack

- **[FastAPI](https://fastapi.tiangolo.com/)** — async API framework
- **[LangGraph](https://langchain-ai.github.io/langgraph/)** — agent state machine
- **[LangChain Groq](https://python.langchain.com/docs/integrations/chat/groq/)** — Groq LLM integration
- **[Groq](https://groq.com/)** — ultra-fast LLM inference
- **[Tavily](https://tavily.com/)** — real-time web search
- **[Ollama](https://ollama.com/)** — local LLM support
- **[Redis](https://redis.io/)** — conversation history persistence (optional)
- **[Docker](https://www.docker.com/)** — containerization

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Built with ☕ and too many API calls</p>
