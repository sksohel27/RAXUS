"""
Celery tasks — one per agent.

Each task wraps the async agent function with asyncio.run() so it can
run inside a synchronous Celery worker process.

Retry policy:
  max_retries=3, exponential backoff (2^n seconds: 2s, 4s, 8s)
  Rate-limit errors (429) are retried; all others propagate.
"""
import asyncio
from celery_app import celery


# ── Research task ─────────────────────────────────────────────────────────────

@celery.task(
    name="tasks.run_research",
    bind=True,
    max_retries=3,
    default_retry_delay=2,
)
def run_research_task(self, state: dict) -> dict:
    """
    Runs the researcher agent as a Celery task.
    State must be JSON-serialisable (no LangChain objects).
    """
    try:
        from agents.researcher import research
        return asyncio.run(research(state))
    except Exception as exc:
        err = str(exc).lower()
        if any(x in err for x in ["429", "rate_limit", "quota", "tpd"]):
            # Exponential backoff for rate limits
            raise self.retry(exc=exc, countdown=2 ** self.request.retries)
        raise  # Non-rate-limit errors bubble up immediately


# ── Critique task ─────────────────────────────────────────────────────────────

@celery.task(
    name="tasks.run_critique",
    bind=True,
    max_retries=3,
    default_retry_delay=2,
)
def run_critique_task(self, state: dict) -> dict:
    """Runs the critic agent as a Celery task."""
    try:
        from agents.critic import critique
        return asyncio.run(critique(state))
    except Exception as exc:
        err = str(exc).lower()
        if any(x in err for x in ["429", "rate_limit", "quota", "tpd"]):
            raise self.retry(exc=exc, countdown=2 ** self.request.retries)
        raise


# ── Summarize task ────────────────────────────────────────────────────────────

@celery.task(
    name="tasks.run_summarize",
    bind=True,
    max_retries=3,
    default_retry_delay=2,
)
def run_summarize_task(self, state: dict) -> dict:
    """Runs the summarizer agent as a Celery task."""
    try:
        from agents.summarizer import summarize
        return asyncio.run(summarize(state))
    except Exception as exc:
        err = str(exc).lower()
        if any(x in err for x in ["429", "rate_limit", "quota", "tpd"]):
            raise self.retry(exc=exc, countdown=2 ** self.request.retries)
        raise