"""
BaseAgent — Abstract base class for all RAXUS agents.

Fix #3 applied:
  _invoke_with_retry() is now called with model_name=model_name so the
  circuit breaker tracks failures per model. Previously every call used
  the default "unknown" bucket, making per-model fault isolation a no-op.

Implements the Template Method design pattern:
  run() orchestrates the full lifecycle (build → invoke → parse → return).
  Subclasses override _build_messages() and _parse_response() only.
"""
from abc import ABC, abstractmethod
from typing import Optional
from langchain_groq import ChatGroq
from agents.researcher import _invoke_with_retry, _is_model_blocked, _block_model


class BaseAgent(ABC):
    """
    Abstract base agent.

    Class variables to set in subclasses:
      primary_model   : str       — first model to try
      fallback_models : list[str] — ordered fallback chain
      temperature     : float     — LLM temperature (default 0.0)
      max_tokens      : int|None  — optional token cap (e.g. summarizer uses 6000)

    Methods to implement:
      _build_messages(state) → list[LangChain messages]
      _parse_response(content, state) → dict (state delta)
    """

    primary_model:   str            = "llama-3.1-8b-instant"
    fallback_models: list[str]      = []
    temperature:     float          = 0.0
    max_tokens:      Optional[int]  = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_llm(self, model_name: str) -> ChatGroq:
        kwargs: dict = dict(model=model_name, temperature=self.temperature)
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        return ChatGroq(**kwargs)

    def _ordered_models(self) -> list[str]:
        """Return non-blocked models in priority order."""
        return (
            [self.primary_model] if not _is_model_blocked(self.primary_model) else []
        ) + [m for m in self.fallback_models if not _is_model_blocked(m)]

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    async def _build_messages(self, state: dict) -> list:
        """Construct the prompt message list from pipeline state."""
        ...

    @abstractmethod
    def _parse_response(self, content: str, state: dict) -> dict:
        """Parse raw LLM output into a state delta dict."""
        ...

    def _on_all_models_failed(self, state: dict) -> dict:
        """
        Called when every model in the chain is exhausted.
        Override in subclasses to provide graceful pipeline fallback
        instead of propagating an exception.
        """
        raise RuntimeError(
            f"{self.__class__.__name__}: all models failed and no fallback defined"
        )

    # ── Template method ───────────────────────────────────────────────────────

    async def run(self, state: dict) -> dict:
        """
        Template method — do not override in subclasses.

        1. Builds the message list via _build_messages()
        2. Iterates through the model chain with exponential-backoff retry
        3. On success: delegates to _parse_response() and returns
        4. On total failure: delegates to _on_all_models_failed()
        """
        messages = await self._build_messages(state)
        models   = self._ordered_models()

        for model_name in models:
            try:
                llm      = self._make_llm(model_name)
                # FIX #3: pass model_name so circuit breaker tracks per-model failures.
                # Previously this was called without model_name, so ALL agents shared
                # the same "unknown" breaker bucket — per-model isolation was a no-op.
                response = await _invoke_with_retry(llm, messages, model_name=model_name)
                result   = self._parse_response(response.content.strip(), state)
                print(f"✅ {self.__class__.__name__} completed via {model_name}")
                return result
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["429", "rate_limit", "quota", "tpd", "tokens per day"]):
                    print(f"⚠ {model_name} rate-limited → blocking")
                    _block_model(model_name)
                else:
                    print(f"⚠ {model_name} error in {self.__class__.__name__}: {e}")

        print(f"⚠ {self.__class__.__name__}: all {len(models)} model(s) failed")
        return self._on_all_models_failed(state)