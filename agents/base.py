
from abc import ABC, abstractmethod
from typing import Optional
from langchain_groq import ChatGroq
from agents.researcher import _invoke_with_retry, _is_model_blocked, _block_model


class BaseAgent(ABC):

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

        raise RuntimeError(
            f"{self.__class__.__name__}: all models failed and no fallback defined"
        )

    # ── Template method ───────────────────────────────────────────────────────

    async def run(self, state: dict) -> dict:

        messages = await self._build_messages(state)
        models   = self._ordered_models()

        for model_name in models:
            try:
                llm      = self._make_llm(model_name)
                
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