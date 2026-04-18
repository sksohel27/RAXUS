"""
Tests for the Multi-Agent Research pipeline.
Run with:  pytest tests/ -v
All LLM and Ollama calls are mocked — no API keys or running services needed.
"""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from tests.conftest import make_llm_mock


# ─── Critic tests ──────────────────────────────────────────────────────────────

class TestCritique:

    def _state(self, research: str, query: str = "quantum computing") -> dict:
        return {
            "query":     query,
            "research":  research,
            "messages":  [],
            "iteration": 1,
        }

    @pytest.mark.asyncio
    async def test_critique_returns_required_keys(self):
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            result = await critique(self._state("Quantum computing uses qubits."))
        assert "approved" in result
        assert "critique" in result
        assert "messages" in result

    @pytest.mark.asyncio
    async def test_critique_sets_approved_boolean(self):
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            result = await critique(self._state("Short research."))
        assert isinstance(result["approved"], bool)

    @pytest.mark.asyncio
    async def test_critique_appends_message(self):
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            result = await critique(self._state("Some research content."))
        assert any(m["role"] == "critic" for m in result["messages"])

    @pytest.mark.asyncio
    async def test_critique_rejects_empty_research(self):
        from agents.critic import critique
        result = await critique(self._state(""))
        assert result["approved"] is False

    @pytest.mark.asyncio
    async def test_approved_flag_true_when_llm_says_approved(self):
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            result = await critique(self._state("Detailed comprehensive research."))
        assert result["approved"] is True
        assert "APPROVED" in result["critique"].upper()

    @pytest.mark.asyncio
    async def test_approved_flag_false_when_llm_rejects(self):
        rejection = "The research is missing coverage of quantum error correction."
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock(rejection)):
            from agents.critic import critique
            result = await critique(self._state("Minimal research."))
        assert result["approved"] is False
        assert "APPROVED" not in result["critique"].upper()

    @pytest.mark.asyncio
    async def test_approved_flag_matches_content(self):
        content = "APPROVED"
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock(content)):
            from agents.critic import critique
            result = await critique(self._state("Good research."))
        assert result["approved"] == ("APPROVED" in result["critique"].upper())


# ─── Summarizer tests ──────────────────────────────────────────────────────────

class TestSummarize:

    def _state(self) -> dict:
        return {
            "query": "AI in healthcare",
            "research": (
                "## AI in Healthcare\n"
                "Artificial intelligence is transforming diagnostics, drug discovery, "
                "and patient monitoring."
            ),
            "critique":  "APPROVED",
            "messages":  [],
            "iteration": 1,
        }

    def _mock_summary(self) -> str:
        return (
            "## Executive Summary\n\n"
            "AI is revolutionising healthcare through improved diagnostics.\n\n"
            "## Key Takeaways\n\n- Better imaging\n- Faster drug development"
        )

    @pytest.mark.asyncio
    async def test_summarize_returns_final_report(self):
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(self._state())
        assert "final_report" in result
        assert len(result["final_report"]) > 50

    @pytest.mark.asyncio
    async def test_summarize_appends_message(self):
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(self._state())
        assert any(m["role"] == "summarizer" for m in result["messages"])

    @pytest.mark.asyncio
    async def test_summarize_uses_query(self):
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(self._state())
        lower = result["final_report"].lower()
        assert any(w in lower for w in ["ai", "health", "executive"])

    @pytest.mark.asyncio
    async def test_summarize_preserves_existing_messages(self):
        existing = [{"role": "researcher", "content": "research content"}]
        state    = {**self._state(), "messages": existing}
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(state)
        roles = [m["role"] for m in result["messages"]]
        assert "researcher" in roles
        assert "summarizer" in roles


# ─── Workflow / routing tests ──────────────────────────────────────────────────

class TestWorkflow:

    def _base_state(self, **overrides) -> dict:
        state = {
            "approved": False, "iteration": 0,
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
        }
        return {**state, **overrides}

    def test_should_continue_approves(self):
        from graph.workflow import should_continue
        assert should_continue(self._base_state(approved=True, iteration=1)) == "summarize"

    def test_should_continue_max_iterations(self):
        from graph.workflow import should_continue
        assert should_continue(self._base_state(approved=False, iteration=3)) == "summarize"

    def test_should_continue_loops(self):
        from graph.workflow import should_continue
        assert should_continue(self._base_state(approved=False, iteration=1)) == "research"

    def test_should_continue_iteration_2_still_loops(self):
        from graph.workflow import should_continue
        assert should_continue(self._base_state(approved=False, iteration=2)) == "research"

    def test_workflow_builds_without_error(self):
        from graph.workflow import build_workflow
        assert build_workflow() is not None

    def test_state_schema_has_model_outputs(self):
        import typing
        from graph.workflow import ResearchState
        hints = typing.get_type_hints(ResearchState)
        assert "model_outputs" in hints

    def test_state_schema_has_all_required_fields(self):
        import typing
        from graph.workflow import ResearchState
        hints    = typing.get_type_hints(ResearchState)
        required = {"query", "research", "critique", "approved",
                    "final_report", "messages", "iteration", "model_outputs"}
        assert required.issubset(hints.keys())


# ─── Researcher unit tests ─────────────────────────────────────────────────────

class TestResearcher:

    @pytest.mark.asyncio
    async def test_research_returns_state_keys(self):
        with patch("agents.researcher.ChatGroq", return_value=make_llm_mock("Detailed research.")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False):
            from agents.researcher import research
            result = await research({
                "query": "test topic", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [],
            })
        assert "research"      in result
        assert "model_outputs" in result
        assert "messages"      in result

    @pytest.mark.asyncio
    async def test_research_appends_researcher_message(self):
        with patch("agents.researcher.ChatGroq", return_value=make_llm_mock("Some research")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False):
            from agents.researcher import research
            result = await research({
                "query": "test", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [],
            })
        assert any(m["role"] == "researcher" for m in result["messages"])

    @pytest.mark.asyncio
    async def test_research_passes_critique_to_models(self):
        """
        FIX (1) regression test: on revision iterations, the critique text
        must appear in the prompt sent to each research model.
        """
        captured_prompts = []

        async def capture_invoke(messages):
            captured_prompts.extend(messages)
            resp = MagicMock()
            resp.content = "Research with critique addressed."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = capture_invoke

        with patch("agents.researcher._make_llm", return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",   return_value=make_llm_mock("Synthesis result")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False):
            from agents.researcher import research
            await research({
                "query":     "quantum computing",
                "research":  "Previous research",
                "critique":  "Missing error correction details.",
                "messages":  [],
                "iteration": 2,
                "model_outputs": [],
            })

        # At least one message sent to the research model must contain the critique text
        all_content = " ".join(
            m.content for m in captured_prompts if hasattr(m, "content")
        )
        assert "Missing error correction details." in all_content, (
            "Critique was not forwarded to research models — Fix (1) regression"
        )

    @pytest.mark.asyncio
    async def test_research_no_critique_block_when_approved(self):
        """
        When critique is 'APPROVED', no revision block should be injected.
        """
        captured_prompts = []

        async def capture_invoke(messages):
            captured_prompts.extend(messages)
            resp = MagicMock()
            resp.content = "Clean research output."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = capture_invoke

        with patch("agents.researcher._make_llm", return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",   return_value=make_llm_mock("Synthesis result")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False):
            from agents.researcher import research
            await research({
                "query":     "test topic",
                "research":  "",
                "critique":  "APPROVED",
                "messages":  [],
                "iteration": 1,
                "model_outputs": [],
            })

        all_content = " ".join(
            m.content for m in captured_prompts if hasattr(m, "content")
        )
        assert "Critic's Specific Feedback" not in all_content

    @pytest.mark.asyncio
    async def test_fetch_web_context_skips_without_key(self):
        import os
        from agents.researcher import fetch_web_context
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("TAVILY_API_KEY", None)
            result = await fetch_web_context("some query")
        assert result == ""

    @pytest.mark.asyncio
    async def test_invoke_with_retry_succeeds_immediately(self):
        from agents.researcher import _invoke_with_retry
        mock_llm  = make_llm_mock("ok")
        response  = await _invoke_with_retry(mock_llm, [])
        assert response.content == "ok"

    @pytest.mark.asyncio
    async def test_invoke_with_retry_retries_on_429(self):
        from agents.researcher import _invoke_with_retry

        call_count = 0
        good       = MagicMock()
        good.content = "success after retry"

        async def flaky(_msgs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("429 rate_limit exceeded")
            return good

        mock_llm         = MagicMock()
        mock_llm.ainvoke = flaky

        response = await _invoke_with_retry(mock_llm, [], base_delay=0.01)
        assert response.content == "success after retry"
        assert call_count == 2


# ─── Ollama-specific tests ────────────────────────────────────────────────────

class TestOllama:

    def setup_method(self):
        from agents.researcher import reset_ollama_cache
        reset_ollama_cache()

    @pytest.mark.asyncio
    async def test_ollama_reachable_with_model_pulled(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "models": [{"name": "llama3.2"}, {"name": "mistral"}]
        }
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        with patch("agents.researcher.OLLAMA_MODEL", "llama3.2"), \
             patch("httpx.AsyncClient", return_value=mock_cm):
            from agents.researcher import _check_ollama
            result = await _check_ollama()
        assert result is True

    @pytest.mark.asyncio
    async def test_ollama_reachable_but_model_not_pulled(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [{"name": "mistral"}]}
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        with patch("agents.researcher.OLLAMA_MODEL", "llama3.2"), \
             patch("httpx.AsyncClient", return_value=mock_cm):
            from agents.researcher import _check_ollama
            result = await _check_ollama()
        assert result is False

    @pytest.mark.asyncio
    async def test_ollama_not_reachable(self):
        with patch("httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.side_effect = ConnectionRefusedError
            from agents.researcher import _check_ollama
            result = await _check_ollama()
        assert result is False

    @pytest.mark.asyncio
    async def test_ollama_check_cached_after_first_call(self):
        import agents.researcher as mod
        mod._ollama_available = True
        with patch("httpx.AsyncClient") as mock_cls:
            result = await mod._check_ollama()
        mock_cls.assert_not_called()
        assert result is True

    @pytest.mark.asyncio
    async def test_reset_ollama_cache(self):
        import agents.researcher as mod
        mod._ollama_available = True
        mod.reset_ollama_cache()
        assert mod._ollama_available is None

    @pytest.mark.asyncio
    async def test_ollama_model_normalisation_with_latest_tag(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"models": [{"name": "llama3.2:latest"}]}
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_cm = AsyncMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__  = AsyncMock(return_value=False)

        with patch("agents.researcher.OLLAMA_MODEL", "llama3.2"), \
             patch("httpx.AsyncClient", return_value=mock_cm):
            from agents.researcher import _check_ollama
            result = await _check_ollama()
        assert result is True

    @pytest.mark.asyncio
    async def test_active_models_includes_ollama_when_reachable(self):
        with patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=True), \
             patch("agents.researcher.OLLAMA_MODEL", "llama3.2"):
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "ollama" in providers
        assert providers.count("groq") == 2

    @pytest.mark.asyncio
    async def test_active_models_excludes_ollama_when_not_reachable(self):
        with patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False):
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "ollama" not in providers
        assert len(models) == 2

    @pytest.mark.asyncio
    async def test_research_uses_ollama_when_available(self):
        groq_mock   = make_llm_mock("Groq research output")
        ollama_mock = make_llm_mock("Ollama research output")

        def make_llm_side_effect(provider, model, temperature=0.7):
            return ollama_mock if provider == "ollama" else groq_mock

        with patch("agents.researcher.ChatGroq",      return_value=groq_mock), \
             patch("agents.researcher._make_llm",     side_effect=make_llm_side_effect), \
             patch("agents.researcher.fetch_web_context",
                   new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",
                   new_callable=AsyncMock, return_value=True), \
             patch("agents.researcher.OLLAMA_MODEL",  "llama3.2"):
            from agents.researcher import research
            result = await research({
                "query": "test ollama topic", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [],
            })
        assert len(result["model_outputs"]) == 3

    @pytest.mark.asyncio
    async def test_research_falls_back_gracefully_when_ollama_fails(self):
        groq_mock = make_llm_mock("Groq research output")

        async def failing_ollama_invoke(_msgs):
            raise RuntimeError("Ollama connection dropped")

        ollama_mock         = MagicMock()
        ollama_mock.ainvoke = failing_ollama_invoke

        def make_llm_side_effect(provider, model, temperature=0.7):
            return ollama_mock if provider == "ollama" else groq_mock

        with patch("agents.researcher.ChatGroq",     return_value=groq_mock), \
             patch("agents.researcher._make_llm",    side_effect=make_llm_side_effect), \
             patch("agents.researcher.fetch_web_context",
                   new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",
                   new_callable=AsyncMock, return_value=True):
            from agents.researcher import research
            result = await research({
                "query": "test", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [],
            })
        assert len(result["model_outputs"]) == 2
        assert "research" in result


# ─── Chat agent tests ──────────────────────────────────────────────────────────

class TestChat:

    @pytest.mark.asyncio
    async def test_chat_returns_string(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("Hello! I'm RAXUS.")):
            from agents.chat import chat
            result = await chat("Hello, how are you?")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_chat_with_history(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("I'm RAXUS!")):
            from agents.chat import chat
            history = [
                {"role": "user",      "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
            result = await chat("What's your name?", history=history)
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_chat_with_empty_history(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("Sure thing!")):
            from agents.chat import chat
            result = await chat("Tell me a joke", history=[])
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_chat_with_none_history(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("Of course!")):
            from agents.chat import chat
            result = await chat("Help me", history=None)
        assert isinstance(result, str)


# ─── Intent classifier tests ──────────────────────────────────────────────────

class TestIntent:

    @pytest.mark.asyncio
    async def test_greeting_hi_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("hi") == "chat"

    @pytest.mark.asyncio
    async def test_greeting_hello_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("hello there") == "chat"

    @pytest.mark.asyncio
    async def test_how_are_you_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("how are you?") == "chat"

    @pytest.mark.asyncio
    async def test_thank_you_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("thanks") == "chat"

    @pytest.mark.asyncio
    async def test_explicit_research_keyword(self):
        from agents.intent import classify_intent
        result = await classify_intent("research the impact of climate change on agriculture")
        assert result == "research"

    @pytest.mark.asyncio
    async def test_analyse_keyword(self):
        from agents.intent import classify_intent
        result = await classify_intent("analyse the pros and cons of renewable energy")
        assert result == "research"

    @pytest.mark.asyncio
    async def test_short_question_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("what time is it?") == "chat"

    # ── FIX (3) regression tests ───────────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_tell_me_about_yourself_is_chat(self):
        """
        FIX (3): "tell me about" (bare) was in DEEP_RESEARCH_KEYWORDS and
        caused "tell me about yourself" to hit the research pipeline.
        Now routes to chat correctly via Tier 1 greeting or Tier 4 short-query.
        """
        from agents.intent import classify_intent
        result = await classify_intent("tell me about yourself")
        assert result == "chat"

    @pytest.mark.asyncio
    async def test_explain_that_is_chat(self):
        """
        FIX (3): bare "explain" keyword was firing research for short casual
        queries. Now correctly falls through to Tier 4 (short → chat).
        """
        from agents.intent import classify_intent
        result = await classify_intent("explain that")
        assert result == "chat"

    @pytest.mark.asyncio
    async def test_explain_how_still_routes_research(self):
        """
        "explain how" IS still in the keyword list — it's specific enough.
        Ensure we didn't accidentally remove it.
        """
        from agents.intent import classify_intent
        result = await classify_intent("explain how transformer attention works")
        assert result == "research"

    @pytest.mark.asyncio
    async def test_long_ambiguous_query_llm_says_research(self):
        with patch("agents.intent.ChatGroq", return_value=make_llm_mock("research")):
            from agents.intent import classify_intent
            result = await classify_intent(
                "I want to understand how transformer architectures have evolved "
                "over the last five years and what their core limitations are"
            )
        assert result == "research"

    @pytest.mark.asyncio
    async def test_long_ambiguous_query_llm_says_chat(self):
        with patch("agents.intent.ChatGroq", return_value=make_llm_mock("chat")):
            from agents.intent import classify_intent
            result = await classify_intent(
                "can you help me write a short birthday message for my friend "
                "who loves hiking and outdoor adventures in the mountains"
            )
        assert result == "chat"

    # ── Follow-up short-circuit tests (Tier 0) ────────────────────────────────

    @pytest.mark.asyncio
    async def test_followup_research_it_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("research it") == "research"

    @pytest.mark.asyncio
    async def test_followup_yes_do_research_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("Yes do research about it and tell me") == "research"

    @pytest.mark.asyncio
    async def test_followup_tell_me_more_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("tell me more") == "research"

    @pytest.mark.asyncio
    async def test_followup_elaborate_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("elaborate") == "research"

    @pytest.mark.asyncio
    async def test_followup_dig_deeper_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("dig deeper") == "research"

    # ── FIX (5) — shared regex test ───────────────────────────────────────────

    @pytest.mark.asyncio
    async def test_followup_regex_imported_from_utils(self):
        """
        FIX (5): FOLLOWUP_RE must be the same object in both intent and main.
        Verifies there's only one definition — imported from utils.
        """
        from utils import FOLLOWUP_RE as utils_re
        import agents.intent as intent_mod
        # intent module uses the shared regex via _is_followup
        assert intent_mod.FOLLOWUP_RE is utils_re


# ─── _resolve_query tests (FIX 4) ─────────────────────────────────────────────

class TestResolveQuery:

    @pytest.mark.asyncio
    async def test_resolve_prefers_user_message_over_assistant(self):
        """
        FIX (4): When history has both user and assistant messages, the resolver
        must use the user message, not the (often much longer) assistant response.
        """
        history = [
            {"role": "user",      "content": "Tell me about federated learning"},
            {"role": "assistant", "content": "Federated learning is a machine learning approach " * 50},
        ]
        captured = []

        async def mock_invoke(messages):
            captured.extend(messages)
            resp = MagicMock()
            resp.content = "federated learning"
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = mock_invoke

        with patch("main.ChatGroq", return_value=mock_llm):
            # Directly test _resolve_query using a follow-up phrase
            import importlib, main as main_mod
            result = await main_mod._resolve_query("research it", history)

        # Confirm the LLM received the USER message content, not the assistant's wall of text
        human_messages = [m for m in captured if hasattr(m, "content") and
                          "federated learning" in m.content.lower()]
        # The short user message (≤ 300 chars) should be present
        assert any(len(m.content) <= 300 for m in human_messages)

    @pytest.mark.asyncio
    async def test_resolve_falls_back_to_assistant_if_no_user_message(self):
        """
        FIX (4): If there's no valid user message, fall back to assistant turn.
        """
        history = [
            {"role": "assistant", "content": "Here is a summary of quantum computing"},
        ]
        captured = []

        async def mock_invoke(messages):
            captured.extend(messages)
            resp = MagicMock()
            resp.content = "quantum computing"
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = mock_invoke

        with patch("main.ChatGroq", return_value=mock_llm):
            import main as main_mod
            result = await main_mod._resolve_query("tell me more", history)

        assert result == "quantum computing"

    @pytest.mark.asyncio
    async def test_resolve_returns_original_if_not_followup(self):
        """Non-follow-up queries must pass through unchanged."""
        import main as main_mod
        result = await main_mod._resolve_query("what is quantum computing?", [])
        assert result == "what is quantum computing?"

    @pytest.mark.asyncio
    async def test_resolve_returns_original_if_no_history(self):
        import main as main_mod
        result = await main_mod._resolve_query("research it", None)
        assert result == "research it"


# ─── Integration smoke test ───────────────────────────────────────────────────

class TestIntegration:

    @pytest.mark.asyncio
    async def test_full_pipeline_state_flow(self):
        summary_text = (
            "## Executive Summary\n\n"
            "Renewable energy offers major environmental and economic benefits.\n\n"
            "## Key Takeaways\n\n- Reduces emissions\n- Creates jobs"
        )
        state = {
            "query": "benefits of renewable energy",
            "research": (
                "## Renewable Energy Benefits\n\n"
                "Solar, wind, and hydro power offer significant benefits. "
                "They reduce emissions, create jobs, and lower long-term costs."
            ),
            "critique":     "",
            "approved":     False,
            "final_report": "",
            "messages":     [],
            "iteration":    1,
            "model_outputs": [],
        }

        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            critique_result = await critique(state)

        assert critique_result["approved"] is True
        assert any(m["role"] == "critic" for m in critique_result["messages"])

        state = {**state, **critique_result}

        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(summary_text)):
            from agents.summarizer import summarize
            summarize_result = await summarize(state)

        assert len(summarize_result["final_report"]) > 50
        assert any(m["role"] == "summarizer" for m in summarize_result["messages"])
        all_messages = critique_result["messages"] + summarize_result["messages"]
        assert len(all_messages) >= 2

    @pytest.mark.asyncio
    async def test_pipeline_loops_on_rejection(self):
        from graph.workflow import should_continue
        state = {
            "approved": False, "iteration": 1,
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
        }
        assert should_continue(state) == "research"

    @pytest.mark.asyncio
    async def test_pipeline_stops_at_max_iterations(self):
        from graph.workflow import should_continue
        state = {
            "approved": False, "iteration": 3,
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
        }
        assert should_continue(state) == "summarize"