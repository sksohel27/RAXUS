"""
Tests for the Multi-Agent Research pipeline.
Run with:  pytest tests/ -v
All LLM, Ollama, and external API calls are mocked — no API keys needed.
"""
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from tests.conftest import make_llm_mock


# ─── Critic tests ──────────────────────────────────────────────────────────────

class TestCritique:

    def _state(self, research: str, query: str = "quantum computing",
               history: list | None = None) -> dict:
        return {
            "query":     query,
            "research":  research,
            "messages":  [],
            "iteration": 1,
            "history":   history or [],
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

    @pytest.mark.asyncio
    async def test_approved_flag_false_when_llm_rejects(self):
        rejection = "The research is missing coverage of quantum error correction."
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock(rejection)):
            from agents.critic import critique
            result = await critique(self._state("Minimal research."))
        assert result["approved"] is False

    @pytest.mark.asyncio
    async def test_critique_uses_history_context(self):
        """Critic should accept and pass history without error."""
        history = [{"role": "user", "content": "Tell me about LTIMindtree jobs",
                    "intent": "research", "topic": "LTIMindtree"}]
        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            result = await critique(self._state(
                "LTIMindtree hiring guide...",
                query="how to get a job at LTIMindtree",
                history=history,
            ))
        assert result["approved"] is True


# ─── Summarizer tests ──────────────────────────────────────────────────────────

class TestSummarize:

    def _state(self, history: list | None = None) -> dict:
        return {
            "query":    "AI in healthcare",
            "research": (
                "## AI in Healthcare\n"
                "Artificial intelligence is transforming diagnostics, drug discovery, "
                "and patient monitoring."
            ),
            "critique":  "APPROVED",
            "messages":  [],
            "iteration": 1,
            "history":   history or [],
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
    async def test_summarize_preserves_existing_messages(self):
        existing = [{"role": "researcher", "content": "research content"}]
        state    = {**self._state(), "messages": existing}
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(state)
        roles = [m["role"] for m in result["messages"]]
        assert "researcher" in roles
        assert "summarizer" in roles

    @pytest.mark.asyncio
    async def test_summarize_with_history(self):
        """Summarizer should accept history without error."""
        history = [{"role": "user", "content": "Tell me about AI in healthcare",
                    "intent": "research", "topic": "AI healthcare"}]
        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(self._mock_summary())):
            from agents.summarizer import summarize
            result = await summarize(self._state(history=history))
        assert "final_report" in result


# ─── Workflow / routing tests ──────────────────────────────────────────────────

class TestWorkflow:

    def _base_state(self, **overrides) -> dict:
        state = {
            "approved": False, "iteration": 0,
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
            "history": [],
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

    def test_state_schema_has_history(self):
        import typing
        from graph.workflow import ResearchState
        hints = typing.get_type_hints(ResearchState)
        assert "history" in hints

    def test_state_schema_has_all_required_fields(self):
        import typing
        from graph.workflow import ResearchState
        hints    = typing.get_type_hints(ResearchState)
        required = {"query", "research", "critique", "approved",
                    "final_report", "messages", "iteration", "model_outputs", "history"}
        assert required.issubset(hints.keys())


# ─── Researcher unit tests ─────────────────────────────────────────────────────

class TestResearcher:

    @pytest.mark.asyncio
    async def test_research_returns_state_keys(self):
        with patch("agents.researcher.ChatGroq", return_value=make_llm_mock("Detailed research.")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            result = await research({
                "query": "test topic", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [], "history": [],
            })
        assert "research"      in result
        assert "model_outputs" in result
        assert "messages"      in result

    @pytest.mark.asyncio
    async def test_research_appends_researcher_message(self):
        with patch("agents.researcher.ChatGroq", return_value=make_llm_mock("Some research")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            result = await research({
                "query": "test", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [], "history": [],
            })
        assert any(m["role"] == "researcher" for m in result["messages"])

    @pytest.mark.asyncio
    async def test_research_passes_critique_to_models(self):
        """Fix (1) regression: critique must appear in each model's prompt."""
        captured_prompts = []

        async def capture_invoke(messages):
            captured_prompts.extend(messages)
            resp         = MagicMock()
            resp.content = "Research with critique addressed."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = capture_invoke

        with patch("agents.researcher._make_llm", return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",   return_value=make_llm_mock("Synthesis")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            await research({
                "query":     "quantum computing",
                "research":  "Previous research",
                "critique":  "Missing error correction details.",
                "messages":  [],
                "iteration": 2,
                "model_outputs": [],
                "history": [],
            })

        all_content = " ".join(
            m.content for m in captured_prompts if hasattr(m, "content")
        )
        assert "Missing error correction details." in all_content

    @pytest.mark.asyncio
    async def test_research_injects_memory_context(self):
        """Memory context from history should appear in model prompts."""
        captured_prompts = []

        async def capture_invoke(messages):
            captured_prompts.extend(messages)
            resp         = MagicMock()
            resp.content = "Research output."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = capture_invoke

        history = [
            {"role": "user", "content": "Tell me about LTIMindtree",
             "intent": "research", "topic": "LTIMindtree"},
        ]

        with patch("agents.researcher._make_llm", return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",   return_value=make_llm_mock("Synthesis")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            await research({
                "query":     "how to get a job there",
                "research":  "",
                "critique":  "",
                "messages":  [],
                "iteration": 1,
                "model_outputs": [],
                "history":   history,
            })

        all_content = " ".join(
            m.content for m in captured_prompts if hasattr(m, "content")
        )
        assert "LTIMindtree" in all_content, (
            "Memory context (history) was not injected into research model prompts"
        )

    @pytest.mark.asyncio
    async def test_research_no_critique_block_when_approved(self):
        captured_prompts = []

        async def capture_invoke(messages):
            captured_prompts.extend(messages)
            resp         = MagicMock()
            resp.content = "Clean research output."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = capture_invoke

        with patch("agents.researcher._make_llm", return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",   return_value=make_llm_mock("Synthesis")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            await research({
                "query":     "test topic",
                "research":  "",
                "critique":  "APPROVED",
                "messages":  [],
                "iteration": 1,
                "model_outputs": [],
                "history": [],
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


# ─── Multi-model / fallback tests ─────────────────────────────────────────────

class TestMultiModel:

    @pytest.mark.asyncio
    async def test_primary_models_are_three(self):
        from agents.researcher import GROQ_PRIMARY_MODELS
        assert len(GROQ_PRIMARY_MODELS) >= 3

    @pytest.mark.asyncio
    async def test_fallback_models_exist(self):
        from agents.researcher import GROQ_FALLBACK_MODELS
        assert len(GROQ_FALLBACK_MODELS) >= 2

    @pytest.mark.asyncio
    async def test_google_models_added_when_api_key_set(self):
        with patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "google" in providers

    @pytest.mark.asyncio
    async def test_google_models_excluded_without_api_key(self):
        with patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "google" not in providers

    @pytest.mark.asyncio
    async def test_fallback_chain_triggered_when_few_models_succeed(self):
        """When < 3 primary models succeed, fallback models are tried."""
        call_log = []
        fail_count = [0]

        async def flaky_invoke(messages):
            fail_count[0] += 1
            if fail_count[0] <= 5:  # First 5 calls fail (primary models)
                raise RuntimeError("Model unavailable")
            resp         = MagicMock()
            resp.content = "Fallback succeeded."
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = flaky_invoke

        with patch("agents.researcher._make_llm",  return_value=mock_llm), \
             patch("agents.researcher.ChatGroq",    return_value=make_llm_mock("Synthesis")), \
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""), \
             patch("agents.researcher._check_ollama",     new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import research
            result = await research({
                "query": "test", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [], "history": [],
            })
        # Should have produced at least some result
        assert "research" in result


# ─── Memory tests ──────────────────────────────────────────────────────────────

class TestMemory:

    def test_conversation_memory_add_and_retrieve(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory(max_turns=10)
        mem.add_turn("s1", "user", "Hello", intent="chat", topic="greeting")
        mem.add_turn("s1", "assistant", "Hi there!")
        history = mem.get_history("s1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_conversation_memory_get_last_topic(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s1", "user", "Tell me about LTIMindtree", topic="LTIMindtree")
        assert mem.get_last_topic("s1") == "LTIMindtree"

    def test_conversation_memory_get_last_user_query(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s1", "user", "How to get a job at LTIMindtree")
        mem.add_turn("s1", "assistant", "Here is the guide...")
        assert mem.get_last_user_query("s1") == "How to get a job at LTIMindtree"

    def test_conversation_memory_clear(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s1", "user", "Hello")
        mem.clear("s1")
        assert mem.get_history("s1") == []

    def test_conversation_memory_sliding_window(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory(max_turns=2)  # 2 turns = 4 messages max
        for i in range(10):
            mem.add_turn("s1", "user", f"Message {i}")
        history = mem.get_history("s1")
        assert len(history) <= 4  # max_turns * 2

    def test_build_context_string(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("s1", "user", "Tell me about LTIMindtree", topic="LTIMindtree")
        mem.add_turn("s1", "assistant", "LTIMindtree is a tech company...")
        ctx = mem.build_context_string("s1")
        assert "LTIMindtree" in ctx
        assert "User" in ctx

    def test_memory_isolates_sessions(self):
        from agents.memory import ConversationMemory
        mem = ConversationMemory()
        mem.add_turn("session_a", "user", "Hello from A")
        mem.add_turn("session_b", "user", "Hello from B")
        assert len(mem.get_history("session_a")) == 1
        assert len(mem.get_history("session_b")) == 1
        assert mem.get_history("session_a")[0]["content"] == "Hello from A"

    def test_to_langchain_messages(self):
        from agents.memory import ConversationMemory
        from langchain_core.messages import HumanMessage, AIMessage
        mem = ConversationMemory()
        mem.add_turn("s1", "user",      "Hello")
        mem.add_turn("s1", "assistant", "Hi!")
        msgs = mem.to_langchain_messages("s1")
        assert any(isinstance(m, HumanMessage) for m in msgs)
        assert any(isinstance(m, AIMessage)    for m in msgs)

    @pytest.mark.asyncio
    async def test_unified_memory_add_and_retrieve(self):
        from agents.memory import UnifiedMemory
        mem = UnifiedMemory()
        # Redis will fail gracefully in test env — falls back to in-process
        await mem.add_turn("s1", "user", "Hello", topic="greeting")
        history = await mem.get_history("s1")
        assert len(history) == 1

    @pytest.mark.asyncio
    async def test_get_memory_singleton(self):
        from agents.memory import get_memory
        m1 = get_memory()
        m2 = get_memory()
        assert m1 is m2


# ─── Ollama tests ──────────────────────────────────────────────────────────────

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
             patch("agents.researcher.OLLAMA_MODEL", "llama3.2"), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "ollama" in providers

    @pytest.mark.asyncio
    async def test_active_models_excludes_ollama_when_not_reachable(self):
        with patch("agents.researcher._check_ollama", new_callable=AsyncMock, return_value=False), \
             patch.dict("os.environ", {}, clear=False):
            import os; os.environ.pop("GOOGLE_API_KEY", None)
            from agents.researcher import _active_models
            models = await _active_models()
        providers = [p for p, _ in models]
        assert "ollama" not in providers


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
    async def test_chat_with_summarizer_history(self):
        """Chat should handle summarizer turns in history gracefully."""
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("Here's more info.")):
            from agents.chat import chat
            history = [
                {"role": "user",       "content": "Tell me about LTIMindtree"},
                {"role": "summarizer", "content": "## LTIMindtree\n\nIt is a tech company..."},
            ]
            result = await chat("Tell me more about their hiring", history=history)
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
    async def test_job_at_keyword_routes_to_research(self):
        """'job at' queries must route to research, not chat."""
        from agents.intent import classify_intent
        result = await classify_intent("how to get a job at LTIMindtree")
        assert result == "research"

    @pytest.mark.asyncio
    async def test_short_question_is_chat(self):
        from agents.intent import classify_intent
        assert await classify_intent("what time is it?") == "chat"

    @pytest.mark.asyncio
    async def test_tell_me_about_yourself_is_chat(self):
        from agents.intent import classify_intent
        result = await classify_intent("tell me about yourself")
        assert result == "chat"

    @pytest.mark.asyncio
    async def test_explain_that_is_chat(self):
        from agents.intent import classify_intent
        result = await classify_intent("explain that")
        assert result == "chat"

    @pytest.mark.asyncio
    async def test_explain_how_still_routes_research(self):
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

    @pytest.mark.asyncio
    async def test_followup_research_it_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("research it") == "research"

    @pytest.mark.asyncio
    async def test_followup_tell_me_more_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("tell me more") == "research"

    @pytest.mark.asyncio
    async def test_followup_elaborate_is_research(self):
        from agents.intent import classify_intent
        assert await classify_intent("elaborate") == "research"

    @pytest.mark.asyncio
    async def test_followup_regex_imported_from_utils(self):
        from utils import FOLLOWUP_RE as utils_re
        import agents.intent as intent_mod
        assert intent_mod.FOLLOWUP_RE is utils_re

    @pytest.mark.asyncio
    async def test_intent_with_history_context(self):
        """Intent classifier should accept history without error."""
        from agents.intent import classify_intent
        history = [
            {"role": "user", "content": "Tell me about LTIMindtree",
             "intent": "research", "topic": "LTIMindtree"}
        ]
        result = await classify_intent("how do I apply there?", history=history)
        assert result == "research"


# ─── _resolve_query tests ──────────────────────────────────────────────────────

class TestResolveQuery:

    @pytest.mark.asyncio
    async def test_resolve_prefers_user_message_over_assistant(self):
        history = [
            {"role": "user",      "content": "Tell me about federated learning"},
            {"role": "assistant", "content": "Federated learning is a machine learning approach " * 50},
        ]
        captured = []

        async def mock_invoke(messages):
            captured.extend(messages)
            resp         = MagicMock()
            resp.content = "federated learning"
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = mock_invoke

        with patch("main.ChatGroq", return_value=mock_llm):
            import main as main_mod
            result = await main_mod._resolve_query("research it", history)

        human_messages = [m for m in captured if hasattr(m, "content") and
                          "federated learning" in m.content.lower()]
        assert any(len(m.content) <= 300 for m in human_messages)

    @pytest.mark.asyncio
    async def test_resolve_falls_back_to_assistant_if_no_user_message(self):
        history = [
            {"role": "assistant", "content": "Here is a summary of quantum computing"},
        ]
        captured = []

        async def mock_invoke(messages):
            captured.extend(messages)
            resp         = MagicMock()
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
        import main as main_mod
        result = await main_mod._resolve_query("what is quantum computing?", [])
        assert result == "what is quantum computing?"

    @pytest.mark.asyncio
    async def test_resolve_returns_original_if_no_history(self):
        import main as main_mod
        result = await main_mod._resolve_query("research it", None)
        assert result == "research it"

    @pytest.mark.asyncio
    async def test_resolve_ltimindtree_followup(self):
        """Specific regression: LTIMindtree job query should resolve correctly."""
        history = [
            {"role": "user",      "content": "how to get a job at LTIMindtree",
             "intent": "research", "topic": "LTIMindtree jobs"},
        ]
        captured = []

        async def mock_invoke(messages):
            captured.extend(messages)
            resp         = MagicMock()
            resp.content = "LTIMindtree job application process"
            return resp

        mock_llm         = MagicMock()
        mock_llm.ainvoke = mock_invoke

        with patch("main.ChatGroq", return_value=mock_llm):
            import main as main_mod
            result = await main_mod._resolve_query("tell me more", history)

        assert "LTIMindtree" in result or "job" in result.lower()


# ─── Integration smoke tests ───────────────────────────────────────────────────

class TestIntegration:

    @pytest.mark.asyncio
    async def test_full_pipeline_state_flow(self):
        summary_text = (
            "## Executive Summary\n\n"
            "Renewable energy offers major environmental and economic benefits.\n\n"
            "## Key Takeaways\n\n- Reduces emissions\n- Creates jobs"
        )
        state = {
            "query":         "benefits of renewable energy",
            "research":      (
                "## Renewable Energy Benefits\n\n"
                "Solar, wind, and hydro power offer significant benefits."
            ),
            "critique":     "",
            "approved":     False,
            "final_report": "",
            "messages":     [],
            "iteration":    1,
            "model_outputs": [],
            "history":      [],
        }

        with patch("agents.critic.ChatGroq", return_value=make_llm_mock("APPROVED")):
            from agents.critic import critique
            critique_result = await critique(state)

        assert critique_result["approved"] is True

        state = {**state, **critique_result}

        with patch("agents.summarizer.ChatGroq", return_value=make_llm_mock(summary_text)):
            from agents.summarizer import summarize
            summarize_result = await summarize(state)

        assert len(summarize_result["final_report"]) > 50
        all_messages = critique_result["messages"] + summarize_result["messages"]
        assert len(all_messages) >= 2

    @pytest.mark.asyncio
    async def test_pipeline_loops_on_rejection(self):
        from graph.workflow import should_continue
        state = {
            "approved": False, "iteration": 1, "history": [],
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
        }
        assert should_continue(state) == "research"

    @pytest.mark.asyncio
    async def test_pipeline_stops_at_max_iterations(self):
        from graph.workflow import should_continue
        state = {
            "approved": False, "iteration": 3, "history": [],
            "query": "", "research": "", "critique": "",
            "final_report": "", "messages": [], "model_outputs": [],
        }
        assert should_continue(state) == "summarize"

    @pytest.mark.asyncio
    async def test_run_pipeline_chat_intent(self):
        """run_pipeline with chat intent should return string without research."""
        with patch("main.classify_intent", new_callable=AsyncMock, return_value="chat"), \
             patch("main.chat", new_callable=AsyncMock, return_value="I'm RAXUS!") as mock_chat, \
             patch("main._resolve_query", new_callable=AsyncMock, return_value="hello"):
            import main as main_mod
            result = await main_mod.run_pipeline("hi", session_id="test-session")

        mock_chat.assert_called_once()
        assert isinstance(result, str)

    @pytest.mark.asyncio
    async def test_run_pipeline_ltimindtree_routes_to_research(self):
        """Critical regression: LTIMindtree job query must route to research."""
        mock_state = {
            "final_report": "## How to Get a Job at LTIMindtree\n\nStep 1: ...",
            "research": "LTIMindtree hiring process..."
        }

        with patch("main.classify_intent", new_callable=AsyncMock, return_value="research"), \
             patch("main._resolve_query", new_callable=AsyncMock,
                   return_value="how to get a job at LTIMindtree"), \
             patch("main.build_workflow") as mock_wf:
            mock_app = AsyncMock()
            mock_app.ainvoke = AsyncMock(return_value=mock_state)
            mock_wf.return_value.compile.return_value = mock_app

            import main as main_mod
            result = await main_mod.run_pipeline(
                "how to get a job at LTIMindtree",
                session_id="test-ltimindtree",
            )

        assert "LTIMindtree" in result or "research" in result.lower()