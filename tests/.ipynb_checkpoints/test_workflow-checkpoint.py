"""
Tests for the Multi-Agent Research pipeline.
Run with:  pytest tests/ -v
All LLM calls are mocked — no GROQ_API_KEY needed.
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
        # Empty research is short-circuited BEFORE the LLM is called — no mock needed.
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
        """Whatever the LLM returns, approved must equal 'APPROVED' in text."""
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
        """Messages already in state must survive — summarizer only appends."""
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
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""):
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
             patch("agents.researcher.fetch_web_context", new_callable=AsyncMock, return_value=""):
            from agents.researcher import research
            result = await research({
                "query": "test", "research": "", "critique": "",
                "messages": [], "iteration": 1, "model_outputs": [],
            })
        assert any(m["role"] == "researcher" for m in result["messages"])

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
        """Should retry once on a 429-like error then succeed."""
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

        mock_llm         = AsyncMock()
        mock_llm.ainvoke = flaky

        response = await _invoke_with_retry(mock_llm, [], base_delay=0.01)
        assert response.content == "success after retry"
        assert call_count == 2


# ─── Chat agent tests ──────────────────────────────────────────────────────────

class TestChat:

    @pytest.mark.asyncio
    async def test_chat_returns_string(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("Hello! I'm NEXUS.")):
            from agents.chat import chat
            result = await chat("Hello, how are you?")
        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_chat_with_history(self):
        with patch("agents.chat.ChatGroq", return_value=make_llm_mock("I'm NEXUS!")):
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
    """
    Rule-based fast-paths never touch the LLM — no mock needed.
    The LLM-fallback path (long ambiguous queries) is mocked below.
    """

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


# ─── Integration smoke test ───────────────────────────────────────────────────

class TestIntegration:

    @pytest.mark.asyncio
    async def test_full_pipeline_state_flow(self):
        """
        Smoke test: critic → summarizer in sequence with realistic state.
        Verifies message accumulation and all required output keys.
        """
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