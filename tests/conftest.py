"""
Shared pytest fixtures and configuration.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock


def make_llm_mock(content: str = "APPROVED") -> MagicMock:
    """
    Return a mock that behaves like a ChatGroq instance:
      - mock_llm.ainvoke(messages) → coroutine returning an object with .content = content

    The LLM itself (ChatGroq) is a regular synchronous class, so mock_llm must be
    a plain MagicMock — not an AsyncMock. Only ainvoke needs to be async.
    """
    mock_response         = MagicMock()
    mock_response.content = content

    mock_llm         = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    return mock_llm


@pytest.fixture
def approved_llm():
    return make_llm_mock("APPROVED")


@pytest.fixture
def rejection_llm():
    return make_llm_mock(
        "The research lacks depth on real-world applications and recent benchmarks."
    )


@pytest.fixture
def summary_llm():
    return make_llm_mock(
        "## Executive Summary\n\n"
        "AI in healthcare is transforming diagnostics and patient outcomes.\n\n"
        "## Key Takeaways\n\n"
        "- Improved imaging analysis\n- Faster drug discovery"
    )


@pytest.fixture
def chat_llm():
    return make_llm_mock("I'm RAXUS, your AI assistant! How can I help you today?")


# ── Memory fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_history():
    """Sample conversation history for memory tests."""
    return [
        {"role": "user",      "content": "Tell me about LTIMindtree",
         "intent": "research", "topic": "LTIMindtree", "timestamp": 1000.0},
        {"role": "summarizer","content": "## LTIMindtree Overview\n\nLTIMindtree is...",
         "intent": "research", "topic": "LTIMindtree", "timestamp": 1001.0},
        {"role": "user",      "content": "How do I apply there?",
         "intent": "research", "topic": "LTIMindtree jobs", "timestamp": 1002.0},
    ]


@pytest.fixture
def research_state_with_history(sample_history):
    """A ResearchState dict with populated history."""
    return {
        "query":         "how to get a job at LTIMindtree",
        "research":      "",
        "critique":      "",
        "approved":      False,
        "final_report":  "",
        "messages":      [],
        "iteration":     0,
        "model_outputs": [],
        "history":       sample_history,
    }