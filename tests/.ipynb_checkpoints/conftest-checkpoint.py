"""
Shared pytest fixtures and configuration.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock


def make_llm_mock(content: str = "APPROVED") -> MagicMock:
    """
    Return a mock that behaves like a ChatGroq instance:
      - mock_llm.ainvoke(messages) → coroutine returning an object with .content = content

    FIX: The LLM itself (ChatGroq) is a regular synchronous class, so mock_llm must be
    a plain MagicMock — not an AsyncMock.  Only ainvoke needs to be async.
    Using AsyncMock for the top-level object causes AsyncMock to wrap every attribute
    access (including __class__ checks inside LangChain), which can produce hard-to-
    diagnose failures in more complex patches.
    """
    mock_response         = MagicMock()
    mock_response.content = content

    mock_llm         = MagicMock()                              # sync class instance
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)    # async method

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