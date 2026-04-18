"""
LangGraph workflow for the multi-agent research pipeline.
Now includes 'history' in ResearchState for memory-aware agents.
"""

from langgraph.graph import StateGraph, END
from agents.researcher import research
from agents.critic import critique
from agents.summarizer import summarize
from typing import TypedDict, List


class ResearchState(TypedDict):
    query:         str
    research:      str
    critique:      str
    approved:      bool
    final_report:  str
    messages:      List[dict]
    iteration:     int
    model_outputs: List[str]
    history:       List[dict]   # full conversation memory passed through pipeline


def should_continue(state: "ResearchState") -> str:
    """Route after critique: loop back to research or finalise."""
    if state.get("approved", False):
        return "summarize"
    if state.get("iteration", 0) >= 3:
        return "summarize"
    return "research"


async def research_node(state: "ResearchState") -> "ResearchState":
    """Wraps research() and increments the iteration counter."""
    updated            = dict(state)
    updated["iteration"] = state.get("iteration", 0) + 1
    result             = await research(updated)
    return {**result, "iteration": updated["iteration"]}


async def critique_node(state: "ResearchState") -> "ResearchState":
    return await critique(state)


async def summarize_node(state: "ResearchState") -> "ResearchState":
    return await summarize(state)


def build_workflow() -> StateGraph:
    workflow = StateGraph(ResearchState)

    workflow.add_node("research",  research_node)
    workflow.add_node("critique",  critique_node)
    workflow.add_node("summarize", summarize_node)

    workflow.set_entry_point("research")
    workflow.add_edge("research", "critique")
    workflow.add_conditional_edges(
        "critique",
        should_continue,
        {"research": "research", "summarize": "summarize"},
    )
    workflow.add_edge("summarize", END)

    return workflow