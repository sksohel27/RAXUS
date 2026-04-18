"""
Summarizer agent — produces the final polished report.
Uses llama-3.3-70b-versatile (called only once per session).
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.researcher import _invoke_with_retry

SUMMARIZER_MODEL = "llama-3.3-70b-versatile"


async def summarize(state: dict) -> dict:
    """
    Produces the final polished report from approved (or max-iteration) research.
    Returns only the keys it changed (LangGraph merges partial dicts).
    """
    llm = ChatGroq(model=SUMMARIZER_MODEL, temperature=0.3)
    msgs = [
        SystemMessage(content=(
            "You are an expert research writer. Create professional, well-structured "
            "reports in clean markdown. Use ## for main sections, ### for subsections, "
            "**bold** for key terms. Start with an Executive Summary."
        )),
        HumanMessage(content=(
            f"Research Query: {state['query']}\n\n"
            f"Research Findings:\n{state.get('research', '')}\n\n"
            f"Critic's Feedback:\n"
            f"{state.get('critique', 'None — research was approved on first pass.')}\n\n"
            f"Write a comprehensive, professional final report structured as:\n"
            f"1. Executive Summary (3-4 sentences)\n"
            f"2. Main content sections (based on the research)\n"
            f"3. Key Takeaways\n"
            f"4. Recommendations (if applicable)\n\n"
            f"Use clean markdown formatting throughout."
        )),
    ]
    response     = await _invoke_with_retry(llm, msgs)
    final_report = response.content

    print("📋 Final report generated")

    return {
        "final_report": final_report,
        "messages":     state.get("messages", []) + [
            {"role": "summarizer", "content": final_report}
        ],
    }