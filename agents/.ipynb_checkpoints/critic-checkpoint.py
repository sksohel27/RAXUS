"""
Critic agent — evaluates research quality.
Uses llama-3.1-8b-instant to preserve 70b TPM quota.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.researcher import _invoke_with_retry

CRITIC_MODEL = "llama-3.1-8b-instant"


async def critique(state: dict) -> dict:
    """
    Evaluates research and either approves it or requests specific revisions.
    Returns only the keys it changed (LangGraph merges partial dicts).
    """
    # Guard: empty research must never be approved
    if not state.get("research", "").strip():
        return {
            "critique": "Research is empty — cannot approve.",
            "approved": False,
            "messages": state.get("messages", []) + [
                {"role": "critic", "content": "Research is empty — cannot approve."}
            ],
        }

    llm = ChatGroq(model=CRITIC_MODEL, temperature=0)
    msgs = [
        SystemMessage(content=(
            "You are a strict, expert research critic. Ensure research is complete, "
            "accurate, well-structured, and directly answers the query. "
            "Be specific about what is missing or insufficient."
        )),
        HumanMessage(content=(
            f"Original query: {state['query']}\n\n"
            f"Research findings:\n{state.get('research', 'No research yet')}\n\n"
            f"Evaluate whether this research:\n"
            f"1. Fully answers the original query\n"
            f"2. Has sufficient depth and breadth\n"
            f"3. Is well-organised with clear sections\n"
            f"4. Covers all major aspects of the topic\n"
            f"5. Is free from obvious gaps or inaccuracies\n\n"
            f"If the research is comprehensive and satisfactory, reply ONLY with: APPROVED\n"
            f"Otherwise, list the specific missing points and improvements needed.\n"
            f"Be concise but precise about what is lacking."
        )),
    ]
    response        = await _invoke_with_retry(llm, msgs)
    critique_result = response.content.strip()
    approved        = "APPROVED" in critique_result.upper()

    print(f"⚖️  Critique complete: {'✅ APPROVED' if approved else '🔄 Revision requested'}")

    return {
        "critique": critique_result,
        "approved": approved,
        "messages": state.get("messages", []) + [
            {"role": "critic", "content": critique_result}
        ],
    }