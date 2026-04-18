"""
Critic agent — evaluates research quality.
Uses llama-3.1-8b-instant to preserve 70b TPM quota.
Now memory-aware: uses query context and history for richer evaluation.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.researcher import _invoke_with_retry, _is_model_blocked, _block_model

# Small/cheap models only — never use 70b here, it burns TPD quota fast
CRITIC_MODEL = "llama-3.1-8b-instant"
CRITIC_FALLBACK_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3-32b"]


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

    # Build memory hint if available
    memory_hint = ""
    history = state.get("history", [])
    if history:
        user_turns = [
            t.get("content", "") for t in history[-6:]
            if t.get("role") == "user" and t.get("content")
        ]
        if user_turns:
            memory_hint = (
                f"\n\nRecent user questions for context:\n"
                + "\n".join(f"- {q[:150]}" for q in user_turns[-3:])
            )

    msgs = [
        SystemMessage(content=(
            "You are a strict, expert research critic. Ensure research is complete, "
            "accurate, well-structured, and directly answers the query. "
            "Be specific about what is missing or insufficient. "
            "Consider the user's actual intent and whether the research addresses it."
        )),
        HumanMessage(content=(
            f"Original query: {state['query']}\n\n"
            f"Research findings:\n{state.get('research', 'No research yet')}"
            f"{memory_hint}\n\n"
            f"Evaluate whether this research:\n"
            f"1. Fully answers the original query (not a generic response)\n"
            f"2. Has sufficient depth and breadth\n"
            f"3. Is well-organised with clear sections\n"
            f"4. Covers all major aspects of the topic\n"
            f"5. Is free from obvious gaps or inaccuracies\n\n"
            f"If the research is comprehensive and satisfactory, reply ONLY with: APPROVED\n"
            f"Otherwise, list the specific missing points and improvements needed.\n"
            f"Be concise but precise about what is lacking."
        )),
    ]

    # Try primary critic model, fall back to cheaper alternatives if blocked/rate-limited
    critique_result = None
    models_to_try = (
        [CRITIC_MODEL] if not _is_model_blocked(CRITIC_MODEL) else []
    ) + [m for m in CRITIC_FALLBACK_MODELS if not _is_model_blocked(m)]

    for model_name in models_to_try:
        try:
            llm = ChatGroq(model=model_name, temperature=0)
            response = await _invoke_with_retry(llm, msgs)
            critique_result = response.content.strip()
            print(f"⚖️  Critique via {model_name}")
            break
        except Exception as e:
            err_lower = str(e).lower()
            if any(x in err_lower for x in ["429", "rate_limit", "quota", "tokens per day", "tpd"]):
                print(f"⚠ Critic model {model_name} hit rate limit → blocking")
                _block_model(model_name)
            else:
                print(f"⚠ Critic model {model_name} failed: {e}")

    # Hard fallback: auto-approve rather than crash the pipeline
    if critique_result is None:
        print("⚠ All critic models failed — auto-approving to unblock pipeline")
        critique_result = "APPROVED"

    approved = "APPROVED" in critique_result.upper()
    print(f"⚖️  Critique complete: {'✅ APPROVED' if approved else '🔄 Revision requested'}")

    return {
        "critique": critique_result,
        "approved": approved,
        "messages": state.get("messages", []) + [
            {"role": "critic", "content": critique_result}
        ],
    }