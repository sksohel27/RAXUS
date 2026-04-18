"""
Summarizer agent — produces the final polished report.
Uses llama-3.3-70b-versatile as primary (called only once per session),
with automatic fallback if it hits the daily TPD limit.
Now memory-aware: tailors the final report to the user's actual intent.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.researcher import _invoke_with_retry, _is_model_blocked, _block_model

# 70b is best quality for the final report — but falls back gracefully if TPD exhausted
SUMMARIZER_MODEL = "llama-3.3-70b-versatile"
SUMMARIZER_FALLBACK_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]


async def summarize(state: dict) -> dict:
    """
    Produces the final polished report from approved (or max-iteration) research.
    Returns only the keys it changed (LangGraph merges partial dicts).
    """
    # Build intent context from memory
    intent_note = ""
    history = state.get("history", [])
    if history:
        user_questions = [
            t.get("content", "") for t in history[-8:]
            if t.get("role") == "user" and t.get("content")
        ]
        if user_questions:
            intent_note = (
                f"\n\nUser's conversation context (shape the report to address their actual needs):\n"
                + "\n".join(f"- {q[:200]}" for q in user_questions[-4:])
            )

    msgs = [
        SystemMessage(content=(
            "You are an expert research writer. Create professional, well-structured "
            "reports in clean markdown. Use ## for main sections, ### for subsections, "
            "**bold** for key terms. Start with an Executive Summary. "
            "Make sure the report directly addresses the user's actual query — "
            "avoid generic responses that don't match the user's intent."
        )),
        HumanMessage(content=(
            f"Research Query: {state['query']}\n\n"
            f"Research Findings:\n{state.get('research', '')}\n\n"
            f"Critic's Feedback:\n"
            f"{state.get('critique', 'None — research was approved on first pass.')}"
            f"{intent_note}\n\n"
            f"Write a comprehensive, professional final report structured as:\n"
            f"1. Executive Summary (3-4 sentences directly addressing the query)\n"
            f"2. Main content sections (based on the research)\n"
            f"3. Key Takeaways\n"
            f"4. Recommendations (if applicable)\n\n"
            f"Use clean markdown formatting throughout. "
            f"Ensure the report is SPECIFIC to the query, not a generic overview."
        )),
    ]

    # Build ordered list of models to try — skip any already TPD-blocked
    models_to_try = (
        [SUMMARIZER_MODEL] if not _is_model_blocked(SUMMARIZER_MODEL) else []
    ) + [m for m in SUMMARIZER_FALLBACK_MODELS if not _is_model_blocked(m)]

    final_report = None

    for model_name in models_to_try:
        try:
            llm = ChatGroq(model=model_name, temperature=0.3)
            response = await _invoke_with_retry(llm, msgs)
            final_report = response.content
            print(f"📋 Final report generated via {model_name}")
            break
        except Exception as e:
            err_lower = str(e).lower()
            if any(x in err_lower for x in ["429", "rate_limit", "quota", "tokens per day", "tpd"]):
                print(f"⚠ Summarizer model {model_name} hit daily limit → blocking")
                _block_model(model_name)
            else:
                print(f"⚠ Summarizer model {model_name} failed: {e}")

    # Last resort: return raw research rather than crash the pipeline
    if final_report is None:
        print("⚠ All summarizer models failed — returning raw research as final report")
        final_report = state.get("research", "No research available.")

    return {
        "final_report": final_report,
        "messages": state.get("messages", []) + [
            {"role": "summarizer", "content": final_report}
        ],
    }