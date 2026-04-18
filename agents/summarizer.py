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

def _clean_output(text: str, max_chars: int = 12000) -> str:
    """
    Truncate to max_chars, then strip any repetition loop at the tail.
    Detects when a short pattern (10-60 chars) repeats 5+ consecutive times
    and cuts the output just before the loop starts.
    """
    text = text[:max_chars]

    # Scan for repeating tail pattern
    for pattern_len in range(10, 60):
        tail = text[-(pattern_len * 6):]          # look at last 6 repetitions worth
        chunk = tail[:pattern_len]
        if chunk and tail.count(chunk) >= 5:
            # Find where the loop starts in the full text and cut there
            loop_start = text.rfind(chunk, 0, len(text) - pattern_len * 5)
            if loop_start > len(text) // 2:       # only trim tail, never gut the report
                text = text[:loop_start].rstrip()
                print(f"⚠ Repetition loop detected and trimmed (pattern: {repr(chunk[:20])}...)")
                break

    return text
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
            "You are an expert research writer producing detailed, thorough reports. "
            "Your goal is DEPTH and CLARITY — every section must be properly explained, "
            "not just listed. Follow these rules strictly:\n"
            "- Use ## for main sections, ### for subsections\n"
            "- Every point must have 2-4 sentences of explanation — no bare bullet lists\n"
            "- Use **bold** for key terms and explain what they mean in context\n"
            "- Use tables only when comparing multiple items; always add a prose explanation after\n"
            "- Never truncate a section — if you start a topic, finish it fully\n"
            "- Write for a reader who knows nothing about the topic: define jargon, give examples\n"
            "- Be specific: use names, dates, numbers, and real-world examples wherever possible"
        )),
        HumanMessage(content=(
            f"Research Query: {state['query']}\n\n"
            f"Research Findings:\n{state.get('research', '')}\n\n"
            f"Critic's Feedback:\n"
            f"{state.get('critique', 'None — research was approved on first pass.')}"
            f"{intent_note}\n\n"
            f"Write a detailed, comprehensive final report using this structure:\n\n"
            f"## Executive Summary\n"
            f"4-5 sentences that directly answer the query. State the most important facts upfront.\n\n"
            f"## Background & Context\n"
            f"Explain the topic's origin, history, or setting in detail. "
            f"Give the reader enough context to understand everything that follows.\n\n"
            f"## [Main Topic Sections — use as many ## sections as needed]\n"
            f"Each section must:\n"
            f"  - Have a clear descriptive heading\n"
            f"  - Open with 1-2 sentences introducing what the section covers\n"
            f"  - Explain every point in 2-4 sentences (no bare one-liners)\n"
            f"  - Include real examples, people, dates, or data where available\n"
            f"  - Use ### subsections if a topic has multiple distinct aspects\n\n"
            f"## Key Takeaways\n"
            f"5-7 bullet points, each 2-3 sentences explaining WHY it matters — not just what it is.\n\n"
            f"## Recommendations / Next Steps (if applicable)\n"
            f"Practical, specific advice the reader can act on. Explain the reasoning behind each one.\n\n"
            f"## Further Reading (if applicable)\n"
            f"3-5 specific books, papers, or resources with a one-sentence description of each.\n\n"
            f"IMPORTANT: Every section must be fully written out. "
            f"Do not use placeholder text or abbreviate any section. "
            f"The report must be self-contained — a reader with no prior knowledge should understand everything."
        )),
    ]

    # Build ordered list of models to try — skip any already TPD-blocked
    models_to_try = (
        [SUMMARIZER_MODEL] if not _is_model_blocked(SUMMARIZER_MODEL) else []
    ) + [m for m in SUMMARIZER_FALLBACK_MODELS if not _is_model_blocked(m)]

    final_report = None

    for model_name in models_to_try:
        try:
            llm = ChatGroq(model=model_name, temperature=0.5, max_tokens=6000)
            response = await _invoke_with_retry(llm, msgs)
            final_report = _clean_output(response.content)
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