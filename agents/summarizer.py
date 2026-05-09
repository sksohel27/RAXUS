"""
Summarizer agent — produces the final polished report.
Refactored to extend BaseAgent (Template Method OOP pattern).

Before: retry/block boilerplate duplicated from critic.py (~35 lines).
After:  only agent-specific logic remains (_build_messages, _parse_response).
        max_tokens=6000 is declared as a class variable, handled by BaseAgent._make_llm().
"""
from langchain_core.messages import HumanMessage, SystemMessage
from agents.base import BaseAgent


def _clean_output(text: str, max_chars: int = 12000) -> str:
    """
    Truncate to max_chars, then strip any repetition loop at the tail.
    Detects when a short pattern (10-60 chars) repeats 5+ consecutive times
    and cuts the output just before the loop starts.
    """
    text = text[:max_chars]
    for pattern_len in range(10, 60):
        tail  = text[-(pattern_len * 6):]
        chunk = tail[:pattern_len]
        if chunk and tail.count(chunk) >= 5:
            loop_start = text.rfind(chunk, 0, len(text) - pattern_len * 5)
            if loop_start > len(text) // 2:
                text = text[:loop_start].rstrip()
                print(f"⚠ Repetition loop detected and trimmed (pattern: {repr(chunk[:20])}...)")
                break
    return text


class SummarizerAgent(BaseAgent):
    """Produces a structured, deeply-explained final research report."""

    primary_model   = "llama-3.3-70b-versatile"
    fallback_models = ["openai/gpt-oss-20b", "qwen/qwen3-32b", "llama-3.1-8b-instant"]
    temperature     = 0.5
    max_tokens      = 6000   # handled by BaseAgent._make_llm()

    async def _build_messages(self, state: dict) -> list:
        intent_note = ""
        user_questions = [
            t.get("content", "") for t in (state.get("history", []) or [])[-8:]
            if t.get("role") == "user" and t.get("content")
        ]
        if user_questions:
            intent_note = (
                "\n\nUser's conversation context (shape the report to address their actual needs):\n"
                + "\n".join(f"- {q[:200]}" for q in user_questions[-4:])
            )

        return [
            SystemMessage(content=(
                "You are an expert research writer producing detailed, thorough reports. "
                "Your goal is DEPTH and CLARITY — every section must be properly explained, "
                "not just listed. Follow these rules strictly:\n"
                "- Use ## for main sections, ### for subsections\n"
                "- Every point must have 2-4 sentences of explanation — no bare bullet lists\n"
                "- Use **bold** for key terms and explain what they mean in context\n"
                "- Use tables only when comparing multiple items; always add prose explanation after\n"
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
                f"Explain the topic's origin, history, or setting in detail.\n\n"
                f"## [Main Topic Sections — use as many ## sections as needed]\n"
                f"Each section: clear heading, 1-2 intro sentences, 2-4 sentences per point, "
                f"real examples/data, ### subsections where needed.\n\n"
                f"## Key Takeaways\n"
                f"5-7 bullet points, each 2-3 sentences explaining WHY it matters.\n\n"
                f"## Recommendations / Next Steps (if applicable)\n"
                f"Practical, specific advice with reasoning.\n\n"
                f"## Further Reading (if applicable)\n"
                f"3-5 resources with one-sentence descriptions.\n\n"
                f"IMPORTANT: Every section must be fully written out. "
                f"Do not use placeholder text or abbreviate any section."
            )),
        ]

    def _parse_response(self, content: str, state: dict) -> dict:
        report = _clean_output(content)
        print(f"📋 Final report generated ({len(report)} chars)")
        return {
            "final_report": report,
            "messages":     state.get("messages", []) + [
                {"role": "summarizer", "content": report}
            ],
        }

    def _on_all_models_failed(self, state: dict) -> dict:
        """Return raw research rather than crashing the pipeline."""
        print("⚠ All summarizer models failed — returning raw research as final report")
        raw = state.get("research", "No research available.")
        return {
            "final_report": raw,
            "messages":     state.get("messages", []) + [
                {"role": "summarizer", "content": raw}
            ],
        }


# ── Singleton + backward-compatible module-level function ─────────────────────

_agent = SummarizerAgent()


async def summarize(state: dict) -> dict:
    """Entry point called by LangGraph."""
    return await _agent.run(state)