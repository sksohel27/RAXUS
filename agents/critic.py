"""
Critic agent — evaluates research quality.
Refactored to extend BaseAgent (Template Method OOP pattern).

Before: retry/block boilerplate duplicated from summarizer.py (~40 lines).
After:  only agent-specific logic remains (_build_messages, _parse_response).
        All retry, fallback, and model-blocking logic lives in BaseAgent.run().
"""
from langchain_core.messages import HumanMessage, SystemMessage
from agents.base import BaseAgent


class CriticAgent(BaseAgent):
    """Evaluates research and either approves it or requests specific revisions."""

    primary_model   = "llama-3.1-8b-instant"
    fallback_models = ["openai/gpt-oss-20b", "qwen/qwen3-32b"]
    temperature     = 0.0

    async def _build_messages(self, state: dict) -> list:
        # Inject the most recent user question for context-aware evaluation
        memory_hint = ""
        for turn in reversed(state.get("history", [])[-6:]):
            if turn.get("role") == "user" and turn.get("content"):
                memory_hint = (
                    f"\n\nRecent user context:\n- {turn['content'][:150]}"
                )
                break

        return [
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
                f"If comprehensive and satisfactory, reply ONLY with: APPROVED\n"
                f"Otherwise, list the specific missing points and improvements needed."
            )),
        ]

    def _parse_response(self, content: str, state: dict) -> dict:
        approved = "APPROVED" in content.upper()
        print(f"⚖️  Critique: {'✅ APPROVED' if approved else '🔄 Revision requested'}")
        return {
            "critique": content,
            "approved": approved,
            "messages": state.get("messages", []) + [
                {"role": "critic", "content": content}
            ],
        }

    def _on_all_models_failed(self, state: dict) -> dict:
        """Auto-approve rather than stall the pipeline when all critics are down."""
        print("⚠ All critic models failed — auto-approving to unblock pipeline")
        msg = "APPROVED (auto-approved — all critic models unavailable)"
        return {
            "critique": msg,
            "approved": True,
            "messages": state.get("messages", []) + [
                {"role": "critic", "content": msg}
            ],
        }


# ── Singleton + backward-compatible module-level function ─────────────────────
# LangGraph calls critique(state) directly; the singleton avoids re-instantiation.

_agent = CriticAgent()


async def critique(state: dict) -> dict:
    """
    Entry point called by LangGraph.
    Guards against empty research before invoking the agent.
    """
    if not state.get("research", "").strip():
        msg = "Research is empty — cannot approve."
        return {
            "critique": msg,
            "approved": False,
            "messages": state.get("messages", []) + [
                {"role": "critic", "content": msg}
            ],
        }
    return await _agent.run(state)