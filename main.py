"""
RAXUS — Main entry point.

Orchestrates:
  • Intent classification (chat vs research)
  • Query resolution  (follow-ups → concrete topic via memory)
  • Memory management (UnifiedMemory: in-process + optional Redis)
  • Chat agent        (fast conversational responses)
  • Research pipeline (multi-model → critic → summarizer)

Memory is keyed by session_id.  When running as a CLI, the session_id
defaults to "default".  When running as an API, each client supplies its own.

Fix (memory): All agents now receive full conversation history.
Fix (context): _resolve_query uses memory to turn "how to get a job at LTIMindtree"
               into a well-formed research topic rather than a generic response.
Fix (fallback): multi-tier model fallback in researcher.py.
"""
import asyncio
import os
import uuid

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from agents.intent     import classify_intent
from agents.chat       import chat
from agents.memory     import get_memory
from agents.researcher import _invoke_with_retry
from graph.workflow    import build_workflow, ResearchState
from utils             import FOLLOWUP_RE

RESOLVER_MODEL = "llama-3.1-8b-instant"


# ── Query resolver ────────────────────────────────────────────────────────────

async def _resolve_query(
    query: str,
    history: list[dict] | None,
    session_id: str = "default",
) -> str:
    """
    If the query is a vague follow-up ("research it", "tell me more"),
    use memory + LLM to produce the concrete topic to research.

    Fix (4): prefers the SHORT user message from history, not the long
             assistant response, to avoid feeding bloated context to the LLM.
    """
    if not FOLLOWUP_RE.search(query.strip()):
        return query  # Not a follow-up — pass through unchanged

    if not history:
        # Try to get last topic from memory store
        memory = get_memory()
        last_topic = await memory.get_last_topic(session_id)
        if last_topic:
            return f"{query} about {last_topic}"
        return query  # No context — return as-is

    # Prefer the most recent user message (short, < 300 chars)
    context_turns = []
    for turn in reversed(history[-8:]):
        role    = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user" and content and len(content) <= 300:
            context_turns.insert(0, f"User: {content}")
            break  # Just the most recent short user message

    # Fallback: use assistant's first 200 chars if no short user message
    if not context_turns:
        for turn in reversed(history[-6:]):
            role    = turn.get("role", "")
            content = turn.get("content", "")
            if role in ("assistant", "raxus", "summarizer") and content:
                context_turns.insert(0, f"Assistant: {content[:200]}...")
                break

    if not context_turns:
        return query

    context_str = "\n".join(context_turns)

    try:
        llm  = ChatGroq(model=RESOLVER_MODEL, temperature=0)
        msgs = [
            SystemMessage(content=(
                "You resolve vague follow-up queries into specific research topics.\n"
                "Given recent conversation context and a follow-up message, "
                "output ONLY the specific, concrete research query — "
                "no explanation, no preamble, just the query string."
            )),
            HumanMessage(content=(
                f"Recent conversation:\n{context_str}\n\n"
                f"Follow-up message: '{query}'\n\n"
                f"What specific topic should be researched? "
                f"Output only the research query."
            )),
        ]
        response = await _invoke_with_retry(llm, msgs)
        resolved = response.content.strip().strip('"').strip("'")
        print(f"🔗 Resolved follow-up: '{query}' → '{resolved}'")
        return resolved
    except Exception as e:
        print(f"⚠ Query resolver failed ({e}), using original query")
        return query


# ── Topic extractor (for memory tagging) ─────────────────────────────────────

async def _extract_topic(query: str) -> str:
    """
    Extract a short topic label (≤ 5 words) from the query for memory tagging.
    Uses a simple heuristic first; LLM only for complex queries.
    """
    words = query.strip().split()
    # Simple heuristic: strip common question words
    stopwords = {
        "what", "how", "why", "when", "where", "who", "is", "are", "was",
        "were", "do", "does", "did", "can", "could", "should", "would",
        "tell", "me", "about", "explain", "describe", "give", "show",
        "research", "analyse", "analyze", "the", "a", "an", "to", "for",
        "of", "in", "on", "at", "by", "with",
    }
    topic_words = [w for w in words if w.lower() not in stopwords]
    if topic_words:
        return " ".join(topic_words[:5])
    return " ".join(words[:5])


# ── Main pipeline ─────────────────────────────────────────────────────────────

async def run_pipeline(
    query: str,
    session_id: str = "default",
) -> str:
    """
    Full pipeline:
      1. Load memory for this session
      2. Classify intent (chat or research)
      3. Resolve follow-up queries using memory
      4. Route to chat agent or research pipeline
      5. Store turn in memory
      6. Return response

    Args:
        query:      The user's message.
        session_id: Unique session identifier (per user/conversation).

    Returns:
        The assistant's response string.
    """
    memory   = get_memory()
    history  = await memory.get_history(session_id)

    # Classify intent — pass history for context-aware routing
    intent = await classify_intent(query, history=history)

    # Resolve vague follow-ups using memory
    resolved_query = await _resolve_query(query, history, session_id)

    # Extract topic for memory tagging
    topic = await _extract_topic(resolved_query)

    # Store user turn in memory
    await memory.add_turn(
        session_id=session_id,
        role="user",
        content=query,
        intent=intent,
        topic=topic,
    )

    # ── Chat branch ──────────────────────────────────────────────────────────
    if intent == "chat":
        print(f"🗨️  Chat: '{resolved_query[:60]}'")
        response = await chat(
            query=resolved_query,
            history=history,
        )
        await memory.add_turn(
            session_id=session_id,
            role="assistant",
            content=response,
            intent="chat",
            topic=topic,
        )
        return response

    # ── Research branch ──────────────────────────────────────────────────────
    print(f"🔬 Research: '{resolved_query[:60]}'")

    initial_state: ResearchState = {
        "query":         resolved_query,
        "research":      "",
        "critique":      "",
        "approved":      False,
        "final_report":  "",
        "messages":      [],
        "iteration":     0,
        "model_outputs": [],
        "history":       history,   # pass full memory to all agents
    }

    workflow     = build_workflow()
    app          = workflow.compile()
    final_state  = await app.ainvoke(initial_state)
    final_report = final_state.get("final_report", "")

    if not final_report:
        final_report = final_state.get("research", "Research completed but no report generated.")

    # Store research result in memory
    await memory.add_turn(
        session_id=session_id,
        role="summarizer",
        content=final_report,
        intent="research",
        topic=topic,
    )

    return final_report


# ── CLI entry point ───────────────────────────────────────────────────────────

async def main():
    """Interactive CLI for RAXUS with persistent session memory."""
    session_id = str(uuid.uuid4())[:8]
    print(f"\n🤖 RAXUS — Multi-Agent Research Assistant")
    print(f"   Session: {session_id}")
    print(f"   Models:  Groq (Llama, Mixtral, Gemma) + Google Gemini + Ollama")
    print(f"   Memory:  {'Redis' if os.getenv('REDIS_URL') else 'In-process'}")
    print(f"   Type 'quit' to exit, 'clear' to reset memory\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye"):
            print("👋 Goodbye!")
            break

        if user_input.lower() == "clear":
            memory = get_memory()
            await memory.clear(session_id)
            print("🧹 Memory cleared.\n")
            continue

        if user_input.lower() == "history":
            memory  = get_memory()
            history = await memory.get_history(session_id)
            print(f"\n📜 Session history ({len(history)} turns):")
            for i, turn in enumerate(history[-10:], 1):
                role    = turn.get("role", "?")
                content = turn.get("content", "")[:80]
                topic   = turn.get("topic", "")
                print(f"  {i}. [{role}] {content}... (topic: {topic})")
            print()
            continue

        print()
        response = await run_pipeline(user_input, session_id=session_id)
        print(f"RAXUS:\n{response}\n")


if __name__ == "__main__":
    asyncio.run(main())