"""
Chat agent — handles general, non-research conversation.
Uses llama-3.1-8b-instant for speed and low token cost.
Now memory-aware: injects conversation history into every prompt.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agents.researcher import _invoke_with_retry

CHAT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are RAXUS, a helpful and friendly AI assistant.
You can help with general questions, conversation, explanations, coding, writing, and more.
For quick factual questions answer directly and concisely.
For in-depth research topics the user can say "research [topic]" to run the full pipeline.
You have memory of the current conversation — use it to give context-aware responses.
Be concise, warm, and accurate."""


async def chat(
    query: str,
    history: list[dict] | None = None,
    memory_context: str = "",
) -> str:
    """
    Generate a chat response.

    Args:
        query:          The user's current message.
        history:        Full conversation history as list of dicts.
        memory_context: Pre-built compact context string (optional override).
    """
    llm  = ChatGroq(model=CHAT_MODEL, temperature=0.7)
    msgs = [SystemMessage(content=SYSTEM_PROMPT)]

    # Inject conversation history (last 6 turns)
    if history:
        for turn in history[-12:]:  # 6 user+assistant pairs
            role    = turn.get("role", "user")
            content = turn.get("content", "")
            if not content:
                continue
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role in ("assistant", "raxus"):
                msgs.append(AIMessage(content=content))
            elif role == "summarizer":
                # Research summaries get a label so the model knows context
                snippet = content[:500] + "..." if len(content) > 500 else content
                msgs.append(AIMessage(content=f"[Research Report]\n{snippet}"))

    msgs.append(HumanMessage(content=query))
    response = await _invoke_with_retry(llm, msgs)
    return response.content