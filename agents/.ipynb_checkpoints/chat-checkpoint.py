"""
Chat agent — handles general, non-research conversation.
Uses llama-3.1-8b-instant for speed and low token cost.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from agents.researcher import _invoke_with_retry

CHAT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are RAXUS, a helpful and friendly AI assistant.
You can help with general questions, conversation, explanations, coding, writing, and more.
For quick factual questions answer directly and concisely.
For in-depth research topics the user can say "research [topic]" to run the full pipeline.
Be concise, warm, and accurate."""


async def chat(query: str, history: list[dict] | None = None) -> str:
    llm  = ChatGroq(model=CHAT_MODEL, temperature=0.7)
    msgs = [SystemMessage(content=SYSTEM_PROMPT)]

    if history:
        for turn in history[-6:]:
            role    = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role in ("assistant", "raxus"):
                msgs.append(AIMessage(content=content))

    msgs.append(HumanMessage(content=query))
    response = await _invoke_with_retry(llm, msgs)
    return response.content