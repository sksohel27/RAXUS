"""
Intent classifier — four-tier keyword routing, LLM only as last resort.
Now memory-aware: uses conversation history to resolve follow-up queries.

Tier 0: Vague follow-up short-circuit      → research (no LLM)
Tier 1: Greeting / chitchat                → chat     (no LLM)
Tier 2: Deep research keywords             → research (no LLM)
Tier 3: Quick factual lookup               → chat     (no LLM)
Tier 4: Very short, no signal              → chat     (no LLM)
Tier 5: Long ambiguous query               → LLM decides

Fix (3): Removed bare "tell me about" and "explain" from deep research keywords.
Fix (5): FOLLOWUP_RE imported from utils.py (single source of truth).
Fix (memory): classify_intent now accepts optional history to detect topic continuity.
"""
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.researcher import _invoke_with_retry
from utils import FOLLOWUP_RE

CLASSIFIER_MODEL = "llama-3.1-8b-instant"

import re

_GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|howdy|sup|what'?s up|how are you|who are you"
    r"|what can you do|good morning|good afternoon|good evening"
    r"|thanks?|thank you|bye|goodbye|ok+|okay|yes|no|sure|cool|great|nice"
    r"|are you an ai|your name)\b",
    re.IGNORECASE,
)

_DEEP_RESEARCH_KEYWORDS = [
    "research", "analyse", "analyze", "investigate",
    "deep dive", "comprehensive", "in depth", "thorough", "detailed report",
    "explain how", "explain why", "explain what", "explain the",
    "how does", "how do", "how is", "how are",
    "why does", "why do", "why is", "why are", "why did",
    "what causes", "what is the impact", "what are the implications",
    "compare", "difference between", "similarities between",
    "pros and cons", "advantages and disadvantages", "benefits and drawbacks",
    "overview of", "history of", "future of", "evolution of", "state of",
    "impact of", "effect of", "implications of", "cause of",
    "relationship between", "connection between",
    "summarize", "summarise", "summary of",
    "literature review", "report on",
    "use cases", "applications of",
    "how to", "steps to", "guide to", "tutorial on",
    "what is the difference", "what are the types", "what are the",
    "get a job", "apply for", "interview", "hiring process", "career at",
    "job at", "work at", "join", "recruitment",
]

_QUICK_FACT_PATTERNS = [
    r"\bwhat (is the |are the )?date\b",
    r"\bwhen (is|was|are|were|did|does|do)\b",
    r"\bwhat (is|are|was|were) (the )?(date|time|day|year|month|capital|currency"
    r"|population|price|cost|score|result|winner|current|latest|status)\b",
    r"\bwho (is|was|are|were|won|leads|runs|heads|founded|invented|created"
    r"|wrote|directed|plays)\b",
    r"\bwhere (is|was|are|were)\b",
    r"\bhow (much|many|old|tall|long|far|fast|big|large|small|deep|wide|high)\b",
    r"\bwhat (country|city|state|place|language|religion|colour|color|flag"
    r"|currency|capital)\b",
    r"\bgive me (the )?(date|time|name|list|number|price|score|result|winner"
    r"|capital|phone|address)\b",
    r"\btell me (the )?(date|time|name|number|price|score|capital|phone)\b",
    r"\bwhat('?s| is) (the )?(current|latest|next|last|today'?s?)\b",
    r"\b(next|last|upcoming) (election|match|game|event|date|deadline)\b",
    r"\bscore (of|for|in)\b",
    r"\bprice (of|for)\b",
    r"\b(today'?s?|current|live) (date|time|price|rate|weather|temperature|score)\b",
    r"\bphone number\b",
    r"\bdate of birth\b",
    r"\bfounded (in|by)?\b",
    r"\bwho (is|was) (the )?(ceo|president|pm|prime minister|founder|owner"
    r"|director|head|chief)\b",
    r"\bwhat year\b",
    r"\bwhat time\b",
    r"\bwhat day\b",
]
_QUICK_FACT_RE = re.compile("|".join(_QUICK_FACT_PATTERNS), re.IGNORECASE)


def _is_followup(text: str) -> bool:
    return bool(FOLLOWUP_RE.search(text.strip()))


def _has_deep_keyword(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in _DEEP_RESEARCH_KEYWORDS)


def _is_quick_fact(text: str) -> bool:
    return bool(_QUICK_FACT_RE.search(text))


async def classify_intent(
    query: str,
    history: list[dict] | None = None,
) -> str:
    """
    Returns 'chat' or 'research'.

    Decision order:
      0. Vague follow-up ("research it", "tell me more") → research
      1. Obvious greeting (≤ 6 words)                    → chat
      2. Deep research keyword present                   → research
      3. Quick factual lookup pattern                    → chat
      4. Very short (≤ 5 words)                          → chat
      5. Long/ambiguous                                  → LLM decides

    Memory-aware: if history is provided, a follow-up on a research topic
    will still route to research even if the new message is phrased casually.
    """
    stripped   = query.strip()
    word_count = len(stripped.split())

    # Tier 0 — vague follow-up
    if _is_followup(stripped):
        print(f"🔗 Intent: RESEARCH (follow-up) — '{stripped[:60]}'")
        return "research"

    # Tier 1 — greeting / chitchat
    if _GREETING_RE.match(stripped) and word_count <= 6:
        print(f"🗨️  Intent: CHAT (greeting) — '{stripped[:60]}'")
        return "chat"

    # Tier 2 — deep research keyword
    if _has_deep_keyword(stripped):
        print(f"🔬 Intent: RESEARCH (keyword) — '{stripped[:60]}'")
        return "research"

    # Tier 3 — quick factual lookup
    if _is_quick_fact(stripped):
        # Memory check: if last topic was a research topic, prefer research
        if history:
            last_intents = [
                t.get("intent", "") for t in history[-4:]
                if t.get("intent")
            ]
            if "research" in last_intents:
                print(f"🔬 Intent: RESEARCH (context continuity) — '{stripped[:60]}'")
                return "research"
        print(f"⚡ Intent: CHAT (quick fact) — '{stripped[:60]}'")
        return "chat"

    # Tier 4 — very short, no signal
    if word_count <= 5:
        print(f"🗨️  Intent: CHAT (short) — '{stripped[:60]}'")
        return "chat"

    # Tier 5 — LLM fallback
    try:
        history_hint = ""
        if history:
            last_topics = [t.get("topic", "") for t in history[-4:] if t.get("topic")]
            if last_topics:
                history_hint = (
                    f"\nRecent conversation topics: {', '.join(last_topics[-3:])}"
                    f"\nUse this context to resolve ambiguous intent."
                )

        llm  = ChatGroq(model=CLASSIFIER_MODEL, temperature=0)
        msgs = [
            SystemMessage(content=(
                "You are a message router. Classify the user's message as either:\n"
                "'research' — needs deep analysis, multi-source investigation, "
                "detailed explanation of how/why something works, historical overview, "
                "comparison, job/career guidance, company information.\n"
                "'chat' — quick factual lookup (a date, a name, a score, a price), "
                "casual conversation, simple yes/no, one-sentence answer.\n"
                "When in doubt, choose 'research'.\n"
                "Reply with ONLY one word: research OR chat."
                + history_hint
            )),
            HumanMessage(content=stripped),
        ]
        response = await _invoke_with_retry(llm, msgs)
        label    = response.content.strip().lower()
        intent   = "research" if "research" in label else "chat"
        print(f"🤖 Intent: {intent.upper()} (LLM) — '{stripped[:60]}'")
        return intent
    except Exception as e:
        print(f"⚠ Classifier LLM failed ({e}), defaulting to research")
        return "research"