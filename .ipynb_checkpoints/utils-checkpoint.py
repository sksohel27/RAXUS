"""
Shared utilities for RAXUS.
Single source of truth for patterns used across multiple modules.
"""
import re

# ── Follow-up detection regex ─────────────────────────────────────────────────
# Matches vague follow-up phrases like "research it", "tell me more", "elaborate".
# Used in both main.py (_resolve_query) and agents/intent.py (Tier 0 routing).
# Update here only — both modules import this.
FOLLOWUP_RE = re.compile(
    r"^(yes\s*)?(do\s+)?(more\s+)?research (it|this|that|the same|about it|about that)"
    r"|^(tell me more|more details?|elaborate|expand|dig deeper)"
    r"|^(research|investigate|analyse|analyze) (it|this|that)[\s.!?]*$"
    r"|^(what about it|more on this|more on that)"
    r"|^yes[,.]?\s+(do\s+)?research",
    re.IGNORECASE,
)