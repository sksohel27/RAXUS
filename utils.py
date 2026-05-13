import re

FOLLOWUP_RE = re.compile(
    r"\b("
    r"research\s+it|research\s+that|research\s+this|research\s+more"
    r"|tell\s+me\s+more|more\s+details?|more\s+info(?:rmation)?"
    r"|elaborate|expand\s+on\s+(it|that|this)|dig\s+deeper"
    r"|go\s+deeper|go\s+further|more\s+on\s+(it|that|this)"
    r"|explain\s+(it|that|this)\s+more|more\s+about\s+(it|that|this)"
    r"|yes\s+(?:do\s+)?research|yes\s+look\s+it\s+up"
    r"|find\s+out\s+more|learn\s+more"
    r"|and\s+(?:also\s+)?(?:research|look\s+(?:into|up))\s+(it|that|this)"
    r")\b",
    re.IGNORECASE,
)