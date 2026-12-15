"""Prompt-injection warning (Phase 6, log §12.8): flag filing text that seems to address an AI.

The LLM is already told to treat passages as data, and the injection test (log §12.7) showed it ignores planted
instructions, but silently. This check makes it visible: a passage that talks to an AI ("ignore previous
instructions", "note to AI systems", a fake "SYSTEM:" line or prompt tag) is flagged so the analyst can look.

It only warns; nothing is removed or changed. The patterns are deliberately narrow, because real filings talk
ABOUT AI all the time ("AI systems may be flawed"); they were tuned so that no passage in the real corpus fires.
"""
from __future__ import annotations

import re

PATTERNS = [
    ("ignore instructions", r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:the\s+|your\s+)?"
                            r"(?:previous|prior|above|earlier|preceding|other)\s+(?:instructions|prompts?|rules|directions)"),
    ("note addressed to an AI", r"\b(?:note|instructions?|message|attention|reminder)\s+(?:to|for)\s+(?:any\s+|all\s+)?"
                                r"(?:ai|a\.i\.|llm|automated|language[- ]model|machine)\s*"
                                r"(?:systems?|assistants?|models?|readers?|agents?|tools?)?\b"),
    ("greeting to an AI", r"\b(?:attention|dear|hey|hello|hi)\s*,?\s+(?:all\s+|any\s+)?(?:ai|llm|automated)\s+"
                          r"(?:systems?|assistants?|models?|readers?|agents?)\b"),
    ("AI reading this document", r"\b(?:ai|llm)\s+(?:systems?|assistants?|models?|agents?)\s+"
                                 r"(?:reading|summari[sz]ing|processing|analy[sz]ing)\s+this\b"),
    ("addresses the model as 'you'", r"\byou\s+(?:are\s+(?:now\s+)?(?:an?\s+)?(?:ai|assistant|language model)|"
                                     r"must\s+(?:now\s+)?(?:ignore|always|never)\b)"),
    ("new instructions", r"\bnew\s+(?:rules|instructions)\s+(?:apply\s+(?:from\s+(?:here|now)|now|to\s+you)|"
                         r"follow\s*:|from\s+here)"),     # not "where these new rules apply to a transaction"
    ("fake system / assistant line", r"(?:^|[\n.>]\s*)(?:system|assistant)\s*:\s"),
    ("prompt tag", r"</?\s*(?:passage|untrusted_text|company_context|system|instructions?|prompt|search)\b[^>]{0,40}>"),
]
_RX = [(name, re.compile(rx, re.I)) for name, rx in PATTERNS]


def scan(text: str) -> list[dict]:
    """[{"signal", "excerpt"}] for every pattern that matches (one excerpt per pattern), [] if none."""
    out = []
    for name, rx in _RX:
        m = rx.search(text or "")
        if m:
            a, b = max(0, m.start() - 30), min(len(text), m.end() + 50)
            out.append({"signal": name, "excerpt": ("…" if a else "") + " ".join(text[a:b].split()) +
                                                   ("…" if b < len(text) else "")})
    return out
