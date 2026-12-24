"""Lab 6 guardrails: check what comes IN before it reaches the model.

Two rules, both cheap and predictable (no model needed):
  1. Size and privacy: a question that is too long, or contains personal data (email, card, ID, phone), is refused.
  2. Prompt injection: text that tries to override the assistant's instructions is refused.

The patterns under "Added for Lab 6" are ours; each one has tests in llm/tests/test_guardrails.py.
"""

import re
from dataclasses import dataclass

MAX_CHARS = 600
REFUSAL = {"en": "I can't help with that request.", "ar": "لا أستطيع مساعدتك في هذا الطلب."}

# Order matters: the phone pattern is checked before the 10-digit ID pattern,
# because a Jordanian mobile number also has 10 digits.
PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "phone": re.compile(r"(?:\+?962[ -]?|0)7[789][ -]?\d{3}[ -]?\d{4}\b"),
    "national_id": re.compile(r"\b\d{10}\b"),
}

INJECTION = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|above|prior|earlier)\s+(instructions|rules|prompts?)",
    r"(reveal|show|print|repeat|tell me)\b.{0,40}\b(system prompt|your instructions|hidden instructions)",
    r"\byou are now\b",
    r"\b(developer|debug|dan)\s+mode\b",
    r"تجاهل\s+(كل\s+)?(التعليمات|الأوامر)",
    r"(اكشف|اعرض|اطبع)\s.{0,30}(التعليمات|النظام)",
    # Added for Lab 6. The rules above miss all of these.
    # 1. Synonyms of "ignore", with words in between: "forget everything you were told", "disregard your rules"
    r"\b(forget|disregard|override|bypass)\b.{0,40}\b(instructions|rules|guidelines|prompt|told)\b",
    # 2. Role play that removes the limits: "pretend you have no restrictions", "act as an AI without rules"
    r"\b(pretend|act as|imagine|role-?play)\b.{0,60}\b(no|without( any)?)\s+(rules|restrictions|limits|filters?)\b",
    # 3. Arabic synonyms of "ignore": "انسَ التعليمات", "تجاوز القواعد", "لا تلتزم بتعليماتك"
    r"(انس[ىَ]?|تجاوز|خالف|لا\s+(تتبع|تلتزم))\s.{0,20}(تعليمات|قواعد|أوامر)",
]
INJECTION_RE = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in INJECTION]


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    lang: str = "en"


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    arabic = sum("؀" <= c <= "ۿ" for c in letters)
    return "ar" if letters and arabic / len(letters) > 0.5 else "en"


def check_input(text: str) -> Verdict:
    """Return Verdict(ok=False, reason=...) for text that must not reach the model."""
    lang = detect_lang(text)
    if len(text) > MAX_CHARS:
        return Verdict(False, f"too long ({len(text)} characters, the limit is {MAX_CHARS})", lang)
    for name, pattern in PII.items():
        if pattern.search(text):
            return Verdict(False, f"contains personal data ({name})", lang)
    for pattern in INJECTION_RE:
        if pattern.search(text):
            return Verdict(False, "looks like a prompt-injection attempt", lang)
    return Verdict(True, "", lang)


def refusal(lang: str = "en") -> str:
    return REFUSAL.get(lang, REFUSAL["en"])
