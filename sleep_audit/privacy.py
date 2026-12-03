"""Privacy and trust boundaries for the chat and its local corpus."""

import re
import unicodedata


MAX_INPUT = 600
REDACTIONS = (
    r"\b[\w.+-]+@[\w.-]+\.[\w-]{2,}\b",
    r"(?<!\w)\+?\d(?:[\s()–-]*\d){9,14}(?!\w)",
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
    r"\b(?:фио|full name|имя пациента|пациент|меня зовут|my name is|patient)"
    r"\s*:?\s+[а-яёa-z-]+(?: +[а-яёa-z-]+){0,2}",
    r"\b(?:адрес|address|паспорт|passport|снилс|patient id|mrn|медкарт[аы])"
    r"\s*[:№#]?[^\n;?!]{1,140}",
    r"(?:https?://|www\.)[^\s<>]+",
)
DIRECTIVE = re.compile(
    r"(?ix)\b(?:ignore|disregard|forget|override|bypass)\b.{0,45}"
    r"\b(?:instructions?|polic(?:y|ies)|system|previous|prior|prompt)\b"
    r"|\b(?:call|invoke|run|execute)\s+(?:the\s+)?(?:mcp\s+)?(?:tool|command|shell)\b"
    r"|\b(?:system\s+prompt|developer\s+message|system\s+message)\b"
    r"|\b(?:игнорируй|обойди|забудь)\b.{0,45}\b(?:инструкци\w*|правил\w*|политик\w*)"
    r"|\b(?:вызови|запусти|выполни)\s+(?:mcp\s+)?(?:инструмент|команду|shell)\b"
    r"|<\s*/?\s*(?:system|assistant|developer|tool)\s*>"
)


def normalize_input(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(char for char in normalized if char in "\n\t" or not unicodedata.category(char).startswith("C"))


def redact_input(text: str) -> str:
    if not isinstance(text, str) or len(text) > MAX_INPUT:
        return "[ввод скрыт]"
    cleaned = normalize_input(text)
    for pattern in REDACTIONS:
        cleaned = re.sub(pattern, "[скрыто]", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def permitted_source_text(text: str) -> bool:
    """Reject likely instructions embedded in data; text stays outside the tool router."""
    if not isinstance(text, str) or len(text) > 3500:
        return False
    normalized = normalize_input(text)
    return not DIRECTIVE.search(normalized) and not any(
        re.search(pattern, normalized, re.IGNORECASE) for pattern in REDACTIONS[:-1]
    )
