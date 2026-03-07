import re
from app.core.config import settings

# Lines that are artefacts of quoted email threads, not content
_RESIDUAL_PATTERNS = [
    re.compile(r"^>.*$", re.MULTILINE),  # quoted lines starting with >
    re.compile(r"^-{3,}.*$", re.MULTILINE),  # separator lines ---
    re.compile(r"^={3,}.*$", re.MULTILINE),  # separator lines ===
    re.compile(r"\S+@\S+\.\S+"),  # email addresses
    re.compile(r"^From:.*$", re.MULTILINE),  # residual From: headers
    re.compile(r"^Subject:.*$", re.MULTILINE),  # residual Subject: headers
    re.compile(r"\s{2,}", re.MULTILINE),  # collapse whitespace runs
]


# Apply all regex filter for a single string
def clean_text(text: str) -> str:
    for pattern in _RESIDUAL_PATTERNS:
        text = pattern.sub(" ", text)

    text = text.strip()
    return text


def truncate(text: str) -> str:
    if len(text) <= settings.MAX_DOC_LENGTH:
        return text
    truncated = text[: settings.MAX_DOC_LENGTH]
    last_space = truncated.rfind(" ")
    return truncated[:last_space] if last_space > 0 else truncated


def process_document(text: str) -> str | None:
    text = clean_text(text)
    return truncate(text)
