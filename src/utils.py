import re
from pathlib import Path
from typing import Dict


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_doc_source_line(meta: Dict) -> str:
    file_name = meta.get("file_name", "unknown")
    page = meta.get("page", None)
    if page is None:
        return f"{file_name}"
    return f"{file_name} (page {page})"


def highlight_snippet(text: str, query: str, max_chars: int = 800) -> str:
    cleaned = text.strip().replace("\n", " ")
    if len(cleaned) <= max_chars:
        return _bold_query_terms(cleaned, query)

    terms = [t for t in re.split(r"\W+", query) if len(t) >= 3]
    if not terms:
        return cleaned[:max_chars] + "..."

    lowered = cleaned.lower()
    idx = -1
    for t in terms:
        idx = lowered.find(t.lower())
        if idx != -1:
            break

    if idx == -1:
        return _bold_query_terms(cleaned[:max_chars] + "...", query)

    start = max(idx - max_chars // 3, 0)
    end = min(start + max_chars, len(cleaned))
    window = cleaned[start:end]
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned) else ""
    return _bold_query_terms(prefix + window + suffix, query)


def _bold_query_terms(text: str, query: str) -> str:
    terms = sorted({t for t in re.split(r"\W+", query) if len(t) >= 3}, key=len, reverse=True)
    out = text
    for t in terms[:8]:
        out = re.sub(rf"(?i)\b({re.escape(t)})\b", r"**\1**", out)
    return out


def streamlit_global_css() -> str:
    return """
<style>
  .block-container { padding-top: 2rem; max-width: 1100px; }
  div[data-testid="stChatMessage"] { border-radius: 12px; }
  .stCaption { opacity: 0.85; }
</style>
"""
