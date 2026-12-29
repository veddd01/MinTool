"""MCP server providing regex search, word counting, and case conversion."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("text_utils", instructions="Regex search, word counting, and text case conversions.")

_MAX_PATTERN_LEN = 300
_MAX_TEXT_LEN = 200_000
_MAX_OUTPUT_CHARS = 100_000
_REGEX_TIMEOUT_SECONDS = 2.0

_REGEX_WORKER = """
import json, re, sys
payload = json.loads(sys.stdin.read())
try:
    compiled = re.compile(payload["pattern"])
except re.error as exc:
    print(json.dumps({"error": f"Invalid regular expression: {exc}"}))
    sys.exit(2)
matches = []
truncated = False
max_matches = payload["max_matches"]
max_output_chars = payload["max_output_chars"]
used_chars = 0
for match in compiled.finditer(payload["text"]):
    if len(matches) >= max_matches:
        truncated = True
        break
    # Pre-check raw span lengths before materializing strings or serializing JSON.
    span_est = match.end() - match.start()
    for idx in range(1, compiled.groups + 1):
        s, e = match.span(idx)
        if s >= 0:
            span_est += e - s
    if span_est > max_output_chars or (matches and used_chars + span_est > max_output_chars):
        truncated = True
        break
    entry = {
        "match": match.group(0),
        "start": match.start(),
        "end": match.end(),
        "groups": list(match.groups()),
    }
    # Second safeguard: JSON escaping can expand raw characters beyond span_est.
    entry_size = len(json.dumps(entry))
    if matches and used_chars + entry_size > max_output_chars:
        truncated = True
        break
    if entry_size > max_output_chars:
        truncated = True
        break
    matches.append(entry)
    used_chars += entry_size
print(json.dumps({"matches": matches, "truncated": truncated}))
"""


def _split_words(text: str) -> list[str]:
    """Split text into word tokens handling camelCase, snake_case, kebab-case, and whitespace."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [tok for tok in re.split(r"[\s_\-]+", spaced.strip()) if tok]


@mcp.tool()
def regex_search(text: str, pattern: str, max_matches: int = 50) -> dict[str, Any]:
    """Search text with a regular expression and return matched strings with span offsets."""
    if not pattern:
        raise ValueError("Pattern must not be empty.")
    if len(pattern) > _MAX_PATTERN_LEN:
        raise ValueError(f"Pattern exceeds maximum length of {_MAX_PATTERN_LEN} characters.")
    if len(text) > _MAX_TEXT_LEN:
        raise ValueError(f"Text exceeds maximum length of {_MAX_TEXT_LEN} characters.")
    if max_matches < 1 or max_matches > 500:
        raise ValueError("max_matches must be between 1 and 500.")

    payload = json.dumps(
        {
            "pattern": pattern,
            "text": text,
            "max_matches": max_matches,
            "max_output_chars": _MAX_OUTPUT_CHARS,
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _REGEX_WORKER],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_REGEX_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Regex execution timed out after {_REGEX_TIMEOUT_SECONDS}s."
        ) from exc

    if proc.returncode not in (0, 2):
        raise RuntimeError(proc.stderr.strip() or "Regex worker failed unexpectedly.")
    if not proc.stdout.strip():
        raise RuntimeError("Regex worker exited without producing output.")

    data = json.loads(proc.stdout)
    if "error" in data:
        raise ValueError(data["error"])

    matches = data["matches"]
    return {
        "pattern": pattern,
        "count": len(matches),
        "truncated": data["truncated"],
        "matches": matches,
    }


@mcp.tool()
def word_count(text: str) -> dict[str, int]:
    """Count words, unique words, characters, and lines in the provided text."""
    words = re.findall(r"\b\w+\b", text)
    lines = text.splitlines() if text else []
    return {
        "words": len(words),
        "unique_words": len({w.lower() for w in words}),
        "chars": len(text),
        "chars_no_spaces": sum(1 for ch in text if not ch.isspace()),
        "lines": len(lines),
    }


@mcp.tool()
def convert_case(
    text: str,
    mode: Literal["lower", "upper", "title", "snake", "camel", "kebab"],
) -> dict[str, str]:
    """Convert text to lower, upper, title, snake_case, camelCase, or kebab-case."""
    if mode == "lower":
        result = text.lower()
    elif mode == "upper":
        result = text.upper()
    elif mode == "title":
        result = text.title()
    elif mode == "snake":
        result = "_".join(w.lower() for w in _split_words(text))
    elif mode == "kebab":
        result = "-".join(w.lower() for w in _split_words(text))
    elif mode == "camel":
        parts = _split_words(text)
        result = "" if not parts else parts[0].lower() + "".join(p.capitalize() for p in parts[1:])
    else:
        raise ValueError(f"Unsupported case mode: '{mode}'")
    return {"mode": mode, "result": result}


if __name__ == "__main__":
    mcp.run(transport="stdio")
