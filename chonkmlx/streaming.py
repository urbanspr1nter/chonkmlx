# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Pure streaming parsers shared by the HTTP server and tests.

Mistral tool-call format in generated text:
    [TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]...
"""
from __future__ import annotations

TOOL_PREFIX = "[TOOL_CALLS]"
ARGS_MARKER = "[ARGS]"


def partial_marker_suffix_len(text: str, marker: str = TOOL_PREFIX) -> int:
    """Length of the longest suffix of text that is a proper prefix of marker."""
    max_n = min(len(text), len(marker) - 1)
    for n in range(max_n, 0, -1):
        if text.endswith(marker[:n]):
            return n
    return 0


def scan_json_object(text: str, start: int):
    """Scan a JSON object starting at `start` (must point at '{').

    Returns (end_index_exclusive, closed). If the object is incomplete, end is
    len(text) and closed is False. String/escape awareness matches the full
    parser used by the server.
    """
    if start < 0 or start >= len(text) or text[start] != "{":
        return start, False
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return i + 1, True
    return len(text), False


def tool_calls_partial(text: str) -> list[dict]:
    """Parse complete and in-progress Mistral tool calls from accumulated text.

    Returns a list of dicts: {"name": str, "args": str, "closed": bool}.
    A call is reported once its name is terminated by [ARGS]; args starts empty
    and grows as JSON object characters arrive.
    """
    calls: list[dict] = []
    pos = 0
    while True:
        i = text.find(TOOL_PREFIX, pos)
        if i < 0:
            break
        j = text.find(ARGS_MARKER, i + len(TOOL_PREFIX))
        if j < 0:
            break
        name = text[i + len(TOOL_PREFIX):j].strip()
        k = text.find("{", j + len(ARGS_MARKER))
        if k < 0:
            calls.append({"name": name, "args": "", "closed": False})
            break
        end, closed = scan_json_object(text, k)
        calls.append({"name": name, "args": text[k:end], "closed": closed})
        if not closed:
            break
        pos = end
    return calls
