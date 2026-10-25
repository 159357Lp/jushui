"""Ollama-compatible ``keep_alive`` parsing.

Ollama lets every request decide how long *that* model stays resident:

* absent            → the server default (``OLLAMA_KEEP_ALIVE``, 5 minutes)
* ``0``             → unload immediately after the response
* negative (``-1``) → no idle timeout; stays until evicted or explicitly unloaded
* number            → seconds (``300``)
* duration string   → ``"30s"`` / ``"5m"`` / ``"1h"`` / ``"1h30m"`` (combinable)

The parser is deliberately pure: the API routes turn a ``ValueError`` into a
400, and the unit tests pin every accepted shape without touching a model.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Union

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ns|us|ms|s|m|h|d)")
_UNIT_SECONDS = {
    "ns": 1e-9,
    "us": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}

PINNED = math.inf
"""Returned for a negative keep_alive: no idle timeout, not "locked in VRAM"."""


def parse_keep_alive(value: Union[None, int, float, str]) -> Optional[float]:
    """Return seconds-from-last-activity, ``PINNED``, or ``None`` for default.

    ``None`` means "the caller did not say" — the server default applies. That
    is different from ``0``, which explicitly unloads after the response.
    """
    if value is None:
        return None

    if isinstance(value, bool):  # bool is an int subclass; Ollama has no such form
        raise ValueError("keep_alive 不能是布尔值")

    if isinstance(value, (int, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            raise ValueError(f"非法的 keep_alive: {value!r}")
        if number == 0:
            return 0.0
        return PINNED if number < 0 else number

    text = str(value).strip()
    if not text:
        raise ValueError("keep_alive 不能为空字符串")

    negative = text.startswith("-")
    body = text[1:].strip() if negative else text
    if not body:
        raise ValueError(f"非法的 keep_alive: {value!r}")

    # Plain number in a string ("300", "5.5", "-1") behaves like the numeric form.
    try:
        number = float(body)
    except ValueError:
        number = None
    if number is not None:
        if number == 0:
            return 0.0
        return PINNED if negative or number < 0 else number

    # Duration string. Ollama accepts Go-style durations; the common subset is
    # unit pairs, optionally signed.
    total = 0.0
    consumed = 0
    for match in _DURATION.finditer(body):
        if match.start() != consumed:
            raise ValueError(f"非法的 keep_alive 时长: {value!r}")
        total += float(match.group(1)) * _UNIT_SECONDS[match.group(2)]
        consumed = match.end()
    if consumed != len(body) or consumed == 0:
        raise ValueError(f"非法的 keep_alive 时长: {value!r}")
    if negative:
        return PINNED
    return 0.0 if total == 0 else total
