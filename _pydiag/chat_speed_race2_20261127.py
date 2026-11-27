"""Probe: does the GUI's FINAL speed poll lose the race against the engine?

Previous probe (chat_speed_race) was flawed: its tight polling loop found
tg_final first, so the "GUI final-poll" simulation ran long afterwards and
always saw the value. That measured the wrong thing.

The GUI's real sequence is:
  1. SSE stream ends -> the GUI fires ONE final poll immediately
  2. that poll is an HTTP GET to the backend
  3. meanwhile the engine's ``req#N done`` line lands on stderr and the
     backend's stderr reader must parse it and publish it via /api/models/loaded

If (3) loses, the GUI's final poll sees NO metrics and — per
``_poll_generation_stats`` — pops ``_stats`` off the message, so the footer
disappears entirely: no speed at all.

This probe does exactly what the GUI does: ONE GET right at stream end, no
prior polling. Repeat many times to get the loss rate.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

HOST = "http://127.0.0.1:8900"
MODEL = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"


def _get(path: str, timeout: float = 10.0):
    req = urllib.request.Request(f"{HOST}{path}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _metrics():
    loaded = _get("/api/models/loaded")
    entry = next(
        (e for e in loaded.get("loaded", [])
         if e.get("model", {}).get("name") == MODEL),
        None,
    )
    return (entry or {}).get("metrics") or {}


def main() -> int:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    lost = 0
    for r in range(rounds):
        req = urllib.request.Request(
            f"{HOST}/v1/chat/completions",
            data=json.dumps({
                "model": MODEL,
                "messages": [{"role": "user", "content": "数到50"}],
                "max_tokens": 120,
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=180)
        for raw in resp:
            if raw.decode("utf-8", "replace").strip() == "data: [DONE]":
                break
        # --- the GUI's single final poll, immediately, nothing before it ---
        m = _metrics()
        has = any(k in m for k in ("prompt_tokens", "gen_tokens", "tg_final"))
        if not has:
            lost += 1
        print(f"round {r:2d}: final-poll keys={sorted(m.keys())}  "
              f"footer_kept={has}")
    print(f"\nfooter LOST in {lost}/{rounds} rounds "
          f"({lost / rounds * 100:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
