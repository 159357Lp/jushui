"""Probe: is one SSE delta == one token for NInfer?

If yes, the GUI can compute an exact live t/s from what it already counts,
with zero engine-specific stderr parsing. If no, that shortcut is a lie and
we must not use it.
"""
from __future__ import annotations

import json
import time
import urllib.request

HOST = "http://127.0.0.1:8900"
MODEL = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"


def main() -> int:
    req = urllib.request.Request(
        f"{HOST}/v1/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": "写一段 500 字的中文说明，讲清楚交流电和直流电的区别。"}],
            "max_tokens": 900,
            "stream": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    deltas = 0
    chars = 0
    multi = 0
    resp = urllib.request.urlopen(req, timeout=180)
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            continue
        body = line[6:]
        if body.strip() == "[DONE]":
            break
        try:
            obj = json.loads(body)
        except Exception:
            continue
        ch = obj.get("choices") or [{}]
        piece = (ch[0].get("delta") or {}).get("content") or ""
        if piece:
            deltas += 1
            chars += len(piece)
            if len(piece) > 1:
                multi += 1
    elapsed = time.time() - t0
    print(f"SSE content deltas = {deltas}, chars = {chars}, "
          f"multi-char pieces = {multi}, wall = {elapsed:.2f}s")

    time.sleep(0.3)
    with urllib.request.urlopen(f"{HOST}/api/models/loaded", timeout=10) as r:
        loaded = json.loads(r.read().decode("utf-8"))
    for e in loaded.get("loaded", []):
        if (e.get("model") or {}).get("name") == MODEL:
            m = e.get("metrics") or {}
            print("engine gen_tokens =", m.get("gen_tokens"),
                  " tg_final =", m.get("tg_final"))
            gen = m.get("gen_tokens")
            if gen:
                print(f"ratio delta/token = {deltas / gen:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
