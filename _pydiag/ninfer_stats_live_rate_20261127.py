"""Probe: can /stats counters give an accurate LIVE decode rate?

`counters.committed_decode_tokens` and
`host_work.work_class_seconds.decode_device_wait` are cumulative. Their ratio
over a short window should match the engine's own per-request `decode X tok/s`
from the `req#N done` line. If it does, the chat footer can show a truthful
live number instead of a 5 s window that straddles the request boundary.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request

API = "http://127.0.0.1:8900"
ENG = "http://127.0.0.1:8100"
MODEL = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"

samples: list[tuple[float, int, float, int]] = []
stop = threading.Event()


def poller() -> None:
    while not stop.is_set():
        try:
            with urllib.request.urlopen(f"{ENG}/stats", timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
            tok = d["counters"]["committed_decode_tokens"]
            dw = d["host_work"]["work_class_seconds"]["decode_device_wait"]
            run = d["requests"]["running"]
            samples.append((time.time(), tok, dw, run))
        except Exception:
            pass
        time.sleep(0.25)


def main() -> int:
    t = threading.Thread(target=poller, daemon=True)
    t.start()
    time.sleep(0.5)

    t0 = time.time()
    req = urllib.request.Request(
        f"{API}/v1/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": "写一段 500 字的中文说明，讲清楚交流电和直流电的区别。"}],
            "max_tokens": 900,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        r.read()
    time.sleep(0.8)
    stop.set()

    print(f"request wall = {time.time() - t0:.2f}s, samples = {len(samples)}")
    # rolling 2s rate from counters, device-time based
    print(" t     run  cum_tok  cum_dwait  rate(2s)")
    for ts, tok, dw, run in samples:
        window = [(a, b, c) for (a, b, c, _r) in samples if ts - a <= 2.0]
        if len(window) >= 2:
            t_a, tok_a, dw_a = window[0]
            rate = (tok - tok_a) / (dw - dw_a) if dw - dw_a > 0.05 else None
            rate_s = f"{rate:7.1f}" if rate else "    -  "
        else:
            rate_s = "    -  "
        print(f"{ts - t0:6.2f} {run:4d} {tok:8d} {dw:10.3f} {rate_s}")

    # ground truth from the done line (parsed by the backend into metrics)
    with urllib.request.urlopen(f"{API}/api/models/loaded", timeout=10) as r:
        loaded = json.loads(r.read().decode("utf-8"))
    for e in loaded.get("loaded", []):
        if (e.get("model") or {}).get("name") == MODEL:
            m = e.get("metrics") or {}
            print("\nengine done line: gen_tokens =", m.get("gen_tokens"),
                  " tg_final =", m.get("tg_final"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
