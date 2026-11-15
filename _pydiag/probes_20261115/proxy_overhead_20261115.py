"""代理链开销对比：直连引擎 8100 vs 经 lmloader 8900。

分别测非流式（整体延迟 + 引擎自报 decode 速度）与流式（TTFT、总时长、
首尾间隔），交替执行以抵消缓存/顺序误差。只读探测。
"""
from __future__ import annotations

import json
import statistics
import time
import urllib.request

MODEL = "zhishu-router-0.5b-v3b-f16.gguf"
PROMPT = "用三句话说明什么是显存带宽。"
MAX_TOKENS = 128
ROUNDS = 5

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, body, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=timeout) as r:
        raw = r.read()
    return (time.perf_counter() - t0) * 1000, raw


def stream(url, body, timeout=180):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    last = None
    gaps = []
    with OPENER.open(req, timeout=timeout) as r:
        for line in r:
            s = line.decode("utf-8", "replace").strip()
            if not s.startswith("data:"):
                continue
            payload = s[5:].strip()
            if payload == "[DONE]":
                break
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000
            chunks += 1
            now = time.perf_counter()
            if last is not None:
                gaps.append((now - last) * 1000)
            last = now
    return {
        "ttft_ms": round(ttft or -1, 1),
        "total_ms": round((time.perf_counter() - t0) * 1000, 1),
        "chunks": chunks,
        "gap_p50_ms": round(statistics.median(gaps), 2) if gaps else 0,
        "gap_p95_ms": round(sorted(gaps)[int(len(gaps) * 0.95) - 1], 2) if gaps else 0,
    }


def body(stream_flag):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream_flag,
    }


targets = {
    "direct-8100": "http://127.0.0.1:8100/v1/chat/completions",
    "proxy-8900": "http://127.0.0.1:8900/v1/chat/completions",
}

print("=== 非流式（占位预热 1 + 交替 5 轮）===")
non = {k: [] for k in targets}
for k, u in targets.items():
    post(u, body(False))
for i in range(ROUNDS):
    for k, u in targets.items():
        ms, raw = post(u, body(False))
        d = json.loads(raw)
        t = d.get("timings") or {}
        non[k].append({
            "wall_ms": ms,
            "decode_tps": round(t.get("predicted_per_second") or 0, 2),
            "prefill_tps": round(t.get("prompt_per_second") or 0, 2),
            "n_pred": t.get("predicted_n"),
        })
for k, rows in non.items():
    print(f"{k:<12} wall p50={statistics.median(r['wall_ms'] for r in rows):7.1f}ms "
          f"min={min(r['wall_ms'] for r in rows):7.1f}ms | "
          f"decode p50={statistics.median(r['decode_tps'] for r in rows):7.2f} t/s | "
          f"prefill p50={statistics.median(r['prefill_tps'] for r in rows):7.1f} t/s")
over_wall = (statistics.median(r["wall_ms"] for r in non["proxy-8900"])
             - statistics.median(r["wall_ms"] for r in non["direct-8100"]))
over_dec = (statistics.median(r["decode_tps"] for r in non["direct-8100"])
            - statistics.median(r["decode_tps"] for r in non["proxy-8900"]))
print(f"代理额外耗时 Δwall = {over_wall:+.1f} ms | Δdecode = {over_dec:+.2f} t/s")

print("\n=== 流式（交替 3 轮）===")
strm = {k: [] for k in targets}
for i in range(3):
    for k, u in targets.items():
        strm[k].append(stream(u, body(True)))
for k, rows in strm.items():
    print(f"{k:<12} TTFT p50={statistics.median(r['ttft_ms'] for r in rows):7.1f}ms "
          f"total p50={statistics.median(r['total_ms'] for r in rows):8.1f}ms "
          f"chunks p50={statistics.median(r['chunks'] for r in rows):4.0f} "
          f"gap p50={statistics.median(r['gap_p50_ms'] for r in rows):5.2f}ms "
          f"gap p95={statistics.median(r['gap_p95_ms'] for r in rows):5.2f}ms")

out = {"model": MODEL, "nonstream": non, "stream": strm}
with open(r"D:\掬水\_pydiag\proxy_overhead_20261115.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nsaved proxy_overhead_20261115.json")
