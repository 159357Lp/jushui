#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对巡测中显示「下降」的三个模型做高轮次补测，区分真实退化与两轮采样噪声。

判定纪律：预热 2 次（大模型首轮冷启会污染结果），正式 5 轮，
同时输出中位 / 极差 / 相对极差(%)。相对极差 > 15% 时明确标注「不稳定，
中位不足以代表」，不给结论性 delta。
"""
import json
import os
import statistics
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8900"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = "写一段关于秋天的散文，意境优美一些，大约200字。"
OUT = r"D:\掬水\_pydiag\recheck_slow3_20261115.json"

TARGETS = [
    ("Qwen3.8-27B-NVFP4-MTP-LOW.gguf", 128, 5),
    ("local_model.gguf", 128, 5),
    ("flint-nvfp4.gguf", 128, 5),
]


def say(*a):
    print(*a, flush=True)


def req(method, path, body=None, timeout=600):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with OPENER.open(r, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", "ignore")) if raw else {}


def unload(name):
    q = urllib.parse.quote(name, safe="")
    try:
        req("POST", f"/api/models/unload?model_name={q}", timeout=120)
    except Exception:
        pass


def measure(name, max_tokens, rounds):
    say(f"\n=== {name}  rounds={rounds} ===")
    rec = {"model": name, "ok": False}
    try:
        t0 = time.time()
        req("POST", "/api/models/load", {"model_name": name, "keep_previous": False}, timeout=600)
        inst = None
        for _ in range(120):
            d = req("GET", "/api/models/loaded", timeout=10)
            hit = [x for x in d.get("loaded", [])
                   if x.get("model", {}).get("name") == name]
            if hit:
                port = hit[0].get("port")
                try:
                    with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=5) as h:
                        if h.status == 200:
                            inst = hit[0]
                            break
                except Exception:
                    pass
            time.sleep(2)
        if inst is None:
            raise RuntimeError("NOT_LOADED")
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_mib"] = inst.get("memory", {}).get("vram", {})
        rec["gpu_layers"] = inst.get("gpu_layers")
        say(f"  load {rec['load_s']}s vram={rec['vram_mib']} layers={rec['gpu_layers']}")

        def once():
            body = {"model": name, "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": max_tokens, "temperature": 0.0, "seed": 7,
                    "stream": False}
            pre = time.time()
            d = req("POST", "/v1/chat/completions", body, timeout=600)
            tm = d.get("timings") or {}
            return {"decode": tm.get("predicted_per_second"),
                    "prefill": tm.get("prompt_per_second"),
                    "n": tm.get("predicted_n"),
                    "wall": round(time.time() - pre, 2)}

        warms = []
        for i in range(2):
            w = once()
            warms.append(w)
            say(f"  [warm {i+1}/2] {w['decode']} t/s wall={w['wall']}s")
        rows = []
        for i in range(rounds):
            r = once()
            rows.append(r)
            say(f"  [run {i+1}/{rounds}] {r['decode']:7.2f} t/s  prefill={r['prefill']}  "
                f"tokens={r['n']}  wall={r['wall']}s")
            time.sleep(1.5)
        vals = [r["decode"] for r in rows]
        pf = [r["prefill"] for r in rows if r["prefill"]]
        med = statistics.median(vals)
        spread = (max(vals) - min(vals)) / med * 100 if med else 0
        rec.update({"ok": True, "warms": warms, "runs": rows,
                    "median_decode": round(med, 2),
                    "min_decode": round(min(vals), 2),
                    "max_decode": round(max(vals), 2),
                    "rel_spread_pct": round(spread, 1),
                    "median_prefill": round(statistics.median(pf), 2) if pf else None,
                    "stable": spread <= 15})
        say(f"  >>> 中位 {med:.2f} t/s  (min {min(vals):.2f} / max {max(vals):.2f})  "
            f"相对极差 {spread:.1f}%  {'稳定' if spread <= 15 else '不稳定'}")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"  [FAIL] {rec['error']}")
    finally:
        unload(name)
    return rec


def main():
    say("=== 三个「下降」模型高轮次补测 / driver 621.24 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        rs = json.load(OPENER.open(BASE + "/api/models/run-stats?recent=200", timeout=30))
        hist = {m["model_name"]: {"median": m["median"]["decode_tps"],
                                  "high": m["high"]["decode_tps"]} for m in rs["models"]}
    except Exception as e:
        say(f"[baseline] WARN {e}")
        hist = {}
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
    for name, mx, rounds in TARGETS:
        rec = measure(name, mx, rounds)
        rec["hist"] = hist.get(name)
        out["results"][name] = rec
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    for name, r in out["results"].items():
        if r.get("ok"):
            h = r.get("hist") or {}
            say(f"{name:<46} {r['median_decode']:7.2f} t/s  "
                f"极差 {r['rel_spread_pct']:5.1f}%  {'稳定' if r['stable'] else '不稳定'}  "
                f"历史中位 {h.get('median')} 历史最高 {h.get('high')}")
        else:
            say(f"{name:<46} FAIL {r.get('error')}")
    say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
