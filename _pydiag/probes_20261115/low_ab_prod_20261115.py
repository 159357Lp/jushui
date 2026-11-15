#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产品路径 A/B：27B-LOW 的 n_gpu_layers 58 vs 59。

探针直起引擎测 58→20.0 / 59→23.5，但走产品 API（8900->8100）只有 21.3，
差 9%。必须确认这 9% 是 HTTP/额外参数造成的，还是探针条件与产品不一致，
否则改配置就是在无证据的情况下动生产。
"""
import json
import statistics
import time
import urllib.request

MGMT = "http://127.0.0.1:8900"
BACK = "http://127.0.0.1:8100"
MODEL = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def say(*a):
    print(*a, flush=True)


def req(url, data=None, timeout=400, method=None):
    d = json.dumps(data).encode() if data is not None else None
    r = urllib.request.Request(url, data=d,
                               headers={"Content-Type": "application/json"},
                               method=method or ("POST" if d else "GET"))
    with OP.open(r, timeout=timeout) as resp:
        return json.loads(resp.read())


def set_ngl(v):
    return req(f"{MGMT}/api/models/{urllib.parse.quote(MODEL)}/config", {"n_gpu_layers": v})


def unload():
    try:
        req(f"{MGMT}/api/models/unload?model_name={urllib.parse.quote(MODEL)}", {}, method="POST")
    except Exception as e:
        say("  unload note:", e)


def load():
    t = time.time()
    req(f"{MGMT}/api/models/load", {"model_name": MODEL, "keep_previous": False}, timeout=500)
    say(f"  loaded in {time.time() - t:.1f}s")


def call(mt=512):
    body = {"model": "low", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": mt, "temperature": 0.0, "seed": 7,
            "stream": False, "ignore_eos": True}
    t = time.perf_counter()
    d = req(f"{BACK}/v1/chat/completions", body, timeout=900)
    tm = d.get("timings") or {}
    return round((time.perf_counter() - t) * 1000), round(tm.get("predicted_per_second") or 0, 2), tm.get("predicted_n")


def measure(ngl, rounds=4):
    say(f"\n=== 产品路径 ngl={ngl} ===")
    unload()
    time.sleep(3)
    r = set_ngl(ngl)
    say(f"  config now n_gpu_layers={r['config'].get('n_gpu_layers')}")
    load()
    w, tps, n = call()      # 首轮含 CUDA 图编译，丢弃
    say(f"  warmup {tps:.2f} t/s n={n} wall={w}ms")
    vals = []
    for i in range(rounds):
        w, tps, n = call()
        vals.append(tps)
        say(f"  run{i+1}: {tps:7.2f} t/s n={n} wall={w}ms")
    med = round(statistics.median(vals), 2)
    say(f"  >>> ngl={ngl} 中位 {med} (max {max(vals)} min {min(vals)})")
    return {"ngl": ngl, "vals": vals, "median": med}


def main():
    import urllib.parse  # noqa: F401
    say("=== 27B-LOW 产品路径 A/B：58 vs 59 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out = []
    for ngl in (58, 59):
        out.append(measure(ngl))
        with open(r"D:\掬水\_pydiag\low_ab_prod_20261115.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    for r in out:
        say(f"  ngl={r['ngl']} median={r['median']} vals={r['vals']}")
    say("\n保持 ngl=59（脚本最后一步已写回）")


if __name__ == "__main__":
    import urllib.parse
    main()
