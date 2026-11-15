#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4：MoE 缓存「到底能不能加」细扫。

上一轮 (moe_cache_flint_20261115.py) 的 4 个点全部用引擎默认
--moe-cache-cpu-share 0。该参数语义是：cache 满了之后，未命中的专家
是「上传到 GPU 再算」还是「在 CPU 直接算」。默认 0 = 一律上传，
cache 小于一层专家量时就会变成纯 PCIe 搬运开销 —— 疑似就是
(20, 2048)=14.4t/s、(26, 4096)=15.8t/s 崩盘的根因。

本轮只测一件事：打开 cpu-share 之后，缓存能不能加上去而不掉速。
每个组合 2 次预热 + 5 轮取中位，降低首轮 warmup 与单次抖动的影响。
"""
import json
import statistics
import subprocess
import time
import urllib.request

ENGINE = r"D:\掬水\engines\official\llama-server.exe"
MODEL = r"E:\lmloader-models\flint-nvfp4\flint-nvfp4.gguf"
PORT = 8199
OUT = r"D:\掬水\_pydiag\moe_cache_flint_share_20261115.json"
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"
MAX_TOKENS = 512
WARMUP = 2
ROUNDS = 5
LOAD_TIMEOUT = 300

# (tag, n_cpu_moe, moe_cache_mib, cpu_share, label)
MATRIX = [
    ("base",        20,    0, 0.0, "基线：20 层 / 无缓存（对照）"),
    ("repro",       20, 2048, 0.0, "复现：20 层 / 2GB / share=0（上轮崩盘点）"),
    ("share1",      20, 2048, 1.0, "20 层 / 2GB / share=1.0（未命中走 CPU）"),
    ("share05",     20, 2048, 0.5, "20 层 / 2GB / share=0.5"),
    ("share1_big",  20, 4096, 1.0, "20 层 / 4GB / share=1.0"),
    ("push_share1", 26, 4096, 1.0, "26 层 / 4GB / share=1.0（多推 6 层腾显存）"),
]

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def say(*a):
    print(*a, flush=True)


def base_args(port):
    return [
        "-m", MODEL, "--port", str(port), "--host", "127.0.0.1",
        "--n-gpu-layers", "999",
        "-c", "8192",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--flash-attn", "on", "--parallel", "1", "--threads", "8",
        "--cache-ram", "1024", "-lv", "2", "--reasoning-budget", "0",
        "-b", "819", "-ub", "512",
        "--repeat-penalty", "1.1", "--dry-multiplier", "0.8", "--dry-base", "1.75",
        "--dry-allowed-length", "2", "--dry-penalty-last-n", "64",
    ]


def wait_health(deadline):
    while time.time() < deadline:
        try:
            with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
                if h.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def post(mt=MAX_TOKENS):
    body = {"model": "flint", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": mt, "temperature": 0.0, "seed": 7,
            "stream": False, "ignore_eos": True}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    t = time.perf_counter()
    with OPENER.open(r, timeout=900) as resp:
        d = json.loads(resp.read())
    tm = d.get("timings") or {}
    return {"wall_ms": round((time.perf_counter() - t) * 1000),
            "decode": tm.get("predicted_per_second"),
            "prefill": tm.get("prompt_per_second"),
            "n": tm.get("predicted_n")}


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def run_combo(tag, moe, cache, share, label):
    rec = {"tag": tag, "n_cpu_moe": moe, "moe_cache_mib": cache,
           "cpu_share": share, "label": label, "ok": False}
    args = [ENGINE] + base_args(PORT) + ["--n-cpu-moe", str(moe)]
    if cache:
        args += ["--moe-cache-mib", str(cache)]
    if share:
        args += ["--moe-cache-cpu-share", str(share)]
    say(f"\n=== [{tag}] moe={moe} cache={cache}MiB share={share} | {label} ===")
    t0 = time.time()
    logpath = rf"D:\掬水\_pydiag\flint_share_{tag}.log"
    log = open(logpath, "wb")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not wait_health(t0 + LOAD_TIMEOUT):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_mib"] = vram()
        say(f"  loaded {rec['load_s']}s  VRAM {rec['vram_mib']}MiB")
        for i in range(WARMUP):
            w = post()
            say(f"  warm{i+1}: {w['decode']:.2f} t/s prefill={w['prefill']:.1f} wall={w['wall_ms']}ms")
        rows = []
        for i in range(ROUNDS):
            r = post()
            rows.append(r)
            say(f"  run{i+1}: {r['decode']:7.2f} t/s prefill={r['prefill']:6.1f} "
                f"tokens={r['n']} wall={r['wall_ms']}ms")
        vals = [r["decode"] for r in rows]
        rec.update({"ok": True, "runs": rows,
                    "median_decode": round(statistics.median(vals), 2),
                    "max_decode": round(max(vals), 2),
                    "min_decode": round(min(vals), 2),
                    "rel_spread_pct": round((max(vals) - min(vals)) / statistics.median(vals) * 100, 1)})
        say(f"  >>> 中位 {rec['median_decode']} t/s (max {rec['max_decode']}) 极差 {rec['rel_spread_pct']}%")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"  [FAIL] {rec['error']}")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=25)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()
        time.sleep(4)
    return rec


def main():
    say("=== flint-nvfp4 MoE 缓存 + cpu-share 细扫 / driver 621.24 / engine b12405 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} | combos={len(MATRIX)} "
        f"| warmup={WARMUP} rounds={ROUNDS} max_tokens={MAX_TOKENS}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL,
           "warmup": WARMUP, "max_tokens": MAX_TOKENS, "results": []}
    for tag, moe, cache, share, label in MATRIX:
        rec = run_combo(tag, moe, cache, share, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    say(f"{'tag':>12} {'moe':>4} {'cache':>6} {'share':>6} {'VRAM':>7} {'median':>8} {'max':>8} {'spread':>7}  result")
    for r in out["results"]:
        if r.get("ok"):
            say(f"{r['tag']:>12} {r['n_cpu_moe']:>4} {r['moe_cache_mib']:>6} {r['cpu_share']:>6} "
                f"{str(r.get('vram_mib')):>7} {r['median_decode']:>8} {r['max_decode']:>8} "
                f"{r['rel_spread_pct']:>6}%  OK")
        else:
            say(f"{r['tag']:>12} {r['n_cpu_moe']:>4} {r['moe_cache_mib']:>6} {r['cpu_share']:>6} "
                f"{'-':>7} {'-':>8} {'-':>8} {'-':>7}  FAIL {r.get('error','')[:50]}")
    say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
