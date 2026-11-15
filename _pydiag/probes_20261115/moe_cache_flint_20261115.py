#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4 的 MoE 专家 GPU 缓存扫描。

flint 是 47 层全 MoE / 256 experts（每次激活 6 个）/ 专家权重 21.3GB，
lmloader 自动分层解出 --n-cpu-moe 20。和 local_model 同一个机制：
专家留在内存、GPU 只缓存热点。参数与产品当前启动命令行逐字一致，
只叠加 --n-cpu-moe / --moe-cache-mib 两个变量。
"""
import json
import statistics
import subprocess
import time
import urllib.request

ENGINE = r"D:\掬水\engines\official\llama-server.exe"
MODEL = r"E:\lmloader-models\flint-nvfp4\flint-nvfp4.gguf"
PORT = 8199
OUT = r"D:\掬水\_pydiag\moe_cache_flint_20261115.json"
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"
MAX_TOKENS = 512
ROUNDS = 3
LOAD_TIMEOUT = 300

MATRIX = [
    (20, 0, "基线：自动解出的 20 层，无专家缓存"),
    (20, 2048, "20 层 + 2GB 专家缓存"),
    (26, 4096, "26 层 + 4GB 专家缓存"),
    (32, 6144, "32 层 + 6GB 专家缓存"),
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


def run_combo(moe, cache, label):
    rec = {"n_cpu_moe": moe, "moe_cache_mib": cache, "label": label, "ok": False}
    args = [ENGINE] + base_args(PORT) + ["--n-cpu-moe", str(moe)]
    if cache:
        args += ["--moe-cache-mib", str(cache)]
    say(f"\n=== moe={moe} cache={cache}MiB | {label} ===")
    t0 = time.time()
    log = open(rf"D:\掬水\_pydiag\moe_flint_{moe}_{cache}.log", "wb")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not wait_health(t0 + LOAD_TIMEOUT):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=15)
            rec["vram_mib"] = int(out.stdout.strip().splitlines()[0])
        except Exception:
            rec["vram_mib"] = None
        say(f"  loaded {rec['load_s']}s  VRAM {rec['vram_mib']}MiB")
        w = post()
        say(f"  warmup {w['decode']:.2f} t/s tokens={w['n']}")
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
    say("=== flint-nvfp4 MoE 缓存扫描 / driver 621.24 / engine b12405 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} | combos={len(MATRIX)} "
        f"| max_tokens={MAX_TOKENS} rounds={ROUNDS}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL,
           "max_tokens": MAX_TOKENS, "results": []}
    for moe, cache, label in MATRIX:
        rec = run_combo(moe, cache, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    say(f"{'moe':>4} {'cache':>6} {'VRAM':>7} {'median':>8} {'max':>8} {'spread':>7}  result")
    for r in out["results"]:
        if r.get("ok"):
            say(f"{r['n_cpu_moe']:>4} {r['moe_cache_mib']:>6} {str(r.get('vram_mib')):>7} "
                f"{r['median_decode']:>8} {r['max_decode']:>8} {r['rel_spread_pct']:>6}%  OK")
        else:
            say(f"{r['n_cpu_moe']:>4} {r['moe_cache_mib']:>6} {'-':>7} {'-':>8} {'-':>8} {'-':>7}  "
                f"FAIL {r.get('error','')[:60]}")
    say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
