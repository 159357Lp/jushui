#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coder390「60 t/s 回得去吗」复测。

DB 里同参数的三次记录：
  11-05 23:22  60.13 t/s  pt=20    gen=2184
  11-13 00:25  58.79 t/s  pt=1615  gen=122
  11-15 20:16  48.47 t/s  pt=4     gen=128
三次的 env_json 内存布局逐字相同（weights 11816.92 / kv 863.5 / recurrent 448.88
/ compute 681.9），参数命令行也一致 —— 唯一变量是「生成多长」。
所以本轮不用改配置，先用不同生成长度复现，再单变量扫 spec_draft_n_max。
"""
import json
import statistics
import subprocess
import sys
import time
import urllib.request

ENGINE = r"D:\掬水\engines\official\llama-server.exe"
MODEL = r"E:\Qwen3.8-27B-Coder390-EfficientThink-Q2LynnStyle-MTP\Qwen3.8-27B-Coder390-EfficientThink-Q2LynnStyle-MTP.gguf"
MMPROJ = r"E:\Qwen3.8-27B-Coder390-EfficientThink-Q2LynnStyle-MTP\mmproj-Qwen3.8-27B-Q8_0.gguf"
PORT = 8199
OUT = r"D:\掬水\_pydiag\coder390_recheck_20261115.json"
PROMPT = "你是资深程序员。请解释什么是闭包，并举一个 Python 例子，说明它和普通函数的区别，最后总结使用场景。"
LOAD_TIMEOUT = 400

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def say(*a):
    print(*a, flush=True)


def base_args(port, spec_max):
    return [
        "-m", MODEL, "--port", str(port), "--host", "127.0.0.1",
        "--n-gpu-layers", "999", "-c", "40000",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--flash-attn", "on", "--parallel", "1", "--threads", "16",
        "--cache-ram", "1024", "-lv", "4", "--reasoning-budget", "0",
        "-b", "2048", "-ub", "512",
        "--mmproj", MMPROJ,
        "--repeat-penalty", "1.1", "--dry-multiplier", "0.8", "--dry-base", "1.75",
        "--dry-allowed-length", "2", "--dry-penalty-last-n", "64",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(spec_max),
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


def post(mt):
    body = {"model": "coder390", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": mt, "temperature": 0.0, "seed": 7,
            "stream": False, "ignore_eos": True}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    t = time.perf_counter()
    with OPENER.open(r, timeout=1800) as resp:
        d = json.loads(resp.read())
    tm = d.get("timings") or {}
    return {"wall_ms": round((time.perf_counter() - t) * 1000),
            "decode": tm.get("predicted_per_second"),
            "prefill": tm.get("prompt_per_second"),
            "n": tm.get("predicted_n"),
            "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def run_combo(tag, spec_max, plan, label):
    """plan = [(max_tokens, rounds), ...] 同一进程内依次执行。"""
    rec = {"tag": tag, "spec_draft_max": spec_max, "label": label, "ok": False, "phases": []}
    args = [ENGINE] + base_args(PORT, spec_max)
    say(f"\n=== [{tag}] spec_draft_n_max={spec_max} | {label} ===")
    t0 = time.time()
    log = open(rf"D:\掬水\_pydiag\coder390_{tag}.log", "wb")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not wait_health(t0 + LOAD_TIMEOUT):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_mib"] = vram()
        say(f"  loaded {rec['load_s']}s  VRAM {rec['vram_mib']}MiB")
        w = post(256)
        say(f"  warmup {w['decode']:.2f} t/s n={w['n']}")
        for mt, rounds in plan:
            rows = []
            for i in range(rounds):
                r = post(mt)
                rows.append(r)
                say(f"  gen{mt} run{i+1}: {r['decode']:7.2f} t/s prefill={r['prefill']:7.1f} "
                    f"n={r['n']} draft={r['draft_n']}/{r['draft_acc']} wall={r['wall_ms']}ms")
            vals = [x["decode"] for x in rows]
            ph = {"max_tokens": mt, "runs": rows,
                  "median_decode": round(statistics.median(vals), 2),
                  "max_decode": round(max(vals), 2),
                  "min_decode": round(min(vals), 2)}
            rec["phases"].append(ph)
            say(f"  >>> gen{mt}: 中位 {ph['median_decode']} (max {ph['max_decode']})")
        rec["ok"] = True
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        say(f"  [FAIL] {rec['error']}")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()
        time.sleep(5)
    return rec


def main():
    say("=== Coder390 60t/s 复现 / engine b12405 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    plan = [
        ("spec2_long", 2, [(512, 5), (2048, 1)], "spec=2 复刻历史参数，长生成"),
        ("spec3_long", 3, [(512, 3)], "spec=3 加大 MTP draft 深度"),
        ("spec1_long", 1, [(512, 3)], "spec=1 最浅 draft（对照）"),
    ]
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, spec_max, pl, label in plan:
        rec = run_combo(tag, spec_max, pl, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    for r in out["results"]:
        if not r.get("ok"):
            say(f"{r['tag']:>12} spec={r['spec_draft_max']} FAIL {r.get('error','')[:50]}")
            continue
        for ph in r["phases"]:
            say(f"{r['tag']:>12} spec={r['spec_draft_max']} gen={ph['max_tokens']:>5} "
                f"median={ph['median_decode']:>7} max={ph['max_decode']:>7} min={ph['min_decode']:>7}")
    say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
