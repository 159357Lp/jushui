#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4：1536MiB 档的 A/B 交替复核。

上一轮 1536MiB 中位 64.19 / max 67.32，高于基线 58.68 约 10%，但极差 47%
（10 轮里有一个 37.06 的谷值）。可能真收益，也可能是干扰噪声。
这里用 A/B/A/B 交替顺序消除时间漂移，每轮同时记录 SM 时钟与温度，
以便把异常轮次归因到掉频而不是机制。
"""
import json
import statistics
import subprocess
import sys
import time

sys.path.insert(0, r"D:\掬水\_pydiag")
import moe_cache_flint_share_20261115 as m  # noqa: E402

OUT = r"D:\掬水\_pydiag\moe_cache_flint_ab_20261115.json"
m.ROUNDS = 8
m.WARMUP = 2

SEQ = [
    ("A1_base", 20, 0, "A/基线 第 1 轮"),
    ("B1_c1536", 20, 1536, "B/1536MiB 第 1 轮"),
    ("A2_base", 20, 0, "A/基线 第 2 轮"),
    ("B2_c1536", 20, 1536, "B/1536MiB 第 2 轮"),
]


def gpu_state():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        p = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"clk": int(p[0]), "temp": int(p[1]), "vram": int(p[2]), "util": int(p[3])}
    except Exception:
        return {}


def run(tag, moe, cache, label):
    rec = {"tag": tag, "n_cpu_moe": moe, "moe_cache_mib": cache,
           "label": label, "ok": False, "runs": []}
    args = [m.ENGINE] + m.base_args(m.PORT) + ["--n-cpu-moe", str(moe)]
    if cache:
        args += ["--moe-cache-mib", str(cache)]
    m.say(f"\n=== [{tag}] moe={moe} cache={cache}MiB | {label} ===")
    t0 = time.time()
    log = open(rf"D:\掬水\_pydiag\flint_ab_{tag}.log", "wb")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not m.wait_health(t0 + m.LOAD_TIMEOUT):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        st = gpu_state()
        rec["vram_mib"] = st.get("vram")
        m.say(f"  loaded {rec['load_s']}s  VRAM {st.get('vram')}MiB clk={st.get('clk')}MHz temp={st.get('temp')}C")
        for i in range(m.WARMUP):
            w = m.post()
            m.say(f"  warm{i+1}: {w['decode']:.2f} t/s")
        for i in range(m.ROUNDS):
            r = m.post()
            st = gpu_state()
            r.update(st)
            rec["runs"].append(r)
            m.say(f"  run{i+1}: {r['decode']:7.2f} t/s prefill={r['prefill']:6.1f} "
                  f"wall={r['wall_ms']:>6}ms clk={st.get('clk')}MHz temp={st.get('temp')}C "
                  f"vram={st.get('vram')}MiB")
        vals = [r["decode"] for r in rec["runs"]]
        rec.update({"ok": True,
                    "median_decode": round(statistics.median(vals), 2),
                    "mean_decode": round(statistics.mean(vals), 2),
                    "max_decode": round(max(vals), 2),
                    "min_decode": round(min(vals), 2),
                    "rel_spread_pct": round((max(vals) - min(vals)) / statistics.median(vals) * 100, 1)})
        m.say(f"  >>> 中位 {rec['median_decode']} / 均值 {rec['mean_decode']} t/s 极差 {rec['rel_spread_pct']}%")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        m.say(f"  [FAIL] {rec['error']}")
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
    m.say("=== flint-nvfp4 A/B 交替：base vs cache=1536MiB / 8 轮 ===")
    m.say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, moe, cache, label in SEQ:
        rec = run(tag, moe, cache, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    m.say("\n=== 汇总 ===")
    for r in out["results"]:
        if r.get("ok"):
            m.say(f"{r['tag']:>10} cache={r['moe_cache_mib']:>5} median={r['median_decode']:>7} "
                  f"mean={r['mean_decode']:>7} max={r['max_decode']:>7} min={r['min_decode']:>7} "
                  f"spread={r['rel_spread_pct']}%")
        else:
            m.say(f"{r['tag']:>10} FAIL {r.get('error','')[:60]}")
    m.say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
