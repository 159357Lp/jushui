#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配置回归复核：从 DB 里读产品当前启动参数，只替换单个变量做 A/B。

审计发现两处「改了参数但可能改错方向」的地方：

1) local_model：当前 ncmoe=33 + moe_cache_mib=8192 只在 gen 512-1023 有记录
   (136.73)。同 gen 桶下 ncmoe=33 无 cache 只有 44.03，而 ncmoe=16 无 cache
   在 gen>=1024 有 82.22 —— 说明「多推层」本身是掉速的，全靠 cache 补回来。
   那么长生成（>=1024）时 cache 命中率是否还撑得住？必须直接测。

2) Qwen3.8-27B-NVFP4-MTP-LOW：现 ngl=58，但历史 gen128-255 桶里
   ngl=62→27.28 / ngl=60→25.58 / ngl=58→16.81，ngl=62 快 62%。
   怀疑「66 挤爆显存→降到 58」改对了方向但停早了两步。

做法：args 直接从 model_run_stats 最近一条取，逐字复刻产品命令行，只替换被测变量。
"""
import json
import statistics
import sqlite3
import subprocess
import sys
import time
import urllib.request

DB = r"D:\掬水\lmloader\lmloader.db"
ENGINE = r"D:\掬水\engines\official\llama-server.exe"
PORT = 8199
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def say(*a):
    print(*a, flush=True)


def load_args(model):
    c = sqlite3.connect(DB)
    r = c.execute("""select args_json from model_run_stats
                     where model_name=? order by id desc limit 1""", (model,)).fetchone()
    c.close()
    if not r:
        raise SystemExit(f"no args for {model}")
    return _absolutize(json.loads(r[0]))


def _absolutize(args):
    """DB 里的模型路径是相对 lmloader 目录的，探针 cwd 在项目根，必须还原成绝对路径。"""
    import os
    bases = [r"D:\掬水\lmloader", r"D:\掬水"]
    out = list(args)
    for i, a in enumerate(out[:-1]):
        if a in ("-m", "--mmproj"):
            p = out[i + 1]
            if os.path.isabs(p):
                continue
            for b in bases:
                cand = os.path.join(b, p)
                if os.path.exists(cand):
                    out[i + 1] = cand
                    break
            else:
                raise SystemExit(f"model not found: {p}")
    return out


def retarget(args, port):
    out = list(args)
    for i, a in enumerate(out):
        if a == "--port" and i + 1 < len(out):
            out[i + 1] = str(port)
    return out


def replace_flag(args, flag, value):
    out = list(args)
    for i, a in enumerate(out):
        if a == flag:
            if value is None:
                del out[i:i + 2]
            else:
                out[i + 1] = str(value)
            return out
    if value is not None:
        out += [flag, str(value)]
    return out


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


def post(model_tag, mt):
    body = {"model": model_tag, "messages": [{"role": "user", "content": PROMPT}],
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
            "n": tm.get("predicted_n")}


def vram():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15)
        return int(o.stdout.strip().splitlines()[0])
    except Exception:
        return None


def run_case(tag, model_tag, args, plan, label, load_timeout=400):
    rec = {"tag": tag, "label": label, "ok": False, "phases": [],
           "flags": {k: v for k, v in zip(args[::2], args[1::2]) if k.startswith("--") or k in ("-b", "-ub", "-c")}}
    say(f"\n=== [{tag}] {label} ===")
    say(f"  args: {' '.join(args)[:300]}")
    t0 = time.time()
    log = open(rf"D:\掬水\_pydiag\cfg_{tag}.log", "wb")
    proc = subprocess.Popen([ENGINE] + args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not wait_health(t0 + load_timeout):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_mib"] = vram()
        say(f"  loaded {rec['load_s']}s  VRAM {rec['vram_mib']}MiB")
        w = post(model_tag, 256)
        say(f"  warmup {w['decode']:.2f} t/s n={w['n']}")
        for mt, rounds in plan:
            rows = []
            for i in range(rounds):
                r = post(model_tag, mt)
                rows.append(r)
                say(f"    gen{mt} run{i+1}: {r['decode']:7.2f} t/s n={r['n']} wall={r['wall_ms']}ms")
            vals = [x["decode"] for x in rows]
            ph = {"max_tokens": mt, "runs": rows,
                  "median": round(statistics.median(vals), 2),
                  "max": round(max(vals), 2), "min": round(min(vals), 2)}
            rec["phases"].append(ph)
            say(f"  >>> gen{mt} 中位 {ph['median']} (max {ph['max']})")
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
    which = sys.argv[1] if len(sys.argv) > 1 else "local"
    out_path = rf"D:\掬水\_pydiag\cfg_regression_{which}_20261115.json"
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "which": which, "results": []}

    if which == "local":
        model = "local_model.gguf"
        base = retarget(load_args(model), PORT)
        say("=== local_model 配置回归复核：33 层+8GB cache 在长生成下是否还成立 ===")
        say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
        cases = [
            ("local_cur512", base, [(512, 3)], "当前配置 33层+8192 cache / gen=512"),
            ("local_cur2048", base, [(2048, 3)], "当前配置 33层+8192 cache / gen=2048"),
            ("local_no16_2048", replace_flag(replace_flag(base, "--moe-cache-mib", None),
                                             "--n-cpu-moe", 16),
             [(2048, 3)], "对照：16 层 / 无 cache / gen=2048"),
        ]
        tag_model = "local"
    else:
        model = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
        base = retarget(load_args(model), PORT)
        say("=== Qwen3.8-27B-NVFP4-MTP-LOW：ngl 58 / 60 / 62 对比 ===")
        say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
        cases = [
            ("low_ngl58", base, [(512, 3)], "ngl=58（当前）"),
            ("low_ngl60", replace_flag(base, "--n-gpu-layers", 60), [(512, 3)], "ngl=60"),
            ("low_ngl62", replace_flag(base, "--n-gpu-layers", 62), [(512, 3)], "ngl=62"),
            ("low_ngl62_2048", replace_flag(base, "--n-gpu-layers", 62), [(2048, 2)], "ngl=62 / gen=2048"),
        ]
        tag_model = "low"

    for tag, args, plan, label in cases:
        rec = run_case(tag, tag_model, args, plan, label)
        out["results"].append(rec)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    say("\n=== 汇总 ===")
    for r in out["results"]:
        if not r.get("ok"):
            say(f"{r['tag']:>18} FAIL {r.get('error','')[:60]}")
            continue
        for ph in r["phases"]:
            say(f"{r['tag']:>18} gen={ph['max_tokens']:>5} median={ph['median']:>7} "
                f"max={ph['max']:>7} min={ph['min']:>7}")
    say(f"\njson={out_path}")


if __name__ == "__main__":
    main()
