#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`--cache-ram` 到底吃显存还是吃内存？—— 决定规划器该不该从 VRAM 预算里扣它。

现状：`plan_offload` 把 `cache_ram_mb`（默认 1024）当成"加载后还会在卡上长的一块"，
直接从显存预算里扣掉。27B-LOW 在 15516MB 空闲下因此解出 -ngl 63（2 层留 CPU），
实测 46.41 t/s；而 -ngl 66 全量是 64.69 t/s。**差 28% 全押在这 1024MB 上。**

引擎 `--help` 只说 "set the maximum cache size in MiB"，没写落在哪一侧。
本探针直接量：ngl=66 加载后记基线显存，再灌 5 条**互不相同**的长 prompt 把
prompt 缓存填到上限，逐条记 `cache state: N prompts, X MiB` 与 nvidia-smi 占用。

  * 若 cache state 涨到几百 MB 而 VRAM 纹丝不动 → 缓存在内存，规划器扣错了侧；
  * 若 VRAM 跟着涨 → 现状正确，63 就是这台机器上的真实上限。

    py -3.12 _pydiag/cache_ram_occupancy_20261116.py
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "probes_20261115"))
import cfg_regression_20261115 as m  # noqa: E402

MODEL = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
OUT = os.path.join(HERE, "cache_ram_occupancy_20261116.json")
LOG = os.path.join(HERE, "cache_ram_occupancy_20261116.log")
RE_CACHE = re.compile(r"cache state:\s*(\d+)\s+prompts,\s*([0-9.]+)\s*MiB")
FILLERS = ["秋天", "电缆", "母线槽", "深圳", "逆变器"]


def vram():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=15)
    return int(o.stdout.strip().splitlines()[0])


def read_cache_state():
    """日志里最后一条 cache state → (prompts, MiB)。"""
    try:
        raw = open(LOG, "rb").read().decode("utf-8", "replace")
    except OSError:
        return None
    hits = RE_CACHE.findall(raw)
    if not hits:
        return None
    n, mib = hits[-1]
    return {"prompts": int(n), "mib": float(mib), "lines": len(hits)}


def long_prompt(tag, repeats=260):
    """每条互不相同的长 prompt：缓存按前缀分条，重复用同一条只会命中同一条。"""
    body = f"【{tag}】" + (f"这是第{tag}份材料的第{{i}}段，讲{tag}相关的内容。" * repeats)
    parts = [body.replace("{i}", str(i)) for i in range(1, 4)]
    return "\n".join(parts)


def chat(prompt, mt=4):
    body = {"model": "low", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt, "temperature": 0.0, "seed": 7,
            "stream": False, "ignore_eos": True}
    r = urllib.request.Request(f"http://127.0.0.1:{m.PORT}/v1/chat/completions",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    t = time.perf_counter()
    with m.OPENER.open(r, timeout=1800) as resp:
        d = json.loads(resp.read())
    tm = d.get("timings") or {}
    return {"wall_ms": round((time.perf_counter() - t) * 1000),
            "prompt_n": tm.get("prompt_n"),
            "prefill": round(tm.get("prompt_per_second") or 0, 1)}


def main():
    args = m.retarget(m.load_args(MODEL), m.PORT)
    args = m.replace_flag(args, "--n-gpu-layers", 66)
    args = m.replace_flag(args, "--cache-ram", 1024)
    m.say("args:", " ".join(args)[:280])

    log = open(LOG, "wb")
    t0 = time.time()
    proc = subprocess.Popen([m.ENGINE] + args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = {"args": args, "rows": [], "ok": False}
    try:
        if not m.wait_health(t0 + 400):
            raise RuntimeError("HEALTH_TIMEOUT")
        base = vram()
        m.say(f"loaded {round(time.time()-t0,1)}s  VRAM {base}MiB  cache_state {read_cache_state()}")
        out["vram_after_load"] = base
        chat("预热，一句话即可。", 8)
        out["vram_after_warmup"] = vram()
        m.say(f"warmup 后 VRAM {out['vram_after_warmup']}MiB  cache_state {read_cache_state()}")

        for i, tag in enumerate(FILLERS, 1):
            p = long_prompt(tag)
            r = chat(p, 4)
            time.sleep(2)
            row = {"i": i, "tag": tag, "prompt_n": r["prompt_n"], "prefill": r["prefill"],
                   "vram": vram(), "cache": read_cache_state()}
            out["rows"].append(row)
            cs = row["cache"] or {}
            m.say(f"  #{i} {tag}: prompt {r['prompt_n']}tok  VRAM {row['vram']}MiB"
                  f"  缓存 {cs.get('mib')}MiB/{cs.get('prompts')}条"
                  f"  ΔVRAM {row['vram'] - base:+d}")
        out["ok"] = True
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        m.say("[FAIL]", out["error"])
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
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    if out.get("rows"):
        m.say("\n===== 判读 =====")
        grow_vram = out["rows"][-1]["vram"] - out["vram_after_load"]
        cache_mib = (out["rows"][-1]["cache"] or {}).get("mib") or 0
        m.say(f"  缓存涨到 {cache_mib}MiB，显存变化 {grow_vram:+d}MiB")
        m.say("  -> 缓存在内存侧" if grow_vram < 128 else "  -> 缓存在显存侧（现状扣除正确）")


if __name__ == "__main__":
    main()
