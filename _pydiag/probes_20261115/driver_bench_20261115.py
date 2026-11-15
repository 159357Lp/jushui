#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""驱动更新后「掬水」端到端测速（只读 API，不改配置/代码）。

工况：8900 /v1/chat/completions 非流式，固定 prompt + max_tokens=500。
每模型：加载 -> 严格确认 status=loaded 且引擎端口 /health=200 -> 预热1次(不计) -> 3次正式 -> 卸载。
速度优先取响应 timings.predicted_per_second；若被上游剥离，则回退到
server.log 本次新增的真实 [timing] 行，并在结果里标注来源，禁止用估算值冒充实测。
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8900"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
APP_LOG = r"D:\掬水\lmloader\lmloader.log"
SERVER_LOG = r"D:\掬水\lmloader\logs\server.log"
OUT = r"D:\掬水\_pydiag\driver_bench_20261115.json"

# (模型名, 引擎槽, max_tokens, 正式轮数)
# Bonsai 走 GPU 正常的 ternary 引擎，用与历史归档可比的长生成；
# 9B 当前 primary 引擎 GPU 不可见（纯 CPU），缩短生成避免无谓等待。
MODELS = [
    ("Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf", "ternary (prism b12128)", 500, 3),
    ("Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf", "primary (official b12405)", 128, 2),
]
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"


def say(*a):
    print(*a, flush=True)


def req(method, path, body=None, timeout=600, base=BASE):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    r = urllib.request.Request(base + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with OPENER.open(r, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", "ignore")) if raw else {}


def size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def tail(path, offset):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read().decode("utf-8", "ignore")


def gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.used,memory.total",
             "--format=csv,noheader"], text=True, timeout=15)
        return out.strip()
    except Exception as e:
        return f"nvidia-smi failed: {e}"


def load(name):
    """严格真探活，杜绝假绿灯：注册表 status + 引擎进程 /health 双判据。"""
    pre_srv, pre_app = size(SERVER_LOG), size(APP_LOG)
    say(f"[load] POST /api/models/load {name}")
    r = req("POST", "/api/models/load", {"model_name": name, "keep_previous": False}, timeout=900)
    say(f"[load] response: {r}")
    for i in range(120):
        try:
            d = req("GET", "/api/models/loaded", timeout=10)
            hit = [x for x in d.get("loaded", []) if x.get("model", {}).get("name") == name]
            if hit:
                inst = hit[0]
                # inst["model"]["status"] 是 DB 归档字段，实测恒为 "unloaded"，
                # 不能当加载判据（假红灯）。真判据 = 引擎端口 /health 200
                # + 随后的真实 chat 回执 + VRAM 实际分配量。
                port, pid = inst.get("port"), inst.get("pid")
                health = None
                try:
                    with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=5) as h:
                        health = h.status
                except Exception as e:
                    health = f"ERR {e}"
                if health == 200:
                    vram = inst.get("memory", {}).get("vram", {})
                    say(f"[load] CONFIRMED engine/health={health} port={port} pid={pid} "
                        f"vram={vram} after ~{i*2}s")
                    launch = [ln for ln in tail(APP_LOG, pre_app).splitlines()
                              if "Launch config for " + name in ln]
                    if launch:
                        say("[launch] " + launch[-1].split(" - ", 2)[-1])
                    return {"port": port, "pid": pid, "engine_health": health,
                            "vram_mib": vram, "launch": launch[-1] if launch else None,
                            "pre_srv": pre_srv}
        except Exception as e:
            say(f"[load] poll warn: {e}")
        time.sleep(2)
    raise RuntimeError(f"NOT_LOADED: {name} 未通过双判据探活，拒绝继续测速")


def chat_once(name, max_tokens):
    body = {
        "model": name,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    pre_srv = size(SERVER_LOG)
    t0 = time.time()
    d = req("POST", "/v1/chat/completions", body, timeout=600)
    wall = time.time() - t0
    tm = d.get("timings") or {}
    content = ""
    try:
        content = d["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    row = {
        "wall_s": round(wall, 3),
        "content_chars": len(content),
        "system_fingerprint": d.get("system_fingerprint"),
        "usage": d.get("usage"),
    }
    if "predicted_per_second" in tm:
        row.update({
            "decode_tps": round(float(tm["predicted_per_second"]), 2),
            "prefill_tps": round(float(tm.get("prompt_per_second") or 0), 2),
            "predicted_n": tm.get("predicted_n"),
            "prompt_n": tm.get("prompt_n"),
            "draft_n": tm.get("draft_n"),
            "draft_accepted": tm.get("draft_n_accepted"),
            "speed_source": "response.timings",
        })
    else:
        row["speed_source"] = "server.log[timing]"
        row["timings_keys"] = sorted(tm)
    # 交叉印证：抓本次新增的真实引擎日志
    newlog = tail(SERVER_LOG, pre_srv)
    speeds = re.findall(r"生成 (\d+) tokens，平均速度 ([\d.]+) t/s", newlog)
    pf = re.findall(r"提示词处理 (\d+) tokens @ ([\d.]+) t/s", newlog)
    mtp = re.findall(r"MTP 命中率 ([\d.]+)%（接受 (\d+) / 草稿 (\d+)）", newlog)
    row["log_gen"] = speeds[-1] if speeds else None
    row["log_prefill"] = pf[-1] if pf else None
    row["log_mtp"] = mtp[-1] if mtp else None
    if row["speed_source"] == "server.log[timing]":
        if not speeds:
            raise RuntimeError("NO_SPEED_EVIDENCE: 响应无 timings 且日志无速度行，拒绝伪造测速结果")
        row["decode_tps"] = float(speeds[-1][1])
        row["prefill_tps"] = float(pf[-1][1]) if pf else None
    return row


def unload(name):
    q = urllib.parse.quote(name, safe="")
    try:
        r = req("POST", f"/api/models/unload?model_name={q}", timeout=180)
        say(f"[unload] {r}")
    except Exception as e:
        say(f"[unload] WARN {e}")
    time.sleep(5)


def main():
    say("=== ENV ===")
    say("driver/gpu: " + gpu())
    say(f"prompt: {PROMPT} | 预热1 + 正式 N（每模型工况见下）")
    say(f"start: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    result = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu(),
              "workload": {"prompt": PROMPT, "warmup": 1}, "models": {}}
    for name, slot, max_tokens, rounds in MODELS:
        say(f"\n=== {name} [{slot}] max_tokens={max_tokens} rounds={rounds} ===")
        entry = {"slot": slot, "max_tokens": max_tokens, "rounds": rounds, "ok": False}
        try:
            info = load(name)
            entry["instance"] = info
            warm = chat_once(name, max_tokens)
            if not warm.get("decode_tps"):
                raise RuntimeError("NO_CHAT_RECEIPT: 预热请求没有速度回执，拒绝继续")
            say(f"[warmup] decode={warm.get('decode_tps')} t/s (不计入) src={warm['speed_source']}")
            entry["warmup"] = warm
            rows = []
            for i in range(rounds):
                r = chat_once(name, max_tokens)
                rows.append(r)
                mtp = r.get("log_mtp")
                say(f"[run {i+1}/{rounds}] decode={r['decode_tps']:6.2f} t/s  "
                    f"prefill={r.get('prefill_tps')}  wall={r['wall_s']}s  "
                    f"chars={r['content_chars']}  MTP={mtp[0]+'%' if mtp else '-'}  "
                    f"src={r['speed_source']}")
                time.sleep(2)
            vals = [r["decode_tps"] for r in rows]
            entry.update({"ok": True, "runs": rows,
                          "median_decode_tps": round(statistics.median(vals), 2),
                          "mean_decode_tps": round(statistics.mean(vals), 2),
                          "min_decode_tps": round(min(vals), 2),
                          "max_decode_tps": round(max(vals), 2),
                          "median_prefill_tps": round(statistics.median(
                              [r["prefill_tps"] for r in rows if r.get("prefill_tps")]), 2)})
            say(f">>> [{name}] 中位 {entry['median_decode_tps']} t/s "
                f"(min {entry['min_decode_tps']} / max {entry['max_decode_tps']}) "
                f"prefill中位 {entry['median_prefill_tps']} t/s")
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            say(f"!!! [{name}] FAILED: {entry['error']}")
        finally:
            unload(name)
            result["models"][name] = entry
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    say("\n=== SUMMARY ===")
    for name, e in result["models"].items():
        if e.get("ok"):
            say(f"  {name}: 中位 {e['median_decode_tps']} t/s, prefill {e['median_prefill_tps']} t/s")
        else:
            say(f"  {name}: FAILED -> {e.get('error')}")
    say("gpu after: " + gpu())
    say(f"result json: {OUT}")
    say(f"end: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
