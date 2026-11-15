#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""驱动 621.24 + CUDA12 运行时补齐后的全模型巡测（只读 API，不改配置/代码）。

父进程：按序为每个模型起一个 worker 子进程，带硬超时；超时 kill + 卸载兜底。
worker：加载 -> 引擎 /health 200 真探活 + VRAM 实分配 -> 预热1 -> 正式 N 轮 -> 卸载。
速度取 response.timings.predicted_per_second；缺失时回退 server.log 真实 [timing] 行，
两者都无 -> 显式 FAIL，禁止估算冒充实测。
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
SERVER_LOG = r"D:\掬水\lmloader\logs\server.log"
APP_LOG = r"D:\掬水\lmloader\lmloader.log"
OUT = os.environ.get("BENCH_OUT") or r"D:\掬水\_pydiag\driver_bench_all_20261115_r2.json"
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"
PER_MODEL_TIMEOUT = 480       # 单模型硬超时（秒）
TOTAL_DEADLINE = 55 * 60      # 全程上限

# (模型名, max_tokens, 正式轮数) —— 主力两个沿用上一轮同工况，便于修复前后对齐
PLAN = [
    ("Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf", 500, 3),
    ("Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf", 500, 3),
    ("LFM3-1.7B-SR-NVFP4.gguf", 256, 2),
    ("zhishu-router-v4c-Q8_0.gguf", 256, 2),
    ("zhishu-router-v4e4-NVFP4.gguf", 256, 2),
    ("chinese-decision-0.8b-Q8_0.gguf", 256, 2),
    ("zhishu-router-0.5b-v3b-f16.gguf", 256, 2),
    # zhishu-router-0.5b-hf 走 vLLM 引擎，长期因 WinError 5 权限 + c10d socket 起不来
    # （D:\_vllm_cache 属另一账户 lipeng），run-stats 全期零记录。属于环境配置问题，
    # 不是速度问题，本轮跳过以免白等 480s 硬超时。
    ("Qwen3.8-27B-Coder390-EfficientThink-Q2LynnStyle-MTP.gguf", 128, 2),
    ("Qwen3.8-27B-NVFP4-MTP-LOW.gguf", 128, 2),
    ("local_model.gguf", 128, 2),
    ("flint-nvfp4.gguf", 128, 2),
]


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


def unload(name):
    q = urllib.parse.quote(name, safe="")
    try:
        req("POST", f"/api/models/unload?model_name={q}", timeout=120)
    except Exception:
        pass


def model_meta(name):
    try:
        d = req("GET", "/api/models", timeout=15)
        return next((m for m in d["models"] if m["name"] == name), {})
    except Exception:
        return {}


def worker(name, max_tokens, rounds):
    """单模型测速，最后一行输出 RESULT_JSON: {...}"""
    result = {"model": name, "max_tokens": max_tokens, "rounds": rounds, "ok": False}
    pre_app = size(APP_LOG)
    try:
        t0 = time.time()
        say(f"  [load] {name}")
        r = req("POST", "/api/models/load",
                {"model_name": name, "keep_previous": False}, timeout=600)
        say(f"  [load] resp={r}")
        inst = None
        for i in range(120):
            try:
                d = req("GET", "/api/models/loaded", timeout=10)
                hit = [x for x in d.get("loaded", [])
                       if x.get("model", {}).get("name") == name]
                if hit:
                    ins = hit[0]
                    port = ins.get("port")
                    health = None
                    try:
                        with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=5) as h:
                            health = h.status
                    except Exception as e:
                        health = f"ERR {e}"
                    if health == 200:
                        inst = ins
                        break
            except Exception as e:
                say(f"  [load] poll warn {e}")
            time.sleep(2)
        if inst is None:
            raise RuntimeError("NOT_LOADED: 引擎 /health 未通过真探活")
        vram = inst.get("memory", {}).get("vram", {})
        result["instance"] = {
            "port": inst.get("port"), "pid": inst.get("pid"),
            "engine_slot": inst.get("engine_slot"), "vram_mib": vram,
            "ctx_size": inst.get("ctx_size"), "gpu_layers": inst.get("gpu_layers"),
        }
        result["load_s"] = round(time.time() - t0, 1)
        say(f"  [load] OK {result['load_s']}s slot={inst.get('engine_slot')} vram={vram}")
        launch = [ln for ln in tail(APP_LOG, pre_app).splitlines()
                  if "Launch config for " + name in ln]
        result["launch"] = launch[-1] if launch else None

        meta = model_meta(name)
        is_decision = bool(meta.get("is_decision_model"))

        def chat_once():
            body = {"model": name, "max_tokens": max_tokens, "stream": False}
            if is_decision:
                body["prompt"] = PROMPT
                path = "/v1/completions"
            else:
                body["messages"] = [{"role": "user", "content": PROMPT}]
                body["chat_template_kwargs"] = {"enable_thinking": False}
                path = "/v1/chat/completions"
            pre_srv = size(SERVER_LOG)
            t = time.time()
            attempts = []
            if "chat_template_kwargs" in body:
                b2 = dict(body)
                b2.pop("chat_template_kwargs")
                attempts.append((path, dict(body)))
                attempts.append((path, b2))
            else:
                attempts.append((path, dict(body)))
            # decision / 无 chat 模板的模型兜底：纯文本 completions
            attempts.append(("/v1/completions", {"model": name, "prompt": PROMPT,
                                                 "max_tokens": max_tokens, "stream": False}))
            d, last_err = None, None
            for p_, b_ in attempts:
                try:
                    cand = req("POST", p_, b_, timeout=300)
                    tm = cand.get("timings") or {}
                    pred = tm.get("predicted_n")
                    tps = tm.get("predicted_per_second")
                    # 有些路由/决策模型用 chat 模板会立刻 EOS（1 个空 token），
                    # 这不是速度、也不是失败，换下一个端点（纯文本 completions）。
                    if pred is not None and (pred <= 1 or (tps is not None and tps == 0)):
                        last_err = f"EMPTY_GENERATION predicted_n={pred} on {p_}"
                        say(f"  [chat] {p_} 只生成 {pred} token，换端点")
                        continue
                    d, path = cand, p_
                    break
                except Exception as e:
                    last_err = e
                    say(f"  [chat] {p_} failed: {str(e)[:120]}")
            if d is None:
                raise RuntimeError(f"ALL_ENDPOINTS_FAILED: {last_err}")
            wall = time.time() - t
            tm = d.get("timings") or {}
            row = {"wall_s": round(wall, 2), "endpoint": path,
                   "usage": d.get("usage")}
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
            newlog = tail(SERVER_LOG, pre_srv)
            sp = re.findall(r"生成 (\d+) tokens，平均速度 ([\d.]+) t/s", newlog)
            pf = re.findall(r"提示词处理 (\d+) tokens @ ([\d.]+) t/s", newlog)
            mtp = re.findall(r"MTP 命中率 ([\d.]+)%（接受 (\d+) / 草稿 (\d+)）", newlog)
            row["log_gen"] = sp[-1] if sp else None
            row["log_mtp"] = mtp[-1] if mtp else None
            if row["speed_source"] == "server.log[timing]":
                if not sp:
                    raise RuntimeError("NO_SPEED_EVIDENCE: 响应无 timings 且日志无速度行")
                row["decode_tps"] = float(sp[-1][1])
                row["prefill_tps"] = float(pf[-1][1]) if pf else None
            return row

        warm = chat_once()
        if not warm.get("decode_tps"):
            raise RuntimeError("NO_CHAT_RECEIPT: 预热没有速度回执")
        result["warmup"] = warm
        say(f"  [warm] {warm['decode_tps']} t/s (不计入)")
        rows = []
        for i in range(rounds):
            row = chat_once()
            rows.append(row)
            say(f"  [run {i+1}/{rounds}] {row['decode_tps']:7.2f} t/s  "
                f"prefill={row.get('prefill_tps')}  wall={row['wall_s']}s  src={row['speed_source']}")
            time.sleep(1.5)
        vals = [r["decode_tps"] for r in rows]
        pf = [r["prefill_tps"] for r in rows if r.get("prefill_tps")]
        result.update({"ok": True, "runs": rows,
                       "median_decode_tps": round(statistics.median(vals), 2),
                       "min_decode_tps": round(min(vals), 2),
                       "max_decode_tps": round(max(vals), 2),
                       "median_prefill_tps": round(statistics.median(pf), 2) if pf else None})
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        say(f"  [FAIL] {result['error']}")
    finally:
        unload(name)
        say("RESULT_JSON: " + json.dumps(result, ensure_ascii=False))


def baseline():
    try:
        d = req("GET", "/api/models/run-stats?recent=200", timeout=30)
        out = {}
        for m in d["models"]:
            rows = [x for x in m.get("recent", []) if x.get("gen_tokens", 0) >= 100][-20:]
            out[m["model_name"]] = {
                "all_median": m["median"]["decode_tps"],
                "all_high": m["high"]["decode_tps"],
                "recent_median": round(statistics.median([x["decode_tps"] for x in rows]), 2) if rows else None,
                "recent_n": len(rows),
            }
        return out
    except Exception as e:
        say(f"[baseline] WARN {e}")
        return {}


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        name = sys.argv[2]
        cfg = next((x for x in PLAN if x[0] == name), (name, 256, 2))
        worker(name, cfg[1], cfg[2])
        return

    only = None
    plan = PLAN
    if len(sys.argv) >= 3 and sys.argv[1] == "--only":
        only = sys.argv[2]
        plan = [x for x in PLAN if x[0] == only]
        if not plan:
            say(f"NO SUCH MODEL IN PLAN: {only}")
            return

    say("=== 全模型巡测 / driver 621.24 / CUDA12 runtime patched ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} | models={len(plan)}"
        f"{' (only=' + only + ')' if only else ''} | "
        f"per-model timeout={PER_MODEL_TIMEOUT}s | total deadline={TOTAL_DEADLINE}s")
    bl = baseline()
    results = {}
    if only and os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as f:
                results = json.load(f).get("results", {})
            say(f"[merge] 已有 {len(results)} 个模型结果，本次只更新 {only}")
        except Exception as e:
            say(f"[merge] WARN {e}")
    t_start = time.time()
    for idx, (name, mx, rounds) in enumerate(plan, 1):
        if time.time() - t_start > TOTAL_DEADLINE:
            results[name] = {"ok": False, "error": "TOTAL_DEADLINE_EXCEEDED"}
            say(f"\n[{idx}/{len(plan)}] {name} -> SKIP (总时限已到)")
            continue
        say(f"\n[{idx}/{len(plan)}] {name}  max_tokens={mx} rounds={rounds}")
        entry = {"ok": False}
        try:
            p = subprocess.run(
                [sys.executable, "-u", os.path.abspath(__file__), "--worker", name],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=PER_MODEL_TIMEOUT,
            )
            for ln in (p.stdout or "").splitlines():
                if ln.startswith("  [") or ln.startswith("RESULT_JSON"):
                    if not ln.startswith("RESULT_JSON"):
                        say(" " + ln.strip())
            js = [ln[len("RESULT_JSON: "):] for ln in (p.stdout or "").splitlines()
                  if ln.startswith("RESULT_JSON: ")]
            if js:
                entry = json.loads(js[-1])
            else:
                entry = {"ok": False, "error": "WORKER_NO_RESULT",
                         "stderr": (p.stderr or "")[-500:]}
                say(f"  [FAIL] worker 无 RESULT_JSON，stderr 尾部: {entry['stderr'][:300]}")
        except subprocess.TimeoutExpired:
            entry = {"ok": False, "error": f"TIMEOUT after {PER_MODEL_TIMEOUT}s"}
            say(f"  [FAIL] {entry['error']} -> 卸载兜底")
            unload(name)
            time.sleep(5)
            unload(name)
        except Exception as e:
            entry = {"ok": False, "error": f"PARENT: {type(e).__name__}: {e}"}
            say(f"  [FAIL] {entry['error']}")
        b = bl.get(name, {})
        entry["baseline"] = b
        results[name] = entry
        if entry.get("ok"):
            delta = ""
            if b.get("recent_median"):
                delta = f"  vs 近期中位 {b['recent_median']} t/s = {((entry['median_decode_tps']/b['recent_median'])-1)*100:+.1f}%"
            say(f"  >>> {name}: 中位 {entry['median_decode_tps']} t/s "
                f"(min {entry['min_decode_tps']} / max {entry['max_decode_tps']}) "
                f"prefill {entry.get('median_prefill_tps')}{delta}")
        else:
            say(f"  >>> {name}: FAIL -> {entry.get('error')}")
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "driver": "621.24", "prompt": PROMPT,
                       "baseline": bl, "results": results}, f, ensure_ascii=False, indent=2)

    say("\n=== FINAL TABLE ===")
    say(f"{'model':<62} {'slot':<10} {'VRAM':>9} {'decode':>9} {'prefill':>9} {'base':>9} {'delta':>9}  status")
    for name, e in results.items():
        if e.get("ok"):
            ins = e.get("instance", {})
            vram = sum(v for k, v in (ins.get("vram_mib") or {}).items() if isinstance(v, (int, float)))
            b = e.get("baseline", {}).get("recent_median")
            delta = f"{(e['median_decode_tps']/b-1)*100:+.1f}%" if b else "-"
            say(f"{name:<62} {str(ins.get('engine_slot')):<10} {vram:9.0f} "
                f"{e['median_decode_tps']:9.2f} {str(e.get('median_prefill_tps')):>9} "
                f"{str(b):>9} {delta:>9}  OK")
        else:
            say(f"{name:<62} {'-':<10} {'-':>9} {'-':>9} {'-':>9} {'-':>9} {'-':>9}  FAIL: {e.get('error','')[:70]}")
    ok = sum(1 for e in results.values() if e.get("ok"))
    say(f"\nDONE {ok}/{len(results)} OK | elapsed {int(time.time()-t_start)}s | json={OUT}")


if __name__ == "__main__":
    main()
