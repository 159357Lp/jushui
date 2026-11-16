"""-ub（物理批处理）扫描探针（2026-11-16）。

背景：DB 里所有模型的 ubatch_size 都是 512，clamp 默认也是 512 —— 一刀切。
但 -ub 决定 prefill 每批算多少 token，直接决定首 token 时间；而它吃多少显存
又取决于模型维度。要改自适应，先得有「ub → 显存增量 / prefill 速率」两条曲线。

本探针用产品同款引擎参数，只换 -ub，逐档测：
  1. 加载后 CUDA0 compute buffer 大小（引擎自报）
  2. 加载后实际显存占用（nvidia-smi 采样）
  3. 长 prompt 的 prefill 速率（每轮换前缀，避免命中 prompt cache）

跑法：
  py -3.12 _pydiag/ub_scan_20261116.py deepseek9b 512 1024 2048
  py -3.12 _pydiag/ub_scan_20261116.py low27b 512 1024
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\掬水")
ENGINE = ROOT / "engines" / "official" / "llama-server.exe"
PORT = 8199
BASE_B = 2048

MODELS = {
    # 9B dense NVFP4：32 层全量上卡，显存有富余，是能提 ub 的典型
    "9b": (ROOT / "lmloader" / "models" / "Noobito45" / "Qwen3.8-9B-heretic-uncensored-NVFP4-GGUF"
           / "Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf", 131072, []),
    # 27B LOW：权重挤满 16G，对照 —— 预期提不动
    "low27b": (ROOT / "lmloader" / "models" / "esatapedico" / "Qwen3.8-27B-NVFP4-MTP-GGUF"
               / "Qwen3.8-27B-NVFP4-MTP-LOW.gguf", 16000, []),
    # MoE + SSM 混合：33 层专家在 CPU，看 ub 在 MoE 路径上的行为
    "moe": (Path(r"C:\Users\75181\.workbuddy\local-models\files\local_model.gguf"), 131072,
            ["--n-cpu-moe", "33", "--moe-cache-mib", "8192"]),
    # flint：28 层专家在 CPU、上下文只有 8k、-b 819 —— prefill 241 t/s 的最慢档
    "flint": (Path(r"E:\lmloader-models\flint-nvfp4\flint-nvfp4.gguf"), 8192,
              ["--n-cpu-moe", "28"]),
}

# 一段可重复的中性文本。实测约 1.9 字符/token（中英混排），用 prompt_n 回读校正。
FILLER = (
    "The quick brown fox jumps over the lazy dog while the silicon valley engineers "
    "debate whether throughput matters more than latency in batch inference systems. "
)


def build_prompt(target_tokens: int, tag: str) -> str:
    """按目标 token 数拼一段 prompt；tag 保证每轮前缀不同，不会命中缓存。"""
    unit_tokens = 36  # 上面一句话约 36 token
    n = max(1, target_tokens // unit_tokens)
    return f"[run-{tag}]\n" + (FILLER * n) + "\n\nSummarize the text above in one word."


def smi_used() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20)
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return -1


def post(path: str, body: dict, timeout: float = 600.0) -> tuple[float, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return time.time() - t, json.loads(r.read().decode())


def wait_health(deadline: float) -> bool:
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.4)
    return False


def run_one(ub: int, ctx: int, model: Path, target_tokens: int, rounds: int,
            extra: list[str] | None = None) -> dict:
    """起一次引擎，测这一档 ub 的显存与 prefill。

    引擎 stdout/stderr 落到临时文件而不是逐行读管道：-lv 4 的输出量太大，
    逐行读会让健康检查之前的阶段变成管道吞吐的瓶颈（实测把 20s 的加载拖成卡死）。
    """
    base_used = smi_used()
    log_path = ROOT / "_pydiag" / f"_ub_scan_{ub}.log"
    argv = [
        str(ENGINE), "-m", str(model),
        "--host", "127.0.0.1", "--port", str(PORT),
        "-ngl", "999", "-c", str(ctx), "-t", "8", "-np", "1",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "-fa", "on",
        "-b", str(max(BASE_B, ub)), "-ub", str(ub),
        "--cache-ram", "1024",
        "-lv", "4",
        *(extra or []),
    ]
    t0 = time.time()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(
            argv, cwd=str(ENGINE.parent),
            stdout=logf, stderr=subprocess.STDOUT,
            creationflags=0x08000000,
        )
        peak = {"mb": 0}
        stop = threading.Event()

        def sampler():
            while not stop.is_set():
                u = smi_used()
                if u > peak["mb"]:
                    peak["mb"] = u
                time.sleep(0.3)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()

        try:
            if not wait_health(t0 + 300):
                stop.set()
                return {"ub": ub, "error": "health timeout", "log": str(log_path)}
            load_s = time.time() - t0
            time.sleep(1.0)
            loaded_used = smi_used()

            rates, prompts = [], []
            for i in range(rounds):
                prompt = build_prompt(target_tokens, f"{ub}-{i}-{int(time.time())}")
                _, d = post("/completion", {
                    "prompt": prompt, "n_predict": 4,
                    "temperature": 0.0, "cache_prompt": True,
                }, timeout=900.0)
                tm = d.get("timings") or {}
                if tm.get("prompt_per_second"):
                    rates.append(float(tm["prompt_per_second"]))
                    prompts.append(int(tm.get("prompt_n") or 0))
        finally:
            stop.set()
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:  # noqa: BLE001
                proc.kill()
            # 等显存真正释放，否则下一档的 base_used 会被上一档污染
            for _ in range(120):
                if smi_used() <= base_used + 300:
                    break
                time.sleep(0.5)

    text = log_path.read_text(encoding="utf-8", errors="replace")
    bufs: dict[str, float] = {}
    for m in re.finditer(r"(model|KV|compute|output) buffer size\s*=\s*([\d.]+)\s*MiB", text):
        key = m.group(1).lower()
        bufs[key] = max(bufs.get(key, 0.0), float(m.group(2)))

    return {
        "ub": ub,
        "load_s": round(load_s, 2),
        "model_buf": bufs.get("model"),
        "kv_buf": bufs.get("kv"),
        "compute_buf": bufs.get("compute"),
        "used_before": base_used,
        "used_loaded": loaded_used,
        "delta_mb": loaded_used - base_used,
        "peak_mb": peak["mb"],
        "rates": rates,
        "prompt_n": prompts,
    }


def main() -> int:
    key = sys.argv[1] if len(sys.argv) > 1 else "deepseek9b"
    ubs = [int(x) for x in (sys.argv[2:] or ["512", "1024", "2048"])]
    model, ctx, extra = MODELS[key]
    ctx = int(os.environ.get("PROBE_CTX") or ctx)
    target = int(os.environ.get("PROBE_TOKENS") or 6000)
    # 产品里 -b 是每模型单独算的（flint 只有 819），这里跟着走才复刻得准
    global BASE_B
    BASE_B = int(os.environ.get("PROBE_B") or 2048)
    rounds = int(os.environ.get("PROBE_ROUNDS") or 3)

    if not model.exists():
        print(f"模型不存在: {model}")
        return 2

    print(f"[probe] {key} | {model.name} | {model.stat().st_size / 2**30:.2f} GiB")
    print(f"[probe] ctx={ctx} 目标 prompt≈{target} tok 每档 {rounds} 轮\n")

    rows = []
    for ub in ubs:
        r = run_one(ub, ctx, model, target, rounds, extra)
        rows.append(r)
        if r.get("error"):
            print(f"  -ub {ub:5d}: {r['error']}")
            continue
        rates = r["rates"]
        # 第 1 轮含该 ub 组合的 CUDA JIT 编译（实测 9B 上要 47s），只作参考；
        # 稳态看后几轮 —— 否则会把编译时间当成 prefill 慢。
        steady = rates[1:] or rates
        med = sorted(steady)[len(steady) // 2] if steady else 0
        print(f"  -ub {ub:5d}: load {r['load_s']:5.1f}s | compute {r['compute_buf']} MiB "
              f"| 显存 Δ{r['delta_mb']:5d} MiB | prompt≈{r['prompt_n'][:1]} "
              f"| prefill {['%.0f' % x for x in rates]} → 稳态 {med:.0f} t/s")

    print(f"\n[probe] 汇总（{key}）")
    print(f"  {'-ub':>6} {'compute':>9} {'显存Δ':>8} {'prefill稳态':>12} {'相对512':>8}")
    base = None
    for r in rows:
        if r.get("error"):
            continue
        steady = r["rates"][1:] or r["rates"]
        med = sorted(steady)[len(steady) // 2] if steady else 0
        if r["ub"] == 512:
            base = med
        rel = f"{med / base:6.2f}x" if base else "   -"
        cb = f"{r['compute_buf']:.0f}" if r["compute_buf"] else "?"
        print(f"  {r['ub']:>6} {cb:>9} {r['delta_mb']:>8} {med:>10.0f}t {rel:>8}")

    out = ROOT / "_pydiag" / f"ub_scan_{key}_{int(time.time())}.json"
    out.write_text(json.dumps({"key": key, "ctx": ctx, "target": target,
                               "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[probe] 原始数据 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
