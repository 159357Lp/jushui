"""NInfer 第二阶段探针：长 prompt prefill + draft 头选项（2026-11-27）

第一阶段用 88 token 的短 prompt，prefill 数字被调度开销主导（测出 415~1320 t/s
的乱跳），没有参考价值。本探针改用 ~8k token 的长 prompt，让 prefill 真正跑到
GPU 计算上，同时对比 MTP 的 draft 头选项。

用法：
    py -3.12 _pydiag/ninfer_speed_ab2_20261127.py --groups long_baseline,long_best
    py -3.12 _pydiag/ninfer_speed_ab2_20261127.py --list
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ENGINE = Path(
    r"D:\ninfer_build\nwin"
    r"\ninfer-windows-x64-cuda13.4-sm75-80-86-89-120a-cbb6b024405c"
)
MODEL = Path(
    r"D:\掬水\lmloader\models\bonsai2.5 pq1\ninfer"
    r"\Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
)
PORT = 8098
HOST = "127.0.0.1"

# ~8k token 的中文长 prompt，让 prefill 实打实跑起来
LONG_PROMPT = (
    "以下是一段技术文档，请通读后用中文总结要点。\n\n"
    + ("混合精度训练通过在前向传播中使用 bf16、在梯度累积中使用 fp32 来平衡速度与稳定性。"
       "自回归解码阶段由于 batch size 通常为 1，显存带宽而非算力成为瓶颈，"
       "因此 KV cache 的量化与分页管理直接影响吞吐。投机解码通过一个小模型提出候选 token，"
       "再由主模型并行验证，在接受率足够高时能把解码速度提升接近两倍。"
       "连续批处理把多个请求的 token 拼成一个 batch 送进 GPU，"
       "让矩阵乘的算术强度提高到足以喂饱张量核心。") * 40
)
MAX_TOKENS = 512

GROUPS: dict[str, dict] = {
    "long_baseline": {
        "args": [],
        "note": "长 prompt + 线上现状参数",
    },
    "long_best": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "长 prompt + MTP3/rk8v4/fast-prefill",
    },
    "long_best_cublas": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--prefill-cublas", "--prefill-chunk", "4096",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "long_best + prefill-cublas + chunk 4096",
    },
    # draft 头：optimized proposal head vs full output head
    "long_best_lmhead": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
            "--lm-head-draft",
        ],
        "note": "long_best + lm-head-draft（优化 proposal head）",
    },
    "long_best_fullhead": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
            "--full-draft-head",
        ],
        "note": "long_best + full-draft-head（完整输出头）",
    },
    # 接受率是收益上限的直接决定因素，试试能不能提上去
    "long_best_mtp4": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "4",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "long_best 但 draft-tokens=4",
    },
    "long_best_adaptive": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "4", "--adaptive-mtp",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "long_best + adaptive-mtp",
    },
    # GPU 时钟：空闲时 SM 只有 442 MHz（max 3090），拉高下限可能减少
    # pipeline stage 等时钟的停顿。需管理员权限。
    "long_best_clock": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
            "--gpu-clock-floor", "2400",
        ],
        "note": "long_best + gpu-clock-floor 2400MHz",
    },
    "long_baseline_clock": {
        "args": ["--gpu-clock-floor", "2400"],
        "note": "baseline + gpu-clock-floor 2400MHz（单独看时钟的贡献）",
    },
}

RE_DONE = re.compile(
    r"req#(\d+)\s+done\b.*?"
    r"\bprompt\s+(\d+)\s*\|\s*output\s+(\d+)\s*\|\s*"
    r"cache\s+(\d+)\s*\([\d.]+%\).*?"
    r"TTFT\s+([\d.]+)\s*(ms|s)\s*\|\s*total\s+([\d.]+)\s*(ms|s).*?"
    r"prefill\s+([\d.]+)\s*(k?) tok/s\s*\|\s*decode\s+([\d.]+)\s*(k?) tok/s"
)
RE_ACCEPT = re.compile(r"speculation accepted (\d+)/(\d+) \(([\d.]+)%\)")


def read_log(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except Exception:
        return ""


def gpu_mem_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, errors="replace", timeout=20,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def wait_listening(log_path: Path, timeout: float = 300.0) -> bool:
    """等引擎真正 listen，而不是探 TCP 端口。

    实测坑：引擎还在 "loading weights" 时 Windows 就已接受该端口的连接，
    端口探活会在 0.0s 误判"就绪"，请求全部落空。引擎自己打的
    `listening on http://...` 行出现在 engine ready 之后，才是可用时刻。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            text = log_path.read_bytes().decode("utf-8", errors="replace")
        except Exception:
            text = ""
        if "listening on http://" in text:
            return True
        time.sleep(0.3)
    return False


def kill_servers() -> None:
    subprocess.run(["taskkill", "/F", "/IM", "ninfer-serve.exe"],
                   capture_output=True, errors="replace")
    subprocess.run(["taskkill", "/F", "/IM", "ninfer.exe"],
                   capture_output=True, errors="replace")
    for _ in range(60):
        if gpu_mem_mib() < 2500:
            return
        time.sleep(0.5)


def parse_done(line: str) -> dict | None:
    m = RE_DONE.search(line)
    if not m:
        return None
    g = m.groups()

    def to_ms(val: str, unit: str) -> float:
        v = float(val)
        return v * 1000.0 if unit == "s" else v

    def to_rate(val: str, k: str) -> float:
        v = float(val)
        return v * 1000.0 if k else v

    return {
        "req_id": int(g[0]),
        "prompt_tokens": int(g[1]),
        "gen_tokens": int(g[2]),
        "cached_tokens": int(g[3]),
        "ttft_ms": to_ms(g[4], g[5]),
        "total_ms": to_ms(g[6], g[7]),
        "prefill_tps": to_rate(g[8], g[9]),
        "decode_tps": to_rate(g[10], g[11]),
    }


def run_group(name: str, cfg: dict, rounds: int) -> dict:
    args = [
        str(ENGINE / "ninfer-serve.exe"), str(MODEL),
        "--host", HOST, "--port", str(PORT),
        "--model-id", "ab2-test",
        "--max-context", "32768",
        "--kv-capacity", "auto",
    ] + cfg["args"]

    log_path = Path(f"D:/ninfer_build/ab2_{name}.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")

    print(f"\n=== [{name}] {cfg['note']} ===")
    print("  args:", " ".join(cfg["args"]) or "(baseline)")
    sys.stdout.flush()

    t0 = time.time()
    proc = subprocess.Popen(
        args, stdout=logf, stderr=subprocess.STDOUT,
        cwd=str(ENGINE), creationflags=0x08000000,
    )
    import socket
    ok = False
    load_ms = 0.0
    if wait_listening(log_path):
        ok = True
    if not ok:
        logf.flush()
        print("  !! 启动失败")
        try: proc.kill()
        except Exception: pass
        logf.close(); kill_servers()
        return {"name": name, "error": "start_failed"}

    load_ms = (time.time() - t0) * 1000.0
    print(f"  启动 {load_ms:.0f} ms，显存 {gpu_mem_mib()} MiB")
    sys.stdout.flush()

    results = []
    peak = gpu_mem_mib()
    seen = 0
    for r in range(rounds):
        # 每轮换一点 prompt 内容，避免 prefix cache 全命中把 prefill 测没了
        prompt = LONG_PROMPT + f"\n\n（第 {r+1} 次提问：请再补充一段说明。）"
        payload = json.dumps({
            "model": "ab2-test",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
        })
        req = subprocess.Popen(
            ["curl", "-s", "-m", "300", "-X", "POST",
             f"http://{HOST}:{PORT}/v1/chat/completions",
             "-H", "Content-Type: application/json", "-d", "@-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        raw, _ = req.communicate(input=payload.encode("utf-8"), timeout=320)
        for _ in range(8):
            peak = max(peak, gpu_mem_mib()); time.sleep(0.25)

        # 计时优先取响应体的 timings —— 那是引擎自报的源头，
        # 不依赖 stdout 的块缓冲落盘时机（日志行可能延后几十秒才 flush）。
        rec = None
        try:
            body = json.loads(raw.decode("utf-8", errors="replace"))
            t = body.get("timings") or {}
            if t:
                rec = {
                    "req_id": 0,
                    "prompt_tokens": int(t.get("prompt_n", 0)),
                    "gen_tokens": int(t.get("predicted_n", 0)),
                    "cached_tokens": int(t.get("cache_n", 0)),
                    "ttft_ms": float(t.get("prompt_ms", 0)),
                    "total_ms": float(t.get("predicted_ms", 0)),
                    "prefill_tps": float(t.get("prompt_per_second", 0)),
                    "decode_tps": float(t.get("predicted_per_second", 0)),
                }
        except Exception:
            pass

        # 响应体拿不到时退回日志（顺便抓接受率）
        accept = None
        if rec is None:
            deadline = time.time() + 120
            seen = 0
            while time.time() < deadline:
                text = read_log(log_path)
                last = None; last_id = seen
                for line in text.splitlines():
                    p = parse_done(line)
                    if p:
                        last = p
                        last_id = max(last_id, p["req_id"])
                        a = RE_ACCEPT.search(line)
                        if a:
                            accept = (int(a.group(1)), int(a.group(2)), float(a.group(3)))
                if last and last_id > seen:
                    rec = last; break
                time.sleep(0.5)

        if rec:
            results.append(rec)
            acc_s = f" | accept {accept[0]}/{accept[1]}={accept[2]:.1f}%" if accept else ""
            print(f"  round{r+1}: decode {rec['decode_tps']:.1f} | "
                  f"prefill {rec['prefill_tps']:.1f} | TTFT {rec['ttft_ms']:.0f}ms | "
                  f"prompt {rec['prompt_tokens']} cache {rec['cached_tokens']} "
                  f"gen {rec['gen_tokens']}{acc_s}")
            sys.stdout.flush()
        else:
            print(f"  round{r+1}: 未解析到 req# 行")
            sys.stdout.flush()

    try:
        proc.terminate(); proc.wait(timeout=15)
    except Exception:
        try: proc.kill()
        except Exception: pass
    logf.close()

    text = read_log(log_path)
    cap = {}
    m = re.search(r"capacity \| KV ([\d,]+) tokens, (\S+?),", text)
    if m:
        cap["kv_tokens"] = int(m.group(1).replace(",", ""))
        cap["kv_dtype"] = m.group(2)

    out = {"name": name, "note": cfg["note"], "args": cfg["args"],
           "load_ms": round(load_ms), "capacity": cap,
           "peak_mem_mib": peak, "rounds": results}
    if results:
        out["decode_median"] = round(statistics.median([r["decode_tps"] for r in results]), 2)
        out["prefill_median"] = round(statistics.median([r["prefill_tps"] for r in results]), 2)
        out["ttft_median_ms"] = round(statistics.median([r["ttft_ms"] for r in results]), 1)
        out["prompt_median"] = int(statistics.median([r["prompt_tokens"] for r in results]))
    return out


def main() -> int:
    # 进度必须实时可见：stdout 在重定向到文件时是块缓冲，
    # 跑到一半的组看起来像"卡住"，其实引擎一直正常在跑。
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="long_baseline")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.list:
        for k, v in GROUPS.items():
            print(f"{k:22s} {v['note']}")
        return 0

    names = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [n for n in names if n not in GROUPS]
    if unknown:
        print(f"未知组: {unknown}；可用: {list(GROUPS)}")
        return 2

    all_out = []
    for n in names:
        kill_servers()
        all_out.append(run_group(n, GROUPS[n], args.rounds))

    print("\n" + "=" * 96)
    print(f"{'group':22s} {'decode':>8s} {'prefill':>9s} {'TTFT':>8s} "
          f"{'prompt':>7s} {'KV tok':>9s} {'dtype':>8s} {'peak':>7s}")
    print("-" * 96)
    base = next((r for r in all_out if r["name"] == "long_baseline"), None)
    for r in all_out:
        if r.get("error"):
            print(f"{r['name']:22s}  ERROR {r['error']}"); continue
        c = r.get("capacity", {})
        d = ""
        if base and base.get("decode_median") and r.get("decode_median") and r["name"] != "long_baseline":
            d = (f" ({(r['decode_median']-base['decode_median'])/base['decode_median']*100:+.1f}%)")
        print(f"{r['name']:22s} {r.get('decode_median',0):8.1f} {r.get('prefill_median',0):9.1f} "
              f"{r.get('ttft_median_ms',0):8.0f} {r.get('prompt_median',0):7d} "
              f"{c.get('kv_tokens',0):9d} {str(c.get('kv_dtype','')):>8s} "
              f"{r.get('peak_mem_mib',0):7d}{d}")
    print("=" * 96)

    outp = args.out or "D:/ninfer_build/ninfer_speed_ab2_20261127.json"
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    print("已写入", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
