"""NInfer 速度 A/B 探针（2026-11-27）

对同一份 Bonsai 2.5 27B artifact，用完全相同的负载跑不同启动参数，
每次记录：decode t/s、prefill t/s、峰值显存、KV 容量、加载耗时。

纪律（照项目铁律）：
- 固定 prompt 文本与 max_tokens，不让生成长度影响吞吐（MTP draft 有孵化期）
- 每组跑 3 轮取中位数，单轮结果不算数
- 每组之间彻底停进程，等显存归零再启下一组

用法：
    py -3.12 _pydiag/ninfer_speed_ab_20261127.py --groups baseline,mtp,rk8v4
    py -3.12 _pydiag/ninfer_speed_ab_20261127.py --list
"""

from __future__ import annotations

import argparse
import json
import os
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

PORT = 8097
HOST = "127.0.0.1"

# 固定负载：prompt 足够长以测出 prefill，max_tokens 固定以稳定 decode
PROMPT = (
    "请用中文详细解释神经网络训练中的反向传播算法，"
    "包括梯度下降的数学推导、链式法则的应用、"
    "以及在实际工程中常见的优化器选择。至少写三百字。"
)
MAX_TOKENS = 400

# 各组启动参数。基线 = 当前线上配置（router.py 里那套）。
GROUPS: dict[str, dict] = {
    # 现状：bf16 KV，无投机解码，无 CUDA Graph 显式开启
    "baseline": {
        "args": [],
        "note": "线上现状：bf16 KV / 无 spec",
    },
    # 官方配方 bonsai2.5-27b-mtp.ini 的三项
    "mtp": {
        "args": ["--spec", "mtp", "--draft-tokens", "3"],
        "note": "官方 MTP 配方：spec=mtp draft-tokens=3",
    },
    "rk8v4": {
        "args": ["--kv-dtype", "rk8v4"],
        "note": "KV 压缩到 rk8v4（官方配方用）",
    },
    "rk8v4_fast": {
        "args": ["--kv-dtype", "rk8v4", "--fast-prefill-kernel"],
        "note": "rk8v4 + fast prefill kernel",
    },
    "cublas": {
        "args": ["--prefill-cublas", "--prefill-chunk", "4096"],
        "note": "prefill 交给 cuBLAS + 大 chunk",
    },
    "cudagraph": {
        "args": ["--cuda-graph-allowance-mib", "256"],
        "note": "给 CUDA Graph 留足 allowance",
    },
    # 组合：官方配方 + prefill 加速 + graph allowance
    "combo": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--prefill-cublas", "--prefill-chunk", "4096",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "官方配方全开 + prefill cublas + graph allowance",
    },
    "combo_nospec": {
        "args": [
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--prefill-cublas", "--prefill-chunk", "4096",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "同 combo 但去掉 spec（若 artifact 无 MTP 头则等价）",
    },
    # MTP 参数扫描：draft-tokens 越多，单轮验证越宽，接受率不足时反而更慢
    "mtp_d1": {"args": ["--spec", "mtp", "--draft-tokens", "1"],
               "note": "MTP 1 draft"},
    "mtp_d2": {"args": ["--spec", "mtp", "--draft-tokens", "2"],
               "note": "MTP 2 drafts"},
    "mtp_d4": {"args": ["--spec", "mtp", "--draft-tokens", "4"],
               "note": "MTP 4 drafts"},
    "mtp_d5": {"args": ["--spec", "mtp", "--draft-tokens", "5"],
               "note": "MTP 5 drafts"},
    "mtp_d6": {"args": ["--spec", "mtp", "--draft-tokens", "6"],
               "note": "MTP 6 drafts"},
    "mtp_d3_adaptive": {
        "args": ["--spec", "mtp", "--draft-tokens", "6", "--adaptive-mtp"],
        "note": "MTP 6 drafts + adaptive-mtp（按存活率自动调宽）",
    },
    # 最优 MTP + rk8v4 KV（腾出显存给更长上下文）
    "best": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "note": "MTP3 + rk8v4 + gdn-fp16 + fast-prefill + graph allowance",
    },
    # 长上下文：rk8v4 下 KV 容量翻 2.5 倍，能不能吃下 WorkBuddy 注入的 30~80k token
    "best_64k": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "max_context": 65536,
        "note": "best 但 max-context 提到 65536",
    },
    "best_256k": {
        "args": [
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4",
            "--gdn-state-fp16",
            "--fast-prefill-kernel",
            "--cuda-graph-allowance-mib", "256",
        ],
        "max_context": 262144,
        "note": "best 但 max-context 提到 262144（官方配方同档）",
    },
}

RE_DONE = re.compile(
    r"req#(\d+)\s+done\b.*?"
    r"\bprompt\s+(\d+)\s*\|\s*output\s+(\d+)\s*\|\s*"
    r"cache\s+(\d+)\s*\([\d.]+%\).*?"
    r"TTFT\s+([\d.]+)\s*(ms|s)\s*\|\s*total\s+([\d.]+)\s*(ms|s).*?"
    r"prefill\s+([\d.]+)\s*(k?) tok/s\s*\|\s*decode\s+([\d.]+)\s*(k?) tok/s"
)


def gpu_mem_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, errors="replace", timeout=20,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def wait_port(up: bool, timeout: float) -> bool:
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = socket.socket()
        s.settimeout(1.0)
        try:
            s.connect((HOST, PORT))
            s.close()
            if up:
                return True
        except Exception:
            if not up:
                return True
        finally:
            try:
                s.close()
            except Exception:
                pass
        time.sleep(0.5)
    return False


def kill_servers() -> None:
    subprocess.run(["taskkill", "/F", "/IM", "ninfer-serve.exe"],
                   capture_output=True, errors="replace")
    subprocess.run(["taskkill", "/F", "/IM", "ninfer.exe"],
                   capture_output=True, errors="replace")
    # 等显存回落到基线（其它程序如 ComfyUI 也会占一点）
    for _ in range(60):
        if gpu_mem_mib() < 2500:
            return
        time.sleep(0.5)


def read_log(path: Path) -> str:
    """引擎日志里可能有非 UTF-8 字节（GBK 控制台输出），一律替换而非崩掉。"""
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except Exception:
        return ""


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
        "prompt_tokens": int(g[1]),
        "gen_tokens": int(g[2]),
        "cached_tokens": int(g[3]),
        "ttft_ms": to_ms(g[4], g[5]),
        "total_ms": to_ms(g[6], g[7]),
        "prefill_tps": to_rate(g[8], g[9]),
        "decode_tps": to_rate(g[10], g[11]),
    }


def run_group(name: str, cfg: dict, rounds: int = 3) -> dict:
    max_ctx = str(cfg.get("max_context", 32768))
    args = [
        str(ENGINE / "ninfer-serve.exe"),
        str(MODEL),
        "--host", HOST, "--port", str(PORT),
        "--model-id", "ab-test",
        "--max-context", max_ctx,
        "--kv-capacity", "auto",
    ] + cfg["args"]

    log_path = Path(f"D:/ninfer_build/ab_{name}.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")

    print(f"\n=== [{name}] {cfg['note']} ===")
    print("  args:", " ".join(cfg["args"]) or "(baseline)")
    sys.stdout.flush()

    t0 = time.time()
    proc = subprocess.Popen(
        args, stdout=logf, stderr=subprocess.STDOUT,
        cwd=str(ENGINE), creationflags=0x08000000,  # CREATE_NO_WINDOW
    )

    ok = False
    load_ms = 0.0
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        if wait_port(True, 1.0):
            load_ms = (time.time() - t0) * 1000.0
            ok = True
            break
    if not ok:
        logf.flush()
        print(f"  !! 启动失败（rc={proc.poll()}）")
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        print(tail)
        try:
            proc.kill()
        except Exception:
            pass
        logf.close()
        kill_servers()
        return {"name": name, "error": "start_failed", "log_tail": tail}

    print(f"  启动耗时 {load_ms:.0f} ms，显存 {gpu_mem_mib()} MiB")
    sys.stdout.flush()

    # 抓引擎自报的容量信息
    cap_info = {}
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://{HOST}:{PORT}/v1/load", timeout=10) as r:
            load = json.load(r)
        cap = load.get("capacity", {})
        cap_info = {
            "kv_capacity": cap.get("kv_tokens"),
            "kv_dtype": cap.get("kv_dtype"),
        }
    except Exception as e:
        cap_info = {"load_error": str(e)}

    # 逐轮跑请求
    results = []
    peak_mem = gpu_mem_mib()
    seen_req_id = 0
    for r in range(rounds):
        payload = json.dumps({
            "model": "ab-test",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
        })
        # 用 stdin 传，避免命令行长度限制
        req = subprocess.Popen(
            ["curl", "-s", "-m", "300", "-X", "POST",
             f"http://{HOST}:{PORT}/v1/chat/completions",
             "-H", "Content-Type: application/json",
             "-d", "@-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        req.communicate(input=payload.encode("utf-8"), timeout=320)
        # 请求期间采样显存峰值
        for _ in range(6):
            peak_mem = max(peak_mem, gpu_mem_mib())
            time.sleep(0.25)
        # 引擎 stdout 重定向到文件时是块缓冲，req# 行可能延后落盘。
        # 按 req 序号递增等待新行，否则会误判成"没解析到"。
        rec = None
        deadline = time.time() + 90
        while time.time() < deadline:
            last = None
            last_id = seen_req_id
            for line in read_log(log_path).splitlines():
                p = parse_done(line)
                if p:
                    last = p
                    m2 = RE_DONE.search(line)
                    if m2:
                        last_id = max(last_id, int(m2.group(1)))
            if last and last_id > seen_req_id:
                rec = last
                seen_req_id = last_id
                break
            time.sleep(0.5)
        if rec:
            results.append(rec)
            print(f"  round{r+1}: decode {rec['decode_tps']:.1f} t/s | "
                  f"prefill {rec['prefill_tps']:.1f} t/s | "
                  f"TTFT {rec['ttft_ms']:.0f} ms | "
                  f"prompt {rec['prompt_tokens']} gen {rec['gen_tokens']}")
            sys.stdout.flush()
        else:
            print(f"  round{r+1}: 未从日志解析到 req# 行")
            sys.stdout.flush()

    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    logf.close()

    # 提取引擎自报的容量行
    log_text = read_log(log_path)
    m = re.search(
        r"capacity \| KV ([\d,]+) tokens, (\S+?),\s*\S+ \| pages [\d,]+/[\d,]+ "
        r"\| runtime ([\d.]+) GiB \| free ([\d.]+) (MiB|GiB)",
        log_text,
    )
    if m:
        cap_info.update({
            "kv_tokens": int(m.group(1).replace(",", "")),
            "kv_dtype": m.group(2),
            "runtime_gib": float(m.group(3)),
            "free_mib": (float(m.group(4)) * 1024 if m.group(5) == "GiB"
                         else float(m.group(4))),
        })
    else:
        cap_info["log_tail"] = log_text[-1200:]

    out = {"name": name, "note": cfg["note"], "args": cfg["args"],
           "load_ms": round(load_ms), "capacity": cap_info, "rounds": results,
           "peak_mem_mib": peak_mem}
    if results:
        dec = [r["decode_tps"] for r in results]
        pre = [r["prefill_tps"] for r in results]
        out["decode_median"] = round(statistics.median(dec), 2)
        out["decode_all"] = [round(x, 2) for x in dec]
        out["prefill_median"] = round(statistics.median(pre), 2)
        out["prefill_all"] = [round(x, 2) for x in pre]
        out["ttft_median_ms"] = round(statistics.median([r["ttft_ms"] for r in results]), 1)
        print(f"  >> 中位: decode {out['decode_median']} t/s | "
              f"prefill {out['prefill_median']} t/s | "
              f"TTFT {out['ttft_median_ms']} ms")
    kill_servers()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="baseline")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.list:
        for k, v in GROUPS.items():
            print(f"{k:16s} {v['note']}")
            print(f"{'':16s} args: {' '.join(v['args']) or '(baseline)'}")
        return 0

    names = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [n for n in names if n not in GROUPS]
    if unknown:
        print(f"未知组: {unknown}；可用: {list(GROUPS)}")
        return 2

    all_out = []
    for n in names:
        kill_servers()
        all_out.append(run_group(n, GROUPS[n], rounds=args.rounds))

    print("\n" + "=" * 92)
    print(f"{'group':16s} {'decode':>8s} {'prefill':>8s} {'TTFT':>7s} "
          f"{'KV tok':>9s} {'dtype':>8s} {'freeMiB':>8s} {'peakMiB':>8s} {'load':>6s}")
    print("-" * 92)
    base = next((r for r in all_out if r["name"] == "baseline"), None)
    for r in all_out:
        if r.get("error"):
            print(f"{r['name']:16s}  ERROR {r['error']}")
            continue
        c = r.get("capacity", {})
        delta = ""
        if base and base.get("decode_median") and r.get("decode_median") and r["name"] != "baseline":
            pct = (r["decode_median"] - base["decode_median"]) / base["decode_median"] * 100
            delta = f" ({pct:+.1f}%)"
        print(f"{r['name']:16s} {r.get('decode_median', 0):8.1f} "
              f"{r.get('prefill_median', 0):8.1f} {r.get('ttft_median_ms', 0):7.0f} "
              f"{c.get('kv_tokens', 0):9d} {str(c.get('kv_dtype', '')):>8s} "
              f"{c.get('free_mib', 0):8.0f} {r.get('peak_mem_mib', 0):8d} "
              f"{r.get('load_ms', 0):6.0f}{delta}")
    print("=" * 92)

    outp = args.out or "D:/ninfer_build/ninfer_speed_ab_20261127.json"
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    print("已写入", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
