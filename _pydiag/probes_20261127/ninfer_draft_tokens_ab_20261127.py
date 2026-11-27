"""draft-tokens 3 vs 4 的 A/B/A/B 交替复核（2026-11-27）

两轮测量给出相反结论：短 prompt 下 d3=145.3 > d4=143.0，
长 prompt 下 d4=150.5 > d3=146.7。差值都在 2~3%，落在噪声带内，
不能凭单次对比下结论。

按项目铁律（"flint 上看到好看的数字必须先做 A/B/A/B 交替复核"）：
同一进程内交替切换两组配置，反复多轮，消除 GPU 温度/时钟漂移的影响。

每轮：启动引擎 -> 打 2 个固定负载请求 -> 记录 -> 杀掉引擎 -> 换下一组。
交替顺序 A,B,A,B,...，最后看中位数与极差。

用法：
    py -3.12 _pydiag/ninfer_draft_tokens_ab_20261127.py --cycles 3
"""

from __future__ import annotations

import argparse
import json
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
PORT = 8099
HOST = "127.0.0.1"

PROMPT = (
    "请用中文详细解释神经网络训练中的反向传播算法，"
    "包括梯度下降的数学推导、链式法则的应用、"
    "以及在实际工程中常见的优化器选择。至少写三百字。"
)
MAX_TOKENS = 400

BASE_ARGS = [
    "--kv-dtype", "rk8v4",
    "--gdn-state-fp16",
    "--fast-prefill-kernel",
    "--cuda-graph-allowance-mib", "256",
]

VARIANTS = {
    "d3": ["--spec", "mtp", "--draft-tokens", "3"],
    "d4": ["--spec", "mtp", "--draft-tokens", "4"],
}


def gpu_mem_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, errors="replace", timeout=20,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def kill_servers(exclude_pid: int | None = None) -> None:
    """只杀 ninfer-serve。

    注意：不能连后端 supervisor 一起影响。lmloader 的 supervisor 会在
    引擎消失后自动拉起一个新的（占用同一个模型槽），两个实例抢同一张卡
    会双双启动失败——表现为"每轮都无样本"。
    exclude_pid 用于跳过当前组自己的进程。
    """
    if exclude_pid is not None:
        subprocess.run(["taskkill", "/F", "/PID", str(exclude_pid)],
                       capture_output=True, errors="replace")
    else:
        subprocess.run(["taskkill", "/F", "/IM", "ninfer-serve.exe"],
                       capture_output=True, errors="replace")
    for _ in range(60):
        if gpu_mem_mib() < 2500:
            return
        time.sleep(0.5)


def wait_listening(log_path: Path, timeout: float = 300.0) -> bool:
    """等引擎真正 listen，而不是探 TCP 端口。

    实测坑：引擎还在 "loading weights" 时，Windows 就已经接受 8099 的
    TCP 连接了（端口被 bind 但未 listen，connect 仍返回成功）。用端口
    探活会在 0.0s 判定"就绪"，随后请求全部落空，而脚本紧接着 terminate
    把加载中的进程杀掉 —— 表现就是"每轮都无样本"。
    引擎自己会打 `listening on http://...` 那行，它出现在 engine ready 之后，
    才是真正可用的时刻。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            text = log_path.read_bytes().decode("utf-8", errors="replace")
        except Exception:
            text = ""
        if "listening on http://" in text:
            return True
        if "engine ready" not in text and text and "ERROR" in text.upper():
            return False
        time.sleep(0.3)
    return False


def wait_mem_free(threshold: int = 2500, timeout: float = 120.0) -> bool:
    """等显存回落到基线。引擎要 5.88 GiB 权重，抢不到就是启动中途被杀。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if gpu_mem_mib() < threshold:
            return True
        time.sleep(0.5)
    return False


def one_request() -> dict | None:
    payload = json.dumps({
        "model": "ab-test",
        "messages": [{"role": "user", "content": PROMPT}],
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
    try:
        t = (json.loads(raw.decode("utf-8", errors="replace")) or {}).get("timings") or {}
        if not t:
            return None
        return {
            "decode_tps": float(t.get("predicted_per_second", 0)),
            "prefill_tps": float(t.get("prompt_per_second", 0)),
            "prompt_n": int(t.get("prompt_n", 0)),
            "gen_n": int(t.get("predicted_n", 0)),
        }
    except Exception:
        return None


def run_variant(name: str, extra: list[str], reqs: int) -> list[dict]:
    args = [
        str(ENGINE / "ninfer-serve.exe"), str(MODEL),
        "--host", HOST, "--port", str(PORT),
        "--model-id", "ab-test",
        "--max-context", "32768",
        "--kv-capacity", "auto",
    ] + extra + BASE_ARGS

    log_path = Path(f"D:/ninfer_build/dtab_{name}.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT,
                            cwd=str(ENGINE), creationflags=0x08000000)
    out = []
    ready = wait_listening(log_path)
    if ready:
        # 第一发是热身（引擎内部还有 warmup + prefix cache 建立），丢掉
        one_request()
        for _ in range(reqs):
            r = one_request()
            if r:
                out.append(r)
            time.sleep(0.5)
    else:
        print(f"  [{name}] 启动失败，日志尾部：")
        tail = log_path.read_bytes().decode("utf-8", errors="replace")[-800:]
        print("   ", tail.replace("\n", "\n    "))
    try:
        proc.terminate(); proc.wait(timeout=15)
    except Exception:
        try: proc.kill()
        except Exception: pass
    logf.close()
    # 必须等显存归零再返回，否则下一组会撞上这一组的权重
    wait_mem_free()
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=3, help="A,B 交替轮数")
    ap.add_argument("--reqs", type=int, default=2, help="每组每轮取样数")
    args = ap.parse_args()

    data: dict[str, list[dict]] = {"d3": [], "d4": []}
    order = []
    for c in range(args.cycles):
        for name in ("d3", "d4"):
            order.append(name)
            # 启动前必须等显存彻底归零：引擎要 5.88 GiB 权重，
            # 上一组没退干净就会在加载中途被杀。
            wait_mem_free()
            rs = run_variant(name, VARIANTS[name], args.reqs)
            dec = [r["decode_tps"] for r in rs]
            print(f"cycle{c+1} {name}: decode {['%.1f' % x for x in dec]}", flush=True)
            data[name].extend(rs)

    print("\n" + "=" * 72)
    print(f"{'variant':10s} {'n':>3s} {'median':>8s} {'mean':>8s} "
          f"{'min':>8s} {'max':>8s} {'极差%':>7s}")
    print("-" * 72)
    summary = {}
    for name in ("d3", "d4"):
        dec = [r["decode_tps"] for r in data[name]]
        if not dec:
            print(f"{name:10s} 无样本"); continue
        med = statistics.median(dec)
        rng = (max(dec) - min(dec)) / med * 100 if med else 0
        summary[name] = med
        print(f"{name:10s} {len(dec):3d} {med:8.1f} {statistics.mean(dec):8.1f} "
              f"{min(dec):8.1f} {max(dec):8.1f} {rng:7.1f}")
    print("-" * 72)
    if len(summary) == 2:
        pct = (summary["d4"] - summary["d3"]) / summary["d3"] * 100
        print(f"d4 vs d3: {pct:+.1f}%")
        if abs(pct) < 3.0:
            print("结论：差异落在 ±3% 噪声带内 —— 取官方配方值 d=3")
        else:
            print(f"结论：d=4 明显更优")
    print("=" * 72)

    with open("D:/ninfer_build/draft_tokens_ab_20261127.json", "w",
              encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("交替顺序:", " ".join(order))
    return 0


if __name__ == "__main__":
    sys.exit(main())
