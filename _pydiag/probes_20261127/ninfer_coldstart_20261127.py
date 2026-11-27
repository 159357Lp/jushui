"""NInfer 冷启动时序探针 — 判定 /health 200 是否等价于「模型真的加载完」。

问题：lmloader 的 `_wait_for_health` 对非 strata 引擎只看 HTTP 200 就认为
就绪。Strata 就踩过这个坑（端口一绑就 200、body 里才是真话）。NInfer 的
/health 也回 `{"status":"ok"}`，必须实测它在「端口已绑、权重还没灌完」的
窗口里是不是也 200 —— 若是，接进掬水就是新的假绿灯。

探针做法：从 t0 起每 100ms 同时打 /health、/v1/models、/v1/load，
记录三者各自第一次「说真话」的时刻，并把引擎 stdout/stderr 逐行打时间戳。

用法：
    py -3.12 _pydiag/ninfer_coldstart_20261127.py [--port 8091]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

NINFER_DIR = Path(
    r"D:\ninfer_build\nwin\ninfer-windows-x64-cuda13.4-sm75-80-86-89-120a-cbb6b024405c"
)
SERVE = NINFER_DIR / "ninfer-serve.exe"
MODEL = Path(r"D:\ninfer_build\wavecut-bonsai25.ninfer")


def get(url: str, timeout: float = 1.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception:
        return None, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=32768)
    args = ap.parse_args()

    if not SERVE.is_file():
        print(f"FAIL: 找不到 {SERVE}")
        return 2
    if not MODEL.is_file():
        print(f"FAIL: 找不到 {MODEL}")
        return 2

    cmd = [
        str(SERVE), str(MODEL),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--model-id", "coldstart-probe",
        "--max-context", str(args.ctx),
        "--kv-capacity", "auto",
    ]
    print("CMD:", " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=str(NINFER_DIR),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, text=True, encoding="utf-8", errors="replace",
    )

    timeline: list[tuple[float, str]] = []
    lock = threading.Lock()

    def note(msg: str) -> None:
        with lock:
            timeline.append((time.perf_counter() - t0, msg))
        print(f"[{time.perf_counter() - t0:7.3f}s] {msg}", flush=True)

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                note(f"LOG| {line[:160]}")

    th = threading.Thread(target=pump, daemon=True)
    th.start()

    base = f"http://127.0.0.1:{args.port}"
    first_health_200: float | None = None
    first_models_loaded: float | None = None
    first_load_capacity: float | None = None
    deadline = t0 + 180.0
    samples = 0

    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            note(f"PROCESS EXITED rc={proc.returncode}")
            break
        now = time.perf_counter() - t0
        samples += 1

        code, body = get(f"{base}/health")
        if code == 200 and first_health_200 is None:
            first_health_200 = now
            note(f"EVENT /health 首次 200  body={body.strip()[:120]}")

        code, body = get(f"{base}/v1/models")
        if code == 200 and first_models_loaded is None:
            try:
                data = json.loads(body)
                item = (data.get("data") or [{}])[0]
                st = (item.get("status") or {}).get("value")
                if st == "loaded":
                    first_models_loaded = now
                    note(f"EVENT /v1/models status=loaded")
            except Exception:
                pass

        code, body = get(f"{base}/v1/load")
        if code == 200 and first_load_capacity is None and '"capacity"' in body:
            first_load_capacity = now
            note("EVENT /v1/load 首次返回 capacity")

        if all(v is not None for v in
               (first_health_200, first_models_loaded, first_load_capacity)):
            break
        time.sleep(0.1)

    print("\n===== 时序汇总 =====")
    print(f"/health      首次 200      : {first_health_200}")
    print(f"/v1/models   status=loaded : {first_models_loaded}")
    print(f"/v1/load     首次 capacity : {first_load_capacity}")
    print(f"轮询次数: {samples}")

    verdict = "UNKNOWN"
    if first_health_200 is not None and first_models_loaded is not None:
        delta = first_models_loaded - first_health_200
        if delta > 0.3:
            verdict = f"FALSE-GREEN: health 早于 loaded {delta:.2f}s"
        else:
            verdict = f"OK: health 与 loaded 基本同时（Δ={delta:+.2f}s）"
    print("判定:", verdict)

    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
