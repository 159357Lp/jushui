"""掬水后端性能探针：管理接口 / 代理链开销 / 日志与 DB 固定成本。

只读探测，不改任何配置、不触发模型行为变更。
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8900"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def req(path, timeout=120):
    t0 = time.perf_counter()
    try:
        with OPENER.open(BASE + path, timeout=timeout) as r:
            body = r.read()
            code = r.status
    except urllib.error.HTTPError as e:
        body = e.read()
        code = e.code
    return time.perf_counter() - t0, code, body


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bench_path(path, n=8, timeout=120, warm=1):
    rows = []
    size = 0
    code = 0
    for i in range(n + warm):
        dt, code, body = req(path, timeout=timeout)
        if i >= warm:
            rows.append(dt)
            size = len(body)
    return {
        "path": path,
        "n": len(rows),
        "size_kb": round(size / 1024, 1),
        "http": code,
        "min_ms": round(min(rows) * 1000, 1),
        "p50_ms": round(statistics.median(rows) * 1000, 1),
        "p95_ms": round(pct(rows, 95) * 1000, 1),
        "max_ms": round(max(rows) * 1000, 1),
    }


PATHS = [
    "/health",
    "/v1/models",
    "/api/models",
    "/api/models/loaded",
    "/api/models/run-stats?recent=200",
    "/api/vram-arbiter/status",
    "/api/config",
]

print("=== 管理接口耗时（warmup 1 + n=8）===")
rows = []
for p in PATHS:
    try:
        r = bench_path(p)
    except Exception as e:  # noqa: BLE001
        r = {"path": p, "error": str(e)[:160]}
    rows.append(r)
    print(json.dumps(r, ensure_ascii=False))

# ---- 文件系统固定成本 ----
print("\n=== 文件/目录成本 ===")
lm = r"D:\掬水\lmloader"


def dsize(p):
    try:
        return os.path.getsize(p)
    except OSError:
        return -1


for p in [
    os.path.join(lm, "lmloader.db"),
    os.path.join(lm, "logs", "server.log"),
    os.path.join(lm, "lmloader.log"),
]:
    print(f"{p}: {dsize(p)/1048576:.1f} MB")

t0 = time.perf_counter()
n = 0
for root, dirs, files in os.walk(os.path.join(lm, "models")):
    for f in files:
        if f.endswith((".gguf", ".safetensors")):
            n += 1
scan_ms = (time.perf_counter() - t0) * 1000
print(f"models 目录遍历: {scan_ms:.1f} ms, 命中 {n} 个权重文件")

# ---- SQLite 查询成本 ----
print("\n=== SQLite ===")
import sqlite3

db = os.path.join(lm, "lmloader.db")
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
cur = con.cursor()
tables = [r[0] for r in cur.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
print("tables:", tables)
for t in tables:
    try:
        cnt = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        idx = cur.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='index' AND tbl_name=?",
            (t,)).fetchall()
        t0 = time.perf_counter()
        cur.execute(f"SELECT * FROM {t} LIMIT 200").fetchall()
        q_ms = (time.perf_counter() - t0) * 1000
        print(f"{t:<28} rows={cnt:<7} idx={len(idx):<2} scan200={q_ms:6.2f} ms")
    except Exception as e:  # noqa: BLE001
        print(f"{t:<28} ERR {e}")

# 关键表按时间排序查询成本
for t in tables:
    cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
    tcol = next((c for c in cols if c.lower() in ("ts", "created_at", "timestamp", "time")), None)
    if not tcol:
        continue
    sql = f"SELECT * FROM {t} ORDER BY {tcol} DESC LIMIT 200"
    plan = cur.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
    t0 = time.perf_counter()
    cur.execute(sql).fetchall()
    print(f"ORDER BY {tcol:<14} {t:<24} {(time.perf_counter()-t0)*1000:7.2f} ms | plan={plan}")
con.close()
print("\nDONE")
