"""把 2026-11-27 的 NInfer 实验数据归一化成数据集主表。

输入（全部在 raw_20261127/ 下，原始文件不改一字）：
  - ninfer_speed_ab_20261127.json    第一轮（短 prompt，端口 8097）
  - ninfer_speed_ab2_20261127.json   第二轮（长 prompt，端口 8098）
  - draft_tokens_ab_20261127.json    d3/d4 A/B 交替复核（端口 8099）
  - logs/*.log                      33 份引擎日志（第一轮 13 组探索只在日志里，
                                     JSON 没存下来，靠日志补）

输出：
  - speed_records_2026-11-27.csv    主表，一次测量一行
  - run_config_snapshot_2026-11-27.json  引擎配置快照 + DB 落地记录

设计约束（沿用 11-15 数据集的做法）：
  - 中位/最低/最高/极差一律现算，不抄探针自报的 median。
  - 日志是第一轮 13 组探索组的唯一数据源，日志解析必须能独立还原一组配置。
  - 结论列写「这组数据支持什么决定」，不写「跑得挺快」。

用法：
    py -3.12 _pydiag/make_speed_records_20261127.py --check
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_20261127"
LOGS = RAW / "logs"
OUT_CSV = HERE / "speed_records_2026-11-27.csv"
OUT_SNAP = HERE / "run_config_snapshot_2026-11-27.json"
OUT_LIVE_CSV = HERE / "live_records_2026-11-27.csv"

DB_PATH = HERE.parent / "lmloader.db"

MODEL_NAME = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
ENGINE_BUILD = "ninfer 2026-11-27.1+cbb6b02 (nvcc 13.4.92, sm120a)"

# 引擎日志里的 req#N done 行。
# 两个坑：
#  1) cache 字段可能是 "cache 0 (0.0%)" 也可能是
#     "cache 81 (92.0%, shared prefix)" —— 百分比后面还带文字，
#     所以不能要求 "%)" 紧跟，要允许 "%)" 后面跟逗号。
#  2) prompt / output 的千分位带逗号（"prompt 4,681"），要去逗号。
RE_DONE = re.compile(
    r"req#(\d+)\s+done\b.*?"
    r"\bprompt\s+([\d,]+)\s*\|\s*output\s+([\d,]+)\s*\|\s*"
    r"cache\s+([\d,]+)\s*\([\d.]+%[^)]*\).*?"
    r"TTFT\s+([\d.]+)\s*(ms|s)\s*\|\s*total\s+([\d.]+)\s*(ms|s).*?"
    r"prefill\s+([\d.]+)\s*(k?) tok/s\s*\|\s*decode\s+([\d.]+)\s*(k?) tok/s"
)
RE_CAP = re.compile(
    r"capacity \| KV ([\d,]+) tokens, (\S+?), (\S+?) \| pages [\d,]+/[\d,]+ "
    r"\| runtime ([\d.]+) GiB \| free ([\d.]+) (MiB|GiB|B)"
)
RE_ACCEPT = re.compile(
    r"(?:mixed speculation accepted|mtp accepted) ([\d,]+)/([\d,]+) \(([\d.]+)%\)"
)
RE_READY = re.compile(r"engine ready \| .*?\| total ([\d.]+)s")
RE_WEIGHTS = re.compile(r"weights ready \| ([\d.]+) GiB \| ([\d.]+)s \| ([\d.]+) GiB/s")
RE_GRAPH = re.compile(r"CUDA graphs ready \| (\d+) ms")
RE_HOSTKV = re.compile(r"host KV pinned \| ([\d.]+) GiB \| (\d+) ms")

# 第一轮 13 组探索组的启动参数。JSON 里只存了 4 组（baseline/best/best_64k/
# best_256k），另外 13 组当时只打了日志，参数在这里补回。
# 参数与 probes_20261127/ninfer_speed_ab_20261127.py 的 GROUPS 定义逐字一致。
AB1_EXPLORE_ARGS: dict[str, list[str]] = {
    "mtp": ["--spec", "mtp", "--draft-tokens", "3"],
    "rk8v4": ["--kv-dtype", "rk8v4"],
    "rk8v4_fast": ["--kv-dtype", "rk8v4", "--fast-prefill-kernel"],
    "cublas": ["--prefill-cublas", "--prefill-chunk", "4096"],
    "cudagraph": ["--cuda-graph-allowance-mib", "256"],
    "combo": [
        "--spec", "mtp", "--draft-tokens", "3",
        "--kv-dtype", "rk8v4",
        "--gdn-state-fp16",
        "--fast-prefill-kernel",
        "--prefill-cublas", "--prefill-chunk", "4096",
        "--cuda-graph-allowance-mib", "256",
    ],
    "combo_nospec": [
        "--kv-dtype", "rk8v4",
        "--gdn-state-fp16",
        "--fast-prefill-kernel",
        "--prefill-cublas", "--prefill-chunk", "4096",
        "--cuda-graph-allowance-mib", "256",
    ],
    "mtp_d1": ["--spec", "mtp", "--draft-tokens", "1"],
    "mtp_d2": ["--spec", "mtp", "--draft-tokens", "2"],
    "mtp_d4": ["--spec", "mtp", "--draft-tokens", "4"],
    "mtp_d5": ["--spec", "mtp", "--draft-tokens", "5"],
    "mtp_d6": ["--spec", "mtp", "--draft-tokens", "6"],
    "mtp_d3_adaptive": ["--spec", "mtp", "--draft-tokens", "6", "--adaptive-mtp"],
}

AB1_EXPLORE_NOTE = {
    "mtp": "官方 MTP 配方：spec=mtp draft-tokens=3",
    "rk8v4": "KV 压缩到 rk8v4（官方配方用）",
    "rk8v4_fast": "rk8v4 + fast prefill kernel",
    "cublas": "prefill 交给 cuBLAS + 大 chunk",
    "cudagraph": "给 CUDA Graph 留足 allowance",
    "combo": "官方配方全开 + prefill cublas + graph allowance",
    "combo_nospec": "同 combo 但去掉 spec（若 artifact 无 MTP 头则等价）",
    "mtp_d1": "MTP 1 draft",
    "mtp_d2": "MTP 2 drafts",
    "mtp_d4": "MTP 4 drafts",
    "mtp_d5": "MTP 5 drafts",
    "mtp_d6": "MTP 6 drafts",
    "mtp_d3_adaptive": "MTP 6 drafts + adaptive-mtp（按存活率自动调宽）",
}

# 第一轮日志文件名 -> 组名（除 best* 外都是 ab_<name>.log）
AB1_LOG_PREFIX = "ab_"
AB2_LOG_PREFIX = "ab2_"
DTAB_LOG_PREFIX = "dtab_"


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_log(path: Path) -> dict | None:
    """从一份引擎日志还原一组完整的实验记录。

    返回 None 表示这份日志没有可用的测量（例如引擎启动就挂了）。
    """
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except Exception:
        return None

    rounds = []
    for line in text.splitlines():
        m = RE_DONE.search(line)
        if not m:
            continue
        g = m.groups()

        def to_ms(val: str, unit: str) -> float:
            v = float(val)
            return v * 1000.0 if unit == "s" else v

        def to_rate(val: str, k: str) -> float:
            v = float(val)
            return v * 1000.0 if k else v

        rounds.append({
            "req_id": int(g[0]),
            "prompt_tokens": int(g[1].replace(",", "")),
            "gen_tokens": int(g[2].replace(",", "")),
            "cached_tokens": int(g[3].replace(",", "")),
            "ttft_ms": to_ms(g[4], g[5]),
            "total_ms": to_ms(g[6], g[7]),
            "prefill_tps": to_rate(g[8], g[9]),
            "decode_tps": to_rate(g[10], g[11]),
        })
    if not rounds:
        return None

    cap = {}
    m = RE_CAP.search(text)
    if m:
        unit = m.group(6)
        free_raw = float(m.group(5))
        cap = {
            "kv_tokens": int(m.group(1).replace(",", "")),
            "kv_dtype": m.group(2),
            "kv_mode": m.group(3),
            "runtime_gib": float(m.group(4)),
            "free_mib": (free_raw * 1024 if unit == "GiB"
                         else free_raw / (1024 * 1024) if unit == "B"
                         else free_raw),
        }

    accept = []
    for a, b, pct in RE_ACCEPT.findall(text):
        accept.append({
            "accepted": int(a.replace(",", "")),
            "total": int(b.replace(",", "")),
            "pct": float(pct),
        })

    m = RE_READY.search(text)
    engine_ready_s = float(m.group(1)) if m else None
    m = RE_WEIGHTS.search(text)
    weights = ({"gib": float(m.group(1)), "seconds": float(m.group(2)),
                "gib_per_s": float(m.group(3))} if m else None)
    m = RE_GRAPH.search(text)
    graph_ms = int(m.group(1)) if m else None
    m = RE_HOSTKV.search(text)
    host_kv = ({"gib": float(m.group(1)), "ms": int(m.group(2))} if m else None)

    return {
        "rounds": rounds,
        "capacity": cap,
        "accept": accept,
        "engine_ready_s": engine_ready_s,
        "weights": weights,
        "graph_ms": graph_ms,
        "host_kv": host_kv,
    }


def stat_block(rounds: list[dict]) -> dict:
    """从中位/极差现算统计量，不抄探针自报值。"""
    dec = [r["decode_tps"] for r in rounds]
    pre = [r["prefill_tps"] for r in rounds]
    ttft = [r["ttft_ms"] for r in rounds]
    med = statistics.median(dec)
    return {
        "rounds": len(rounds),
        "decode_median": round(med, 2),
        "decode_min": round(min(dec), 2),
        "decode_max": round(max(dec), 2),
        "decode_spread_pct": round((max(dec) - min(dec)) / med * 100, 2) if med else 0.0,
        "decode_all": [round(x, 2) for x in dec],
        "prefill_median": round(statistics.median(pre), 2),
        "ttft_median_ms": round(statistics.median(ttft), 1),
        "prompt_median": int(statistics.median([r["prompt_tokens"] for r in rounds])),
        "gen_median": int(statistics.median([r["gen_tokens"] for r in rounds])),
    }


def arg_flags(args: list[str]) -> dict:
    """把启动参数拆成可比对的结构化列。"""
    f = {
        "spec": "none",
        "draft_tokens": 0,
        "kv_dtype": "-",
        "gdn_fp16": 0,
        "fast_prefill": 0,
        "prefill_cublas": 0,
        "prefill_chunk": 0,
        "graph_allow_mib": 0,
        "adaptive_mtp": 0,
        "lm_head_draft": 0,
        "full_draft_head": 0,
        "gpu_clock_floor": 0,
    }
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--spec" and i + 1 < len(args):
            f["spec"] = args[i + 1]
            i += 2
        elif a == "--draft-tokens" and i + 1 < len(args):
            f["draft_tokens"] = int(args[i + 1])
            i += 2
        elif a == "--kv-dtype" and i + 1 < len(args):
            f["kv_dtype"] = args[i + 1]
            i += 2
        elif a == "--cuda-graph-allowance-mib" and i + 1 < len(args):
            f["graph_allow_mib"] = int(args[i + 1])
            i += 2
        elif a == "--prefill-chunk" and i + 1 < len(args):
            f["prefill_chunk"] = int(args[i + 1])
            i += 2
        elif a == "--gpu-clock-floor" and i + 1 < len(args):
            f["gpu_clock_floor"] = int(args[i + 1])
            i += 2
        elif a == "--gdn-state-fp16":
            f["gdn_fp16"] = 1
            i += 1
        elif a == "--fast-prefill-kernel":
            f["fast_prefill"] = 1
            i += 1
        elif a == "--prefill-cublas":
            f["prefill_cublas"] = 1
            i += 1
        elif a == "--adaptive-mtp":
            f["adaptive_mtp"] = 1
            i += 1
        elif a == "--lm-head-draft":
            f["lm_head_draft"] = 1
            i += 1
        elif a == "--full-draft-head":
            f["full_draft_head"] = 1
            i += 1
        else:
            i += 1
    return f


FIELDS = [
    "批次", "实验组", "引擎参数", "spec", "draft_tokens", "kv_dtype",
    "gdn_fp16", "fast_prefill", "prefill_cublas", "prefill_chunk",
    "graph_allow_mib", "adaptive_mtp", "lm_head_draft", "full_draft_head",
    "gpu_clock_floor", "max_context", "prompt_tok", "gen_tok", "轮数",
    "中位decode", "最低decode", "最高decode", "极差pct",
    "中位prefill", "中位ttft_ms", "峰值显存MiB",
    "kv_tokens", "kv_runtime_gib", "free_mib",
    "engine_ready_s", "weights_s", "mtp接受率pct", "接受率样本",
    "结论", "备注",
]


def rows_from_ab1_json(records: list[dict]) -> list[dict]:
    rows = []
    for rec in records:
        rounds = rec.get("rounds") or []
        if not rounds:
            continue
        st = stat_block(rounds)
        cap = rec.get("capacity") or {}
        flags = arg_flags(rec.get("args") or [])
        max_ctx = 32768
        if rec["name"] == "best_64k":
            max_ctx = 65536
        elif rec["name"] == "best_256k":
            max_ctx = 262144
        rows.append({
            "批次": "ab1",
            "实验组": rec["name"],
            "引擎参数": " ".join(rec.get("args") or []) or "(baseline)",
            **flags,
            "max_context": max_ctx,
            "prompt_tok": st["prompt_median"],
            "gen_tok": st["gen_median"],
            "轮数": st["rounds"],
            "中位decode": st["decode_median"],
            "最低decode": st["decode_min"],
            "最高decode": st["decode_max"],
            "极差pct": st["decode_spread_pct"],
            "中位prefill": st["prefill_median"],
            "中位ttft_ms": st["ttft_median_ms"],
            "峰值显存MiB": rec.get("peak_mem_mib", ""),
            "kv_tokens": cap.get("kv_tokens", 0),
            "kv_runtime_gib": cap.get("runtime_gib", ""),
            "free_mib": round(cap.get("free_mib", 0), 1) if cap.get("free_mib") else "",
            "engine_ready_s": "",
            "weights_s": "",
            "mtp接受率pct": "",
            "接受率样本": 0,
            "结论": "",
            "备注": rec.get("note", ""),
        })
    return rows


def rows_from_ab2_json(records: list[dict]) -> list[dict]:
    rows = []
    for rec in records:
        rounds = rec.get("rounds") or []
        if not rounds:
            continue
        st = stat_block(rounds)
        cap = rec.get("capacity") or {}
        flags = arg_flags(rec.get("args") or [])
        rows.append({
            "批次": "ab2",
            "实验组": rec["name"],
            "引擎参数": " ".join(rec.get("args") or []) or "(baseline)",
            **flags,
            "max_context": 32768,
            "prompt_tok": st["prompt_median"],
            "gen_tok": st["gen_median"],
            "轮数": st["rounds"],
            "中位decode": st["decode_median"],
            "最低decode": st["decode_min"],
            "最高decode": st["decode_max"],
            "极差pct": st["decode_spread_pct"],
            "中位prefill": st["prefill_median"],
            "中位ttft_ms": st["ttft_median_ms"],
            "峰值显存MiB": rec.get("peak_mem_mib", ""),
            "kv_tokens": cap.get("kv_tokens", 0),
            "kv_runtime_gib": "",
            "free_mib": "",
            "engine_ready_s": "",
            "weights_s": "",
            "mtp接受率pct": "",
            "接受率样本": 0,
            "结论": "",
            "备注": rec.get("note", ""),
        })
    return rows


def rows_from_ab1_logs() -> list[dict]:
    """第一轮 13 组探索组：JSON 没存，只有日志。"""
    rows = []
    for name, args in AB1_EXPLORE_ARGS.items():
        path = LOGS / f"{AB1_LOG_PREFIX}{name}.log"
        if not path.is_file():
            continue
        parsed = parse_log(path)
        if not parsed:
            continue
        st = stat_block(parsed["rounds"])
        cap = parsed["capacity"]
        flags = arg_flags(args)
        acc = parsed["accept"]
        acc_pct = round(statistics.median([a["pct"] for a in acc]), 1) if acc else ""
        rows.append({
            "批次": "ab1-explore",
            "实验组": name,
            "引擎参数": " ".join(args) or "(baseline)",
            **flags,
            "max_context": 32768,
            "prompt_tok": st["prompt_median"],
            "gen_tok": st["gen_median"],
            "轮数": st["rounds"],
            "中位decode": st["decode_median"],
            "最低decode": st["decode_min"],
            "最高decode": st["decode_max"],
            "极差pct": st["decode_spread_pct"],
            "中位prefill": st["prefill_median"],
            "中位ttft_ms": st["ttft_median_ms"],
            "峰值显存MiB": "",
            "kv_tokens": cap.get("kv_tokens", 0),
            "kv_runtime_gib": cap.get("runtime_gib", ""),
            "free_mib": round(cap.get("free_mib", 0), 1) if cap.get("free_mib") else "",
            "engine_ready_s": parsed["engine_ready_s"] or "",
            "weights_s": parsed["weights"]["seconds"] if parsed["weights"] else "",
            "mtp接受率pct": acc_pct,
            "接受率样本": len(acc),
            "结论": "",
            "备注": AB1_EXPLORE_NOTE.get(name, ""),
        })
    return rows


def rows_from_dtab(data: dict) -> list[dict]:
    """draft-tokens d3/d4 的 A/B/A/B 交替复核。

    JSON 里有 3 轮 × 2 请求 = 6 个样本（交替采的），日志只留最后一轮
    （每轮覆盖同名日志），所以 decode 统计以 JSON 为准，容量与接受率取自日志。
    JSON 的 prompt_n 字段（=7）是 timings 的内部计数，不是真实 prompt 长度，
    真实长度从日志的 req# done 行读。
    """
    rows = []
    for name in ("d3", "d4"):
        samples = data.get(name) or []
        if not samples:
            continue
        draft = 3 if name == "d3" else 4
        args = ["--spec", "mtp", "--draft-tokens", str(draft),
                "--kv-dtype", "rk8v4", "--gdn-state-fp16",
                "--fast-prefill-kernel", "--cuda-graph-allowance-mib", "256"]
        dec = [s["decode_tps"] for s in samples]
        pre = [s["prefill_tps"] for s in samples]
        med = statistics.median(dec)
        path = LOGS / f"{DTAB_LOG_PREFIX}{name}.log"
        cap = {}
        acc = []
        prompt_tok = 0
        gen_tok = int(statistics.median([s["gen_n"] for s in samples]))
        if path.is_file():
            parsed = parse_log(path)
            if parsed:
                cap = parsed["capacity"]
                acc = parsed["accept"]
                if parsed["rounds"]:
                    prompt_tok = parsed["rounds"][0]["prompt_tokens"]
                    gen_tok = parsed["rounds"][0]["gen_tokens"]
        flags = arg_flags(args)
        rows.append({
            "批次": "dtab",
            "实验组": name,
            "引擎参数": " ".join(args),
            **flags,
            "max_context": 32768,
            "prompt_tok": prompt_tok,
            "gen_tok": gen_tok,
            "轮数": len(samples),
            "中位decode": round(med, 2),
            "最低decode": round(min(dec), 2),
            "最高decode": round(max(dec), 2),
            "极差pct": round((max(dec) - min(dec)) / med * 100, 2) if med else 0.0,
            "中位prefill": round(statistics.median(pre), 2),
            "中位ttft_ms": "",
            "峰值显存MiB": "",
            "kv_tokens": cap.get("kv_tokens", 0),
            "kv_runtime_gib": cap.get("runtime_gib", ""),
            "free_mib": round(cap.get("free_mib", 0), 1) if cap.get("free_mib") else "",
            "engine_ready_s": "",
            "weights_s": "",
            "mtp接受率pct": (round(statistics.median([a["pct"] for a in acc]), 1)
                            if acc else ""),
            "接受率样本": len(acc),
            "结论": "",
            "备注": "A/B/A/B 交替 3 轮 × 2 请求",
        })
    return rows


def enrich_from_logs(rows: list[dict]) -> None:
    """给 ab1 / ab2 的 JSON 行补上日志里才有的字段（接受率、engine ready、权重耗时）。"""
    prefix = {"ab1": AB1_LOG_PREFIX, "ab2": AB2_LOG_PREFIX}
    for row in rows:
        pre = prefix.get(row["批次"])
        if not pre:
            continue
        path = LOGS / f"{pre}{row['实验组']}.log"
        if not path.is_file():
            continue
        parsed = parse_log(path)
        if not parsed:
            continue
        acc = parsed["accept"]
        if acc:
            row["mtp接受率pct"] = round(statistics.median([a["pct"] for a in acc]), 1)
            row["接受率样本"] = len(acc)
        if row["engine_ready_s"] == "":
            row["engine_ready_s"] = parsed["engine_ready_s"] or ""
        if row["weights_s"] == "" and parsed["weights"]:
            row["weights_s"] = parsed["weights"]["seconds"]
        if not row["kv_runtime_gib"] and parsed["capacity"]:
            row["kv_runtime_gib"] = parsed["capacity"].get("runtime_gib", "")
        if row["free_mib"] == "" and parsed["capacity"]:
            fm = parsed["capacity"].get("free_mib")
            row["free_mib"] = round(fm, 1) if fm else ""


# 结论列：每组数据支持什么决定。数字全部取自本表实测值，不抄记忆。
# 尾注：ab1-explore 每组只有 1 个样本，只能当"方向性证据"，
# 真正的定案靠 ab2（2 轮）与 dtab（6 样本交替复核）。
CONCLUSIONS = {
    ("ab1", "baseline"): "基线：bf16 KV + 无 spec，decode 86.7 t/s",
    ("ab1", "best"): "采纳：MTP3 + rk8v4 + gdn-fp16 + fast-prefill + graph 256，"
                     "decode 86.7→141.3 t/s（+63%），KV 容量 120,192→268,160",
    ("ab1", "best_64k"): "ctx 64k 不影响速度（145.7），KV 容量不变，无额外收益",
    ("ab1", "best_256k"): "ctx 256k（官方配方档）无额外收益（145.3），采纳 32k 默认即可",
    ("ab1-explore", "mtp"): "仅开 MTP3 → 145.3 t/s，比 baseline 快 68%；"
                            "但 bf16 KV 下容量被压到 100,800（baseline 120,192）",
    ("ab1-explore", "rk8v4"): "仅换 rk8v4：速度与 baseline 持平（88.1 vs 86.7），"
                              "但 KV 容量 120,192→299,648 —— rk8v4 的价值是容量不是速度",
    ("ab1-explore", "rk8v4_fast"): "rk8v4 + fast-prefill：87.9 t/s，仍不提速",
    ("ab1-explore", "cublas"): "prefill-cublas 单开无效（85.5），prefill 不是瓶颈",
    ("ab1-explore", "cudagraph"): "graph allowance 单开无效（86.4），单独给额度无意义",
    ("ab1-explore", "combo"): "官方配方全开 + cublas → 148.7 t/s（本批最高），"
                               "但 cublas 在长 prompt 下反而掉速，见 ab2",
    ("ab1-explore", "combo_nospec"): "去掉 spec 只剩 87.4 t/s —— 提速全部来自 MTP，"
                                      "与 KV 格式无关（反证 A/B）",
    ("ab1-explore", "mtp_d1"): "draft=1：112.1 t/s，接受率 76.8%（最高）但验证轮次不够宽",
    ("ab1-explore", "mtp_d2"): "draft=2：133.7 t/s，接受率 60.9%",
    ("ab1-explore", "mtp_d4"): "draft=4：143.0 t/s，接受率 44.1%，与 d3 同档",
    ("ab1-explore", "mtp_d5"): "draft=5：141.8 t/s，接受率 38.2%，开始退化",
    ("ab1-explore", "mtp_d6"): "draft=6：107.3 t/s，接受率仅 23.7%，比不开 spec 还慢",
    ("ab1-explore", "mtp_d3_adaptive"): "adaptive-mtp 把 d6 的接受率从 23.7% 抬到 45.3%、"
                                         "速度 126.6 t/s，但仍未回到 d3 水平",
    ("ab2", "long_baseline"): "长 prompt（4681 tok）基线：82.96 t/s，KV 120,192",
    ("ab2", "long_best"): "长 prompt + MTP3/rk8v4：146.66 t/s（+76.8%），采纳",
    ("ab2", "long_best_cublas"): "prefill-cublas + chunk 4096：139.52 t/s（-4.9%），"
                                 "且 KV 容量掉到 244,544 —— 不采纳",
    ("ab2", "long_best_lmhead"): "lm-head-draft：146.54 t/s，与 long_best 持平，无增益",
    ("ab2", "long_best_fullhead"): "full-draft-head：139.37 t/s（-5.0%），极差 6.3%，不采纳",
    ("ab2", "long_best_mtp4"): "draft=4：150.51 t/s，比 d3 高 2.6%，但极差 5.1%，"
                               "单轮不足为凭 → 交给 dtab 交替复核",
    ("ab2", "long_best_adaptive"): "adaptive-mtp：145.13 t/s（-1.1%），无增益",
    ("ab2", "long_best_clock"): "gpu-clock-floor 2400：137.65 t/s（-6.1%），不采纳",
    ("ab2", "long_baseline_clock"): "时钟下限对 baseline 也降速（84.35 vs 82.96）——"
                                    "说明这套测法里时钟不是瓶颈，2400 反而压制了 boost",
    ("dtab", "d3"): "采纳 d=3：交替 6 样本中位 144.03，极差 0.4%，无偶发掉速",
    ("dtab", "d4"): "不采纳 d=4：中位 137.78，但第 6 样本偶发掉到 115.82 t/s（极差 16.9%）",
}


def build_rows() -> list[dict]:
    ab1 = json.loads((RAW / "ninfer_speed_ab_20261127.json").read_text(encoding="utf-8"))
    ab2 = json.loads((RAW / "ninfer_speed_ab2_20261127.json").read_text(encoding="utf-8"))
    dtab = json.loads((RAW / "draft_tokens_ab_20261127.json").read_text(encoding="utf-8"))

    rows: list[dict] = []
    rows += rows_from_ab1_logs()
    rows += rows_from_ab1_json(ab1)
    rows += rows_from_ab2_json(ab2)
    rows += rows_from_dtab(dtab)
    enrich_from_logs(rows)

    for r in rows:
        r["结论"] = CONCLUSIONS.get((r["批次"], r["实验组"]), "")
    order = {"ab1-explore": 0, "ab1": 1, "ab2": 2, "dtab": 3}
    rows.sort(key=lambda r: (order.get(r["批次"], 9), r["实验组"]))
    return rows


def write_csv(rows: list[dict]) -> None:
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_snapshot(dataset_rows: list[dict]) -> None:
    """配置快照：引擎参数 + DB 里的落地运行记录。"""
    snap: dict = {
        "generated_for": "2026-11-27 NInfer 接入与调优",
        "model": {
            "name": MODEL_NAME,
            "path": r"D:\掬水\lmloader\models\bonsai2.5 pq1\ninfer\Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
            "quantization": "PTQ1_0",
            "arch": "bonsai2.5-27b",
            "weights_gib": 5.88,
        },
        "engine": {
            "kind": "ninfer",
            "binary": r"D:\掬水\engines\ninfer\ninfer-serve.exe",
            "build": ENGINE_BUILD,
            "arch_support": "sm_75 80 86 89 120a",
            "backend": "CUDA 13.4.92",
        },
        "config_yaml": {
            "engines.custom.ninfer.ninfer": {
                "spec": "mtp",
                "draft_tokens": 3,
                "kv_dtype": "rk8v4",
                "graph_allow_mib": 256,
            },
            "engines.custom.ninfer.defaults.ctx_size": 32768,
        },
        "launch_args": [
            "<model.path>", "--host", "127.0.0.1", "--port", "<slot>",
            "--model-id", "<model.name>", "--max-context", "<ctx>",
            "--kv-capacity", "auto",
            "--spec", "mtp", "--draft-tokens", "3",
            "--kv-dtype", "rk8v4", "--gdn-state-fp16",
            "--fast-prefill-kernel", "--cuda-graph-allowance-mib", "256",
        ],
        "adopted_reason": {
            "spec=mtp": "decode 86.7 → 141.3 t/s（+63%），提速全部来自 MTP；"
                        "combo_nospec 只有 87.4 t/s 反证",
            "draft_tokens=3": "d3 交替复核中位 144.03 / 极差 0.4%；"
                              "d4 偶发掉到 115.82 t/s（极差 16.9%）",
            "kv_dtype=rk8v4": "速度与 bf16 持平（88.1 vs 86.7），但 KV 容量 120,192 → 268,160；"
                              "bf16 下开 spec 会把容量压到 100,800",
            "gdn-state-fp16": "官方配方项，无独立 A/B（与其他项捆绑）",
            "fast-prefill-kernel": "官方配方项，无独立 A/B（与其他项捆绑）",
            "cuda-graph-allowance-mib=256": "官方配方项；不给的话 KV sizing 只留 24 MiB "
                                            "而图需要 ~50 MiB，引擎会 WARN 降级",
        },
        "rejected": {
            "prefill-cublas + prefill-chunk 4096": "长 prompt 下 139.52 vs 146.66（-4.9%）",
            "full-draft-head": "139.37 vs 146.66（-5.0%）",
            "lm-head-draft": "146.54 vs 146.66，持平无增益",
            "adaptive-mtp": "145.13 vs 146.66，无增益；也救不回 d6 的退化",
            "gpu-clock-floor 2400": "137.65 vs 146.66（-6.1%），对 baseline 也降速",
            "draft-tokens 4": "单轮看起来 +2.6%，交替复核后中位更低且有偶发掉速",
            "draft-tokens 5/6": "接受率掉到 38.2% / 23.7%，比不开 spec 还慢",
        },
    }

    # DB 里的落地记录（经掬水 API 端到端）
    live = []
    if DB_PATH.is_file():
        con = sqlite3.connect(str(DB_PATH))
        con.row_factory = sqlite3.Row
        try:
            db_rows = con.execute(
                "select id, ts, source, decode_tps, prefill_tps, prompt_tokens, "
                "gen_tokens, args_json from model_run_stats "
                "where engine_kind='ninfer' order by id"
            ).fetchall()
        except sqlite3.Error:
            db_rows = []
        for r in db_rows:
            d = dict(r)
            args = d.get("args_json")
            try:
                args = json.loads(args) if args else []
            except Exception:
                args = []
            d["args_json"] = args
            live.append(d)
        con.close()
    snap["db_live_runs"] = live
    snap["db_live_summary"] = {
        "count": len(live),
        "decode_tps_range": [
            min((r["decode_tps"] for r in live if r["decode_tps"]), default=None),
            max((r["decode_tps"] for r in live if r["decode_tps"]), default=None),
        ],
        "note": "前 9 条是无优化参数（线上现状），后 3 条带全部优化参数 —— "
                "这是产品路径（掬水 API 端到端）的真实前后对比",
    }
    snap["dataset_rows"] = len(dataset_rows)
    OUT_SNAP.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")


LIVE_FIELDS = [
    "id", "ts", "source", "decode_tps", "prefill_tps", "prompt_tokens",
    "gen_tokens", "spec", "draft_tokens", "kv_dtype", "优化参数", "配置阶段",
]


def write_live_csv(live: list[dict]) -> None:
    """产品路径（掬水 API 端到端）的 live 运行记录。

    这张表的价值在于：它是「配置切换前后」的真实产品数据，
    不是离线探针 —— 配置没生效的那 9 条会直接暴露出来。
    """
    out = OUT_LIVE_CSV
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LIVE_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in live:
            args = r.get("args_json") or []
            flags = arg_flags(args)
            opt = [a for a in args if a.startswith("--") and a not in (
                "--host", "--port", "--model-id", "--max-context", "--kv-capacity")]
            w.writerow({
                "id": r["id"],
                "ts": r["ts"],
                "source": r["source"],
                "decode_tps": r["decode_tps"],
                "prefill_tps": r["prefill_tps"],
                "prompt_tokens": r["prompt_tokens"],
                "gen_tokens": r["gen_tokens"],
                "spec": flags["spec"],
                "draft_tokens": flags["draft_tokens"],
                "kv_dtype": flags["kv_dtype"],
                "优化参数": " ".join(opt) or "(无)",
                "配置阶段": "已优化" if opt else "线上现状(无优化)",
            })


def check(rows: list[dict]) -> int:
    """锚点断言。抄数出错直接点名。"""
    by_key = {(r["批次"], r["实验组"]): r for r in rows}
    expect = [
        (("ab1", "baseline"), "中位decode", 86.7),
        (("ab1", "best"), "中位decode", 141.3),
        (("ab1", "best"), "kv_tokens", 268160),
        (("ab1", "baseline"), "kv_tokens", 120192),
        (("ab1", "best"), "峰值显存MiB", 15511),
        (("ab2", "long_baseline"), "中位decode", 82.96),
        (("ab2", "long_best"), "中位decode", 146.66),
        (("ab2", "long_best_cublas"), "中位decode", 139.52),
        (("ab2", "long_best_clock"), "中位decode", 137.65),
        (("ab2", "long_best_mtp4"), "中位decode", 150.51),
        (("ab2", "long_baseline"), "峰值显存MiB", 15608),
        (("dtab", "d3"), "中位decode", 144.03),
        (("dtab", "d3"), "极差pct", 0.42),
        (("dtab", "d4"), "最低decode", 115.82),
        (("dtab", "d4"), "极差pct", 16.87),
        (("ab1-explore", "rk8v4"), "kv_tokens", 299648),
        (("ab1-explore", "combo_nospec"), "中位decode", 87.4),
        (("ab1-explore", "mtp_d6"), "中位decode", 107.3),
    ]
    bad = 0
    for key, field, want in expect:
        row = by_key.get(key)
        if row is None:
            print(f"FAIL 缺行 {key}")
            bad += 1
            continue
        got = row.get(field)
        if isinstance(want, float):
            ok = got is not None and abs(float(got) - want) < 0.05
        else:
            ok = got == want
        if not ok:
            print(f"FAIL {key}.{field}: 期望 {want}，实际 {got}")
            bad += 1

    # 关键结论的反向对照：combo_nospec 必须明显慢于 combo
    if ("ab1-explore", "combo_nospec") in by_key and ("ab1-explore", "combo") in by_key:
        nospec = by_key[("ab1-explore", "combo_nospec")]["中位decode"]
        combo = by_key[("ab1-explore", "combo")]["中位decode"]
        if nospec >= combo:
            print(f"FAIL 反向对照：combo_nospec({nospec}) 应慢于 combo({combo})")
            bad += 1

    # 接受率必须随 draft_tokens 单调下降
    seq = [("mtp_d1", 76.8), ("mtp_d2", 60.9), ("mtp_d4", 44.1),
           ("mtp_d5", 38.2), ("mtp_d6", 23.7)]
    prev = None
    for name, want in seq:
        row = by_key.get(("ab1-explore", name))
        if not row:
            print(f"FAIL 缺行 ab1-explore.{name}")
            bad += 1
            continue
        got = row.get("mtp接受率pct")
        if got is None or abs(float(got) - want) > 0.2:
            print(f"FAIL ab1-explore.{name} 接受率: 期望 {want}，实际 {got}")
            bad += 1
        if prev is not None and float(got) >= prev:
            print(f"FAIL 接受率未随 draft 下降：{name} {got} >= {prev}")
            bad += 1
        prev = float(got) if got is not None else prev

    # 所有行都必须有结论或备注，不能是空壳
    for r in rows:
        if not r.get("结论") and not r.get("备注"):
            print(f"FAIL 空行 {r['批次']}.{r['实验组']}")
            bad += 1

    # 产品路径的 live 记录：配置切换前后必须分得开，
    # 且优化后必须明显快于优化前（否则说明配置没生效）
    if OUT_LIVE_CSV.is_file():
        with OUT_LIVE_CSV.open(encoding="utf-8-sig") as f:
            live = list(csv.DictReader(f))
        before = [float(r["decode_tps"]) for r in live if r["配置阶段"].startswith("线上现状")]
        after = [float(r["decode_tps"]) for r in live if r["配置阶段"] == "已优化"]
        if not before or not after:
            print("FAIL live 记录缺少配置切换前/后的样本")
            bad += 1
        else:
            b, a = statistics.median(before), statistics.median(after)
            if a <= b:
                print(f"FAIL live：优化后中位 {a} 未高于优化前 {b}")
                bad += 1
            if a / b < 1.5:
                print(f"FAIL live：优化幅度只有 {a / b:.2f}x，与离线探针的 1.7x 不符")
                bad += 1
            if len(before) != 9 or len(after) != 3:
                print(f"FAIL live：样本数异常 before={len(before)} after={len(after)}")
                bad += 1

    if bad:
        print(f"\n--check 失败：{bad} 处不符")
        return 1
    print(f"--check 通过：{len(rows)} 行，{len(expect)} 个锚点全部命中")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只跑锚点断言，不写盘")
    args = ap.parse_args()

    rows = build_rows()
    if args.check:
        return check(rows)

    write_csv(rows)
    write_snapshot(rows)
    live = json.loads(OUT_SNAP.read_text(encoding="utf-8"))["db_live_runs"]
    write_live_csv(live)
    print(f"已写入 {OUT_CSV}（{len(rows)} 行 × {len(FIELDS)} 列）")
    print(f"已写入 {OUT_SNAP}")
    print(f"已写入 {OUT_LIVE_CSV}（{len(live)} 行 × {len(LIVE_FIELDS)} 列）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
