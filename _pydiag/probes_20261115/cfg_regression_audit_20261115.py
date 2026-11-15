#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配置回归审计：找出「改了参数反而掉速」的模型。

核心教训（2026-11-15）：decode_tps 受 gen_tokens 强烈影响（MTP draft 有孵化期），
同配置仅因生成长度不同就能差 40%+。所以必须按 gen bucket 分层比较，
否则会把「短测」误判成「配置变差」。

做法：从 args_json 提取参数签名 -> 按 (model, 签名, gen_bucket) 分组
     -> 输出每组 n/中位/max -> 标出「当前配置」落在哪一组，是否明显低于同模型历史最好组。
"""
import json
import sqlite3
import statistics
from collections import defaultdict

DB = r"D:\掬水\lmloader\lmloader.db"
KEYS = ("n_gpu_layers", "n_cpu_moe", "moe_cache_mib", "ctx", "batch_size",
        "ubatch_size", "spec_draft_max", "threads", "cache_type_k", "flash_attn")


def parse_args(arr):
    """把 llama-server 命令行 list 解析成 dict。"""
    d = {}
    flag_map = {
        "--n-gpu-layers": "n_gpu_layers", "--n-cpu-moe": "n_cpu_moe",
        "--moe-cache-mib": "moe_cache_mib", "-c": "ctx", "-b": "batch_size",
        "-ub": "ubatch_size", "--spec-draft-n-max": "spec_draft_max",
        "--threads": "threads", "--cache-type-k": "cache_type_k",
        "--flash-attn": "flash_attn", "--spec-type": "spec_type",
    }
    i = 0
    while i < len(arr):
        a = arr[i]
        if a in flag_map and i + 1 < len(arr):
            d[flag_map[a]] = arr[i + 1]
            i += 2
        else:
            if a.startswith("--dry") or a == "--repeat-penalty":
                d["dry" if a.startswith("--dry") else "reppen"] = "on"
            i += 1
    return d


def sig(d):
    parts = []
    for k in KEYS:
        v = d.get(k)
        if v is not None:
            parts.append(f"{k}={v}")
    parts.append("dry=" + ("on" if d.get("dry") else "off"))
    return " ".join(parts)


def bucket(n):
    if n is None:
        return "?"
    if n < 128:
        return "<128"
    if n < 256:
        return "128-255"
    if n < 512:
        return "256-511"
    if n < 1024:
        return "512-1023"
    return ">=1024"


def main():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    rows = c.execute("""select model_name, ts, decode_tps, gen_tokens, args_json
                        from model_run_stats order by id""").fetchall()

    groups = defaultdict(list)      # (model, sig, bucket) -> [tps]
    last_sig = {}                   # model -> (ts, sig)
    for r in rows:
        try:
            arr = json.loads(r["args_json"] or "[]")
        except Exception:
            continue
        if not isinstance(arr, list) or not arr:
            continue
        d = parse_args(arr)
        s = sig(d)
        g = (r["model_name"], s, bucket(r["gen_tokens"]))
        if r["decode_tps"]:
            groups[g].append(r["decode_tps"])
        last_sig[r["model_name"]] = (r["ts"], s)

    print("=" * 100)
    print("按模型汇总：当前配置 vs 同 gen 桶下的历史最好配置")
    print("=" * 100)
    for model in sorted({k[0] for k in groups}):
        ts, cur = last_sig.get(model, ("?", "?"))
        print(f"\n### {model}")
        print(f"  当前签名: {cur}")
        cand = []
        for (m, s, b), vals in groups.items():
            if m != model or not vals:
                continue
            cand.append((b, s, len(vals), statistics.median(vals), max(vals)))
        # 按 gen 桶归并
        by_b = defaultdict(list)
        for b, s, n, med, mx in cand:
            by_b[b].append((s, n, med, mx))
        for b in ["<128", "128-255", "256-511", "512-1023", ">=1024", "?"]:
            if b not in by_b:
                continue
            print(f"  [gen {b}]")
            for s, n, med, mx in sorted(by_b[b], key=lambda x: -x[2]):
                mark = " <== 当前" if s == cur else ""
                short = s.replace("n_gpu_layers=", "ngl=").replace("n_cpu_moe=", "ncmoe=") \
                         .replace("moe_cache_mib=", "mc=").replace("batch_size=", "b=") \
                         .replace("ubatch_size=", "ub=").replace("spec_draft_max=", "sd=") \
                         .replace("cache_type_k=", "kvk=").replace("flash_attn=", "fa=")
                print(f"    n={n:>3} 中位={med:>7.2f} max={mx:>7.2f} | {short}{mark}")


if __name__ == "__main__":
    main()
