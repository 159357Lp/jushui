#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 lmloader 的 run-stats 归档里抽取"驱动更新前"的可比基线。

只取真实运行记录（source=live）、长生成（gen_tokens>=200），按日期聚合 decode_tps 中位数。
不写数据库、不改配置，纯只读。
"""
import json
import statistics
import urllib.request
from collections import defaultdict

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
URL = "http://127.0.0.1:8900/api/models/run-stats?recent=200"
TARGETS = [
    "Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf",
    "Ternary-Bonsai-2-27B-PQ2_0-MTP-Q8_0.gguf",
    "qwen35-9b-mtp-nvfp4.gguf",
]

with OPENER.open(URL, timeout=30) as r:
    data = json.load(r)

by_name = {m["model_name"]: m for m in data["models"]}
for name in TARGETS:
    m = by_name.get(name)
    if not m:
        print(f"\n### {name}\n  (无归档记录)")
        continue
    rows = [x for x in m.get("recent", []) if x.get("gen_tokens", 0) >= 200]
    groups = defaultdict(list)
    for x in rows:
        groups[str(x.get("ts", ""))[:10]].append(x)
    print(f"\n### {name}")
    print(f"  总归档 {m['count']} 条 | 全期 high={m['high']['decode_tps']:.2f} "
          f"median={m['median']['decode_tps']:.2f} low={m['low']['decode_tps']:.2f} t/s")
    print(f"  recent=200 中长生成(>=200 tok) {len(rows)} 条")
    for day in sorted(groups):
        vals = [x["decode_tps"] for x in groups[day]]
        pf = [x["prefill_tps"] for x in groups[day] if x.get("prefill_tps")]
        builds = sorted({str(x.get("build")) for x in groups[day]})
        print(f"  {day}: n={len(vals):3d}  decode中位={statistics.median(vals):6.2f}  "
              f"均值={statistics.mean(vals):6.2f}  区间={min(vals):.2f}~{max(vals):.2f}  "
              f"prefill中位={(statistics.median(pf) if pf else 0):8.2f}  build={','.join(builds)}")
    last = sorted(rows, key=lambda x: x.get("ts", ""))[-8:]
    print("  最近 8 条长生成：")
    for x in last:
        print(f"    {x['ts']}  decode={x['decode_tps']:6.2f}  prefill={x.get('prefill_tps',0):8.2f}  "
              f"gen={x['gen_tokens']:5d}  prompt={x.get('prompt_tokens')}  build={x.get('build')}")
