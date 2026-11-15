#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全模型历史速度基线（只读 /api/models/run-stats）。

每模型：全期 high/median，以及最近 20 条长生成(>=100 tok)的中位 decode_tps。
"""
import json
import statistics
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with OPENER.open("http://127.0.0.1:8900/api/models/run-stats?recent=200", timeout=30) as r:
    data = json.load(r)

by_name = {m["model_name"]: m for m in data["models"]}
with OPENER.open("http://127.0.0.1:8900/api/models", timeout=30) as r:
    models = json.load(r)["models"]

print(f"{'model':<62} {'sizeGB':>7} {'全期中位':>9} {'全期high':>9} {'近期中位':>9} {'n':>4}")
print("-" * 108)
for m in sorted(models, key=lambda x: x["size"]):
    name = m["name"]
    st = by_name.get(name)
    if not st:
        print(f"{name:<62} {m['size']/1e9:7.2f} {'-':>9} {'-':>9} {'-':>9} {0:4d}")
        continue
    rows = [x for x in st.get("recent", []) if x.get("gen_tokens", 0) >= 100][-20:]
    recent = f"{statistics.median([x['decode_tps'] for x in rows]):9.2f}" if rows else f"{'-':>9}"
    print(f"{name:<62} {m['size']/1e9:7.2f} {st['median']['decode_tps']:9.2f} "
          f"{st['high']['decode_tps']:9.2f} {recent} {len(rows):4d}")
