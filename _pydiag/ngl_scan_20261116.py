#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ngl 逐层复核（2026-11-16）：为什么现在 23 t/s，而 10-25 的 ngl=66 是 54 t/s。

背景：历史 DB 里 `Qwen3.8-27B-NVFP4-MTP-LOW` 最高 54.35 t/s（2026-10-25 15:29，ngl=66，
gen=2051），当时 vram weights 14160.32 + kv 346.5 + recurrent 448.88 + compute 292.81
= 15248 MiB，余量仅 245 MiB —— 也就是说 66 层是塞得下的，只是不留余量。

本轮把 66 → 58 → 59，实测只有 23 t/s。要么那个 54 不可复现，要么「66 挤爆」的判据
是在有别的占用时测的。这里在干净显存（加载前 657 MiB）下重扫 66/65/62/59。

    py -3.12 _pydiag/ngl_scan_20261116.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "probes_20261115"))
import cfg_regression_20261115 as m  # noqa: E402

MODEL = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
OUT = os.path.join(HERE, "ngl_scan_20261116.json")

base = m.retarget(m.load_args(MODEL), m.PORT)
recs = []
for ngl in (66, 65, 63, 59):
    args = m.replace_flag(base, "--n-gpu-layers", ngl)
    rec = m.run_case(f"ngl{ngl}", "low", args, [(2048, 2), (512, 2)], f"ngl={ngl}")
    recs.append(rec)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"ts": None, "results": recs}, fh, ensure_ascii=False, indent=1)
    for ph in rec.get("phases") or []:
        m.say(f"  -> gen={ph['max_tokens']} 中位 {ph['median']} (max {ph['max']})")

m.say("\n===== 汇总 =====")
for rec in recs:
    line = [f"{rec['tag']}"]
    for ph in rec.get("phases") or []:
        line.append(f"g{ph['max_tokens']}={ph['median']}")
    line.append(f"vram={rec.get('vram_mib')}")
    m.say("  " + "  ".join(line))
