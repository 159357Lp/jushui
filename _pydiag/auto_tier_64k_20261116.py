#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动分层在 ctx=65536 下解出 -ngl 63（旧口径是 59）—— 这一档必须实测存活。

旧口径把 prompt 缓存 1024MB 从显存预算里扣掉，16k 解 63、64k 解 59；
新口径（缓存记内存侧）16k 解 999（=66，实测 64.7 t/s），64k 解 63 —— 比当年
测过的存活上限 60 高出 3 层，所以在这里补一次长生成，不许凭算账放行。

    py -3.12 _pydiag/auto_tier_64k_20261116.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "probes_20261115"))
import cfg_regression_20261115 as m  # noqa: E402

MODEL = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
OUT = os.path.join(HERE, "auto_tier_64k_20261116.json")

base = m.retarget(m.load_args(MODEL), m.PORT)
args = m.replace_flag(base, "--n-gpu-layers", 63)
args = m.replace_flag(args, "-c", 65536)
rec = m.run_case("ctx64k_ngl63", "low", args, [(2048, 2)], "ctx=65536 ngl=63")
json.dump({"results": [rec]}, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for ph in rec.get("phases") or []:
    m.say(f"  汇总 gen={ph['max_tokens']} 中位 {ph['median']} (min {ph['min']})")
m.say("  vram", rec.get("vram_mib"), "| ok", rec.get("ok"), rec.get("error", ""))
