#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4：1024MiB 那一档的复现验证。

最小增量扫描出现非单调：256→40.0 / 512→49.8 / 1024→60.2 / 2048→17.3，
而基线 0 是 62.5。1024 几乎无损，但单次结果不足以采信。
这里把轮次拉到 10 轮、重测 0 与 1024，并补 1280 / 1536 两个中间点，
判断「能不能稳定加一点」。
"""
import json
import sys

sys.path.insert(0, r"D:\掬水\_pydiag")
import moe_cache_flint_share_20261115 as m  # noqa: E402

m.ROUNDS = 10
OUT = r"D:\掬水\_pydiag\moe_cache_flint_verify_20261115.json"

MATRIX = [
    ("v_base", 20,    0, 0.0, "基线复核（10 轮）"),
    ("v_1024", 20, 1024, 0.0, "1024MiB 复现（10 轮）"),
    ("v_1280", 20, 1280, 0.0, "1280MiB"),
    ("v_1536", 20, 1536, 0.0, "1536MiB"),
]


def main():
    import time
    m.say("=== flint-nvfp4 MoE 缓存 1024 档复现 / 10 轮 / engine b12405 ===")
    m.say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} | combos={len(MATRIX)}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "rounds": m.ROUNDS, "results": []}
    for tag, moe, cache, share, label in MATRIX:
        rec = m.run_combo(tag, moe, cache, share, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    m.say("\n=== 汇总 ===")
    for r in out["results"]:
        if r.get("ok"):
            m.say(f"{r['tag']:>8} cache={r['moe_cache_mib']:>5} VRAM={r.get('vram_mib')} "
                  f"median={r['median_decode']:>7} t/s  max={r['max_decode']:>7}  "
                  f"spread={r['rel_spread_pct']}%")
        else:
            m.say(f"{r['tag']:>8} FAIL {r.get('error','')[:60]}")
    m.say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
