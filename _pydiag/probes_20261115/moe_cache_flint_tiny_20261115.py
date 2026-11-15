#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4：MoE 缓存「最小增量」边界扫描。

上一轮（share 扫描）已确认 2048MiB 起步就掉 3~4 倍，cpu-share 无效。
这里补扫 256 / 512 / 1024 三个最小档，回答「一点点都加不了吗」。
若 256 已经开始掉，说明问题不是容量大小而是机制本身不适配。
"""
import json
import sys

sys.path.insert(0, r"D:\掬水\_pydiag")
from moe_cache_flint_share_20261115 import run_combo, say  # noqa: E402

OUT = r"D:\掬水\_pydiag\moe_cache_flint_tiny_20261115.json"

MATRIX = [
    ("tiny256",  20,  256, 0.0, "20 层 / 256MiB 专家缓存"),
    ("tiny512",  20,  512, 0.0, "20 层 / 512MiB 专家缓存"),
    ("tiny1024", 20, 1024, 0.0, "20 层 / 1024MiB 专家缓存"),
]


def main():
    import time
    say("=== flint-nvfp4 MoE 缓存最小增量扫描 / driver 621.24 / engine b12405 ===")
    say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')} | combos={len(MATRIX)}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, moe, cache, share, label in MATRIX:
        rec = run_combo(tag, moe, cache, share, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    say("\n=== 汇总 ===")
    for r in out["results"]:
        if r.get("ok"):
            say(f"{r['tag']:>10} cache={r['moe_cache_mib']:>5} VRAM={r.get('vram_mib')} "
                f"median={r['median_decode']:>7} t/s  max={r['max_decode']:>7}  "
                f"spread={r['rel_spread_pct']}%")
        else:
            say(f"{r['tag']:>10} FAIL {r.get('error','')[:60]}")
    say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
