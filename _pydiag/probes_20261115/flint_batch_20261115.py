#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flint-nvfp4：batch_size 819 vs 2048。

配置回归审计里翻到的另一个疑点：同一个 n_cpu_moe=20 / ctx=8192，
历史 gen128-255 桶里 b=2048 中位 69.72（n=6, max 75.22），
而当前 b=819 同桶中位 56.40（n=10）—— 差 19%。
batch 主要影响 prefill，但 flint 的 prefill 已经被证明会连带压 decode，
所以两边都测。
"""
import json
import sys
import time

sys.path.insert(0, r"D:\掬水\_pydiag")
import cfg_regression_20261115 as m  # noqa: E402

OUT = r"D:\掬水\_pydiag\flint_batch_20261115.json"


def main():
    model = "flint-nvfp4.gguf"
    base = m.retarget(m.load_args(model), m.PORT)
    m.say("=== flint batch_size 819 vs 2048 ===")
    m.say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    cases = [
        ("flint_b819", base, [(512, 5), (2048, 2)], "b=819（当前）"),
        ("flint_b2048", m.replace_flag(base, "-b", 2048), [(512, 5), (2048, 2)], "b=2048"),
    ]
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, args, plan, label in cases:
        rec = m.run_case(tag, "flint", args, plan, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    m.say("\n=== 汇总 ===")
    for r in out["results"]:
        if not r.get("ok"):
            m.say(f"{r['tag']:>12} FAIL {r.get('error','')[:60]}")
            continue
        for ph in r["phases"]:
            m.say(f"{r['tag']:>12} gen={ph['max_tokens']:>5} median={ph['median']:>7} "
                  f"max={ph['max']:>7} min={ph['min']:>7}")
    m.say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
