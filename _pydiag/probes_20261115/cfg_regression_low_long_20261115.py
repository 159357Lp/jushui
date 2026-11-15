#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.8-27B-NVFP4-MTP-LOW：ngl 58/59/60 在长生成下的表现。

上文结论：ngl=62 短生成（512）偶发能到 32.34，但长生成（2048）直接崩到 13.82
—— 说明 62 层在 KV 增长后显存不够。ngl=60 短生成 24.14 优于 58 的 20.00，
但它在长生成下会不会同样崩？这决定「要不要把配置从 58 改成 60」。
"""
import json
import sys
import time

sys.path.insert(0, r"D:\掬水\_pydiag")
import cfg_regression_20261115 as m  # noqa: E402

OUT = r"D:\掬水\_pydiag\cfg_regression_low_long_20261115.json"


def main():
    model = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
    base = m.retarget(m.load_args(model), m.PORT)
    m.say("=== 27B-LOW：ngl 58/59/60 长生成（gen=2048）===")
    m.say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    cases = [
        ("LL_ngl58", m.replace_flag(base, "--n-gpu-layers", 58), [(2048, 2)], "ngl=58（当前）gen=2048"),
        ("LL_ngl59", m.replace_flag(base, "--n-gpu-layers", 59), [(2048, 2)], "ngl=59 gen=2048"),
        ("LL_ngl60", m.replace_flag(base, "--n-gpu-layers", 60), [(2048, 2)], "ngl=60 gen=2048"),
    ]
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, args, plan, label in cases:
        rec = m.run_case(tag, "low", args, plan, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    m.say("\n=== 汇总 (gen=2048) ===")
    for r in out["results"]:
        if r.get("ok"):
            for ph in r["phases"]:
                m.say(f"{r['tag']:>10} median={ph['median']:>7} max={ph['max']:>7} min={ph['min']:>7}")
        else:
            m.say(f"{r['tag']:>10} FAIL {r.get('error','')[:50]}")
    m.say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
