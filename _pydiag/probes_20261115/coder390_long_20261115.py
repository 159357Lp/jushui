#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coder390：长生成（gen=2048）下 spec_draft_n_max 的 A/B/C 复核。

上一轮单轮 gen=2048 跑出 72.44 t/s（spec=2），远高于历史最好 60.13。
但那是单轮、且短生成侧出现 spec=2 明显差于 1/3 的反直觉结果。
这里固定 gen=2048、每档 3 轮，把「接受率主导」这个假设验证到底。
"""
import json
import statistics
import subprocess
import sys
import time

sys.path.insert(0, r"D:\掬水\_pydiag")
import coder390_recheck_20261115 as m  # noqa: E402

OUT = r"D:\掬水\_pydiag\coder390_long_20261115.json"

PLAN = [
    ("L_spec2", 2, "spec=2 长生成复核"),
    ("L_spec1", 1, "spec=1 长生成"),
    ("L_spec3", 3, "spec=3 长生成"),
]


def run(tag, spec_max, label):
    rec = {"tag": tag, "spec_draft_max": spec_max, "label": label, "ok": False}
    args = [m.ENGINE] + m.base_args(m.PORT, spec_max)
    m.say(f"\n=== [{tag}] spec={spec_max} gen=2048 x3 | {label} ===")
    t0 = time.time()
    log = open(rf"D:\掬水\_pydiag\coder390_{tag}.log", "wb")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        if not m.wait_health(t0 + m.LOAD_TIMEOUT):
            raise RuntimeError("HEALTH_TIMEOUT")
        rec["load_s"] = round(time.time() - t0, 1)
        rec["vram_mib"] = m.vram()
        m.say(f"  loaded {rec['load_s']}s  VRAM {rec['vram_mib']}MiB")
        w = m.post(256)
        m.say(f"  warmup {w['decode']:.2f} t/s n={w['n']}")
        rows = []
        for i in range(3):
            r = m.post(2048)
            rows.append(r)
            acc = (r["draft_acc"] / r["draft_n"] * 100) if r["draft_n"] else 0
            m.say(f"  run{i+1}: {r['decode']:7.2f} t/s n={r['n']} "
                  f"draft={r['draft_n']}/{r['draft_acc']} ({acc:.0f}%) wall={r['wall_ms']}ms")
        vals = [x["decode"] for x in rows]
        rec.update({"ok": True, "runs": rows,
                    "median_decode": round(statistics.median(vals), 2),
                    "max_decode": round(max(vals), 2),
                    "min_decode": round(min(vals), 2),
                    "acc_pct": round(rows[-1]["draft_acc"] / rows[-1]["draft_n"] * 100, 1)
                    if rows[-1]["draft_n"] else None})
        m.say(f"  >>> 中位 {rec['median_decode']} (max {rec['max_decode']}) 接受率 {rec['acc_pct']}%")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        m.say(f"  [FAIL] {rec['error']}")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()
        time.sleep(5)
    return rec


def main():
    m.say("=== Coder390 长生成 spec_draft_n_max 复核 / gen=2048 x3 ===")
    m.say(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for tag, spec_max, label in PLAN:
        rec = run(tag, spec_max, label)
        out["results"].append(rec)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    m.say("\n=== 汇总 (gen=2048) ===")
    for r in out["results"]:
        if r.get("ok"):
            m.say(f"{r['tag']:>9} spec={r['spec_draft_max']} median={r['median_decode']:>7} "
                  f"max={r['max_decode']:>7} min={r['min_decode']:>7} acc={r['acc_pct']}%")
        else:
            m.say(f"{r['tag']:>9} spec={r['spec_draft_max']} FAIL {r.get('error','')[:50]}")
    m.say(f"\njson={OUT}")


if __name__ == "__main__":
    main()
