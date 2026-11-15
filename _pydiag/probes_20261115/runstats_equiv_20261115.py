"""get_run_stats 新旧实现等价性 + 耗时对比（只读，不写库）。

旧的 N+1 实现原样抄在这里做对照：两边输出的 JSON 必须逐字节等价
（键顺序也一致），否则"变快"没有意义。
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import statistics
import sys
import time

sys.path.insert(0, r"D:\掬水\lmloader")

from lmloader.infra.database import _stat_view  # noqa: E402

DB = r"D:\掬水\lmloader\lmloader.db"


def old_impl(path, recent=10):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = []
    names = [r[0] for r in con.execute(
        "SELECT DISTINCT model_name FROM model_run_stats ORDER BY model_name")]
    for name in names:
        rows = [dict(r) for r in con.execute(
            "SELECT * FROM model_run_stats WHERE model_name = ? ORDER BY id DESC",
            (name,))]
        ranked = [r for r in rows if r.get("decode_tps") is not None]
        high = low = med = None
        if ranked:
            srt = sorted(ranked, key=lambda r: float(r["decode_tps"]))
            low, high = srt[0], srt[-1]
            med = srt[(len(srt) - 1) // 2]
        out.append({
            "model_name": name,
            "count": len(rows),
            "ranked_count": len(ranked),
            "high": _stat_view(high),
            "median": _stat_view(med),
            "low": _stat_view(low),
            "recent": [_stat_view(r) for r in rows[:int(recent)]],
        })
    con.close()
    return out


async def new_impl(path, recent=10):
    from lmloader.infra.database import Database
    d = Database()
    d.db_path = path
    return await d.get_run_stats(recent=recent)


async def main():
    for recent in (10, 3, 200):
        t = time.perf_counter()
        old = old_impl(DB, recent)
        t_old = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        new = await new_impl(DB, recent)
        t_new = (time.perf_counter() - t) * 1000
        same = json.dumps(old, ensure_ascii=False, sort_keys=False) == \
            json.dumps(new, ensure_ascii=False, sort_keys=False)
        print(f"recent={recent:<4} old={t_old:7.1f}ms new={t_new:6.1f}ms "
              f"speedup={t_old/max(t_new,0.01):5.1f}x identical={same}")
        if not same:
            for a, b in zip(old, new):
                if a != b:
                    print("  DIFF model:", a["model_name"])
                    for k in a:
                        if a[k] != b.get(k):
                            print("   key", k)
                            print("    old:", json.dumps(a[k], ensure_ascii=False)[:300])
                            print("    new:", json.dumps(b.get(k), ensure_ascii=False)[:300])
                    break

    # 重复 10 次取中位，排除首轮缓存
    for recent in (10, 200):
        ts = []
        for _ in range(10):
            t = time.perf_counter()
            await new_impl(DB, recent)
            ts.append((time.perf_counter() - t) * 1000)
        print(f"new recent={recent}: p50={statistics.median(ts):.1f}ms")


asyncio.run(main())
