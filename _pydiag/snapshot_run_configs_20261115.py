"""导出 `model_run_configs` 全量快照，给速度数据集配套（"测试记录"要能对上"测试配置"）。

只读 DB，不改任何配置。字段按 `pragma table_info` 动态取，DB 加列后不用改脚本。
`model_run_stats` 只导每模型的行数/时间范围摘要 —— 全量 args_json 有十几 MB，不该进仓库。

    py -3.12 _pydiag/snapshot_run_configs_20261115.py
    py -3.12 _pydiag/snapshot_run_configs_20261115.py --check
"""
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, os.pardir, "lmloader.db")
OUT = os.path.join(HERE, "run_config_snapshot_2026-11-15.json")


def dump():
    con = sqlite3.connect(os.path.abspath(DB))
    con.row_factory = sqlite3.Row
    cols = [d[1] for d in con.execute("pragma table_info(model_run_configs)")]
    cfg = [dict(r) for r in con.execute("select * from model_run_configs order by model_name")]
    summary = [dict(r) for r in con.execute(
        "select model_name, count(*) as n, min(ts) as first_ts, max(ts) as last_ts,"
        " max(decode_tps) as max_tps from model_run_stats group by model_name order by model_name")]
    con.close()
    out = {
        "db": os.path.abspath(DB),
        "model_run_configs": {"columns": cols, "rows": cfg},
        "model_run_stats_summary": summary,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return out


def check(out):
    cfg = out["model_run_configs"]["rows"]
    print(f"model_run_configs {len(cfg)} 行 -> {OUT}")
    print(f"model_run_stats 摘要 {len(out['model_run_stats_summary'])} 个模型")
    anchors = {
        "local_model.gguf": {"cpu_moe_layers": 33, "moe_cache_mib": 8192},
        "Qwen3.8-27B-NVFP4-MTP-LOW.gguf": {"n_gpu_layers": 59},
        "flint-nvfp4.gguf": {"moe_cache_mib": 0, "cpu_moe_layers": -1},
    }
    bad = 0
    idx = {r["model_name"]: r for r in cfg}
    for name, want in anchors.items():
        got = idx.get(name)
        if got is None:
            print(f"  BAD 缺 {name}")
            bad += 1
            continue
        for k, v in want.items():
            ok = got.get(k) == v
            print(f"  {'OK ' if ok else 'BAD'} {name} {k}={got.get(k)}（期望 {v}）")
            bad += 0 if ok else 1
    return bad


def main():
    out = dump()
    print(f"写出 {OUT}")
    if "--check" in sys.argv:
        return 1 if check(out) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
