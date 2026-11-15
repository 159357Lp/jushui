"""把 2026-11-15 这一轮的性能探针结果合成数据集（CSV）。

原始数据在 `_pydiag/raw_20261115/`，是本轮所有探针直接落盘的 JSON（未改一字）。
本脚本只做归一化，不补数、不猜数：
  * 缺的字段留空；
  * 中位/极值一律从 `runs[].decode` 现算，不抄探针自报的 median（探针若算错，这里能看出来）；
  * `--check` 会打印行数并断言若干锚点值，抄数出错必须被点名。

三类原始结构：
  A. 逐模型字典 —— `driver_bench*` / `recheck_slow3`：results{model -> 条目}，条目带 runs[]；
  B. 逐档位列表 —— `moe_cache*`：results[]，条目带 runs[] 与 median_decode；
  C. 分阶段列表 —— `cfg_regression*` / `coder390*` / `flint_batch`：results[]，条目带 phases[]，
     每个 phase 是一种 max_tokens。

    py -3.12 _pydiag/make_speed_records_20261115.py
    py -3.12 _pydiag/make_speed_records_20261115.py --check
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw_20261115")
OUT = os.path.join(HERE, "speed_records_2026-11-15.csv")
PROXY_OUT = os.path.join(HERE, "proxy_records_2026-11-15.csv")

FIELDS = [
    "批次", "时间", "实验", "模型", "引擎槽", "ngl", "n_cpu_moe", "moe_cache_mib", "cpu_share",
    "spec_draft_max", "ctx", "batch", "ubatch", "gen_tokens", "轮数",
    "中位tps", "最低tps", "最高tps", "极差pct", "draft接受率pct", "显存MiB", "加载s", "结论", "备注",
]

LOCAL = "local_model.gguf"
LOW = "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"
CODER = "Qwen3.8-27B-Coder390-EfficientThink-Q2LynnStyle-MTP.gguf"
FLINT = "flint-nvfp4.gguf"

WHICH = {"local": LOCAL, "low": LOW}


def load(name):
    with open(os.path.join(RAW, name), encoding="utf-8") as fh:
        return json.load(fh)


def pct(vals):
    if len(vals) < 2 or not max(vals):
        return None
    return (max(vals) - min(vals)) / statistics.median(vals) * 100


def accept_ratio(runs):
    dn = sum((r.get("draft_n") or r.get("draft") or 0) for r in runs)
    da = sum((r.get("draft_acc") or r.get("draft_accepted") or 0) for r in runs)
    return round(da / dn * 100, 1) if dn else None


def vram(v):
    if isinstance(v, dict):
        return round(sum(x for x in v.values() if isinstance(x, (int, float))), 1)
    return v


def from_launch(text, key):
    if not text:
        return None
    m = re.search(rf"\b{key}=([0-9.]+)", text)
    return m.group(1) if m else None


def row(**kw):
    return {k: "" if kw.get(k) is None else kw[k] for k in FIELDS}


def decode_vals(runs):
    return [r["decode"] for r in runs if isinstance(r.get("decode"), (int, float))]


# ---------------------------------------------------------------- A. 逐模型
def collect_model_dict(rows, fname, batch, ts_default, note_ok, verdict):
    d = load(fname)
    ts = d.get("ts") or ts_default
    for model, it in (d.get("results") or d["models"]).items():
        if not it.get("ok"):
            rows.append(row(批次=batch, 时间=ts, 实验=fname.replace("_20261115", ""),
                            模型=model, 结论="失败", 备注=str(it.get("error"))[:120]))
            continue
        runs = it.get("runs") or []
        vals = [r["decode_tps"] for r in runs if isinstance(r.get("decode_tps"), (int, float))]
        inst = it.get("instance") or {}
        launch = it.get("launch") or inst.get("launch") or ""
        rows.append(row(
            批次=batch, 时间=ts, 实验=fname.replace("_20261115", ""), 模型=model,
            引擎槽=inst.get("engine_slot") or it.get("slot"),
            ngl=inst.get("gpu_layers"),
            spec_draft_max=from_launch(launch, "spec_draft_max"),
            ctx=inst.get("ctx_size"),
            batch=from_launch(launch, "batch"),
            ubatch=from_launch(launch, "ubatch"),
            gen_tokens=it.get("max_tokens"),
            轮数=it.get("rounds") or len(vals),
            中位tps=round(statistics.median(vals), 2) if vals else None,
            最低tps=round(min(vals), 2) if vals else None,
            最高tps=round(max(vals), 2) if vals else None,
            极差pct=pct(vals) and round(pct(vals), 1),
            draft接受率pct=accept_ratio(runs),
            显存MiB=vram(inst.get("vram_mib")),
            加载s=it.get("load_s"),
            结论=verdict,
            备注=note_ok,
        ))


# ---------------------------------------------------------------- B. 逐档位
def collect_runs_list(rows, fname, batch, model, verdict_of, extra_note=""):
    d = load(fname)
    ts = d.get("ts")
    engine = d.get("engine") or ""
    max_tokens = d.get("max_tokens")
    for it in d["results"]:
        vals = decode_vals(it.get("runs") or [])
        tag = it.get("tag") or it.get("label") or ""
        note = extra_note or it.get("label", "")
        if engine:
            note = f"{note}；引擎 {engine}".strip("；")
        gen = max_tokens
        if gen is None and (it.get("runs") or []):
            gen = (it["runs"][0] or {}).get("n")
        rows.append(row(
            批次=batch, 时间=ts, 实验=tag, 模型=model, ngl="",
            n_cpu_moe=it.get("n_cpu_moe"), moe_cache_mib=it.get("moe_cache_mib"),
            cpu_share=it.get("cpu_share"), gen_tokens=gen,
            轮数=len(vals),
            中位tps=round(statistics.median(vals), 2) if vals else None,
            最低tps=round(min(vals), 2) if vals else None,
            最高tps=round(max(vals), 2) if vals else None,
            极差pct=pct(vals) and round(pct(vals), 1),
            draft接受率pct=accept_ratio(it.get("runs") or []),
            显存MiB=it.get("vram_mib"), 加载s=it.get("load_s"),
            结论=verdict_of(it) if callable(verdict_of) else verdict_of,
            备注=note,
        ))


# ---------------------------------------------------------------- C. 分阶段
def collect_phases(rows, fname, batch, model, verdict_of, label_suffix=""):
    raw = fname if isinstance(fname, (dict, list)) else load(fname)
    if isinstance(raw, list):  # 补测脚本只落了一层 list
        d = {"results": raw}
    else:
        d = raw
    ts = d.get("ts")
    which = d.get("which")
    if which and model is None:
        model = WHICH.get(which, which)
    for it in d["results"]:
        flags = it.get("flags") or {}
        for ph in it.get("phases") or []:
            runs = ph.get("runs") or []
            vals = decode_vals(runs)
            note = (it.get("label") or "") + label_suffix
            rows.append(row(
                批次=batch, 时间=ts, 实验=(it.get("tag") or "") + f"｜g{ph.get('max_tokens')}",
                模型=model,
                ngl=flags.get("--n-gpu-layers"),
                n_cpu_moe=flags.get("--n-cpu-moe"),
                moe_cache_mib=flags.get("--moe-cache-mib"),
                spec_draft_max=flags.get("--spec-draft-n-max") or it.get("spec_draft_max"),
                ctx=flags.get("-c"), batch=flags.get("-b"), ubatch=flags.get("-ub"),
                gen_tokens=ph.get("max_tokens"), 轮数=len(vals),
                中位tps=round(statistics.median(vals), 2) if vals else None,
                最低tps=round(min(vals), 2) if vals else None,
                最高tps=round(max(vals), 2) if vals else None,
                极差pct=pct(vals) and round(pct(vals), 1),
                draft接受率pct=accept_ratio(runs),
                显存MiB=it.get("vram_mib"), 加载s=it.get("load_s"),
                结论=verdict_of(it) if callable(verdict_of) else verdict_of,
                备注=note.strip("；"),
            ))


def build():
    rows = []

    # 1) 驱动 621.24 更新前的旧基线（同一探针，仅两份驱动对照）
    collect_model_dict(rows, "driver_bench_20261115.json", "驱动更新基线", None,
                       "驱动 621.24 未装，9B/27B 两模型基线", "仅记录")

    # 2) 驱动 621.24 全模型巡测 R1 / R2
    collect_model_dict(rows, "driver_bench_all_20261115.json", "驱动 621.24 巡测 R1", None,
                       "12 模型带真实 timings 回执；0.5B-F16 走 /v1/completions", "仅记录")
    collect_model_dict(rows, "driver_bench_all_20261115_r2.json", "驱动 621.24 巡测 R2", None,
                       "复测；zhishu-router-0.5b-hf 走 vLLM 崩溃跳过", "仅记录")

    # 3) 三个慢模型补测
    collect_model_dict(rows, "recheck_slow3_20261115.json", "慢速模型复核", None,
                       "对照历史中位，确认是否真掉速", "仅记录")

    # 4) local_model MoE 专家缓存
    def local_verdict(it):
        if it.get("n_cpu_moe") == 33 and it.get("moe_cache_mib") == 8192:
            return "采纳"
        if not it.get("moe_cache_mib"):
            return "基线（原配置）"
        return "未采纳"

    collect_runs_list(rows, "moe_cache_20261115.json", "local_model MoE 缓存 R1", LOCAL,
                      local_verdict, "首轮扫描")
    collect_runs_list(rows, "moe_cache_20261115_r2.json", "local_model MoE 缓存 R2", LOCAL,
                      local_verdict, "复扫，33层+8192MiB 达峰值")

    # 5) flint MoE 专家缓存（全档为负优化）
    def flint_verdict(it):
        return "基线" if not it.get("moe_cache_mib") else "未采纳（掉速）"

    flint_no = flint_verdict
    collect_runs_list(rows, "moe_cache_flint_20261115.json", "flint MoE 缓存粗扫", FLINT, flint_no,
                      "2 预热 5 轮")
    collect_runs_list(rows, "moe_cache_flint_share_20261115.json", "flint MoE 缓存 cpu-share", FLINT,
                      flint_no, "验证 miss 专家上传是否为根因")
    collect_runs_list(rows, "moe_cache_flint_tiny_20261115.json", "flint MoE 缓存最小增量", FLINT,
                      flint_no, "256/512/1024 小档")
    collect_runs_list(rows, "moe_cache_flint_verify_20261115.json", "flint MoE 缓存复现", FLINT,
                      flint_no, "10 轮；1536 档曾出现 64.19 的假高值")
    collect_runs_list(rows, "moe_cache_flint_ab_20261115.json", "flint MoE 缓存 A/B 交替", FLINT,
                      flint_no, "A/B/A/B 8 轮×2，判定假高值")

    # 6) Coder390 投机深度
    def spec_verdict(it):
        return "采纳（保持现配置）" if it.get("spec_draft_max") == 2 else "未采纳"

    collect_phases(rows, "coder390_recheck_20261115.json", "Coder390 spec 深度", CODER, spec_verdict)
    collect_runs_list(rows, "coder390_long_20261115.json", "Coder390 spec 深度（长生成）", CODER,
                      spec_verdict, "gen=2048 各 3 轮，看 MTP 孵化期后的真实速度")

    # 7) 27B-LOW ngl 逐层
    def ngl_verdict(it):
        ngl = (it.get("flags") or {}).get("--n-gpu-layers")
        if ngl == "59":
            return "采纳"
        if ngl == "58":
            return "基线（改动前）"
        return "未采纳"

    collect_phases(rows, "cfg_regression_low_20261115.json", "27B-LOW ngl 探针", LOW, ngl_verdict)
    collect_phases(rows, "cfg_regression_low_long_20261115.json", "27B-LOW ngl 探针（长生成）", LOW, ngl_verdict)
    collect_phases(rows, "cfg_regression_low59_short_20261115.json", "27B-LOW ngl 探针（gen512 补测）", LOW,
                   ngl_verdict)

    # 8) local_model 配置回归复核
    collect_phases(rows, "cfg_regression_local_20261115.json", "local_model 配置回归", LOCAL, "仅记录",
                   "；扫的是 cpu_moe_layers，非本次变更项")

    # 9) flint batch_size
    collect_phases(rows, "flint_batch_20261115.json", "flint batch_size 对比", FLINT, "未采纳（噪声内）",
                   "b=2048 仅 2 轮且波动 11%，差异在噪声内")

    # 10) 产品路径 A/B（8900->8100，走真实接口）
    ab = load("low_ab_prod_20261115.json")
    for it in ab:
        vals = it["vals"]
        rows.append(row(
            批次="27B-LOW 产品路径 A/B", 时间="2026-11-16 00:20",
            实验=f"prod_ngl{it['ngl']}", 模型=LOW, ngl=it["ngl"], spec_draft_max=2,
            ctx=16000, batch=1600, ubatch=512, gen_tokens=512, 轮数=len(vals),
            中位tps=round(statistics.median(vals), 2),
            最低tps=min(vals), 最高tps=max(vals), 极差=round(pct(vals), 1),
            结论="采纳" if it["ngl"] == 59 else "回滚目标",
            备注="POST /api/models/load 走产品链路，端到端 chat 回执",
        ))
    return rows


def write(rows):
    rows.sort(key=lambda r: (r["批次"], str(r["实验"])))
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_proxy():
    """代理开销：每轮一行，不要把原始 repr 塞进单元格。"""
    d = load("proxy_overhead_20261115.json")
    cols = ["模型", "场景", "链路", "轮次", "墙钟ms", "TTFTms", "总ms", "prefill_tps", "chunks",
            "gap_p50_ms", "gap_p95_ms"]
    with open(PROXY_OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for scene in ("nonstream", "stream"):
            for path, runs in (d.get(scene) or {}).items():
                for i, r in enumerate(runs, 1):
                    w.writerow([
                        d.get("model", ""), scene, path, i,
                        round(r["wall_ms"], 1) if r.get("wall_ms") is not None else "",
                        r.get("ttft_ms", ""),
                        round(r["total_ms"], 1) if r.get("total_ms") is not None else "",
                        round(r["prefill_tps"], 1) if r.get("prefill_tps") else "",
                        r.get("chunks", ""), r.get("gap_p50_ms", ""), r.get("gap_p95_ms", ""),
                    ])
    return d


def check(rows):
    print(f"行数 {len(rows)}，写出 {OUT}")
    want = {
        ("27B-LOW 产品路径 A/B", "prod_ngl58"): 20.42,
        ("27B-LOW 产品路径 A/B", "prod_ngl59"): 23.43,
        ("Coder390 spec 深度（长生成）", "L_spec2"): 73.14,
        ("Coder390 spec 深度（长生成）", "L_spec1"): 58.79,
    }
    bad = 0
    idx = {(r["批次"], r["实验"]): r for r in rows}
    for key, exp in want.items():
        got = idx.get(key, {}).get("中位tps")
        ok = got is not None and abs(float(got) - exp) <= 0.06
        print(f"  {'OK ' if ok else 'BAD'} {key} 期望 {exp} 实得 {got}")
        bad += 0 if ok else 1
    # local_model 峰值锚点
    peak = max((r for r in rows if r["模型"] == LOCAL and r["中位tps"] != ""),
               key=lambda r: float(r["中位tps"]))
    print(f"  local_model 最高档 {peak['实验']} = {peak['中位tps']} t/s")
    flint = [float(r["中位tps"]) for r in rows
             if r["模型"] == FLINT and r["批次"].startswith("flint MoE 缓存 A/B") and r["中位tps"] != ""]
    print(f"  flint A/B 中位 {flint}（基线与 1536 应差一个数量级）")
    return bad


def main():
    rows = build()
    n = write(rows)
    write_proxy()
    print(f"写出 {n} 行 -> {OUT}")
    print(f"写出代理开销 -> {PROXY_OUT}")
    if "--check" in sys.argv:
        return 1 if check(rows) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
