"""把 _pydiag/ub_scan_20261116/ 的原始 JSON 汇成一张表。

跑法：
  py -3.12 _pydiag/make_ub_scan_table_20261116.py
  py -3.12 _pydiag/make_ub_scan_table_20261116.py --check   # 只校验锚点

锚点是四组"方向相反"的实测关系，用来防止表格被重生成时悄悄变味：
  dense 9B   512=4114 > 1024=3671
  MoE    local 512=628  < 1024=992  < 2048=1299
  flint      512=463   < 819=607
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "ub_scan_20261116"
OUT = HERE / "ub_scan_records_2026-11-16.csv"

# 文件 -> (模型名, 架构, 量化)
LABELS = {
    "9b_dense_nvfp4.json": ("Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf", "qwen35 (dense)", "NVFP4"),
    "27b_low_dense_nvfp4.json": ("Qwen3.8-27B-NVFP4-MTP-LOW.gguf", "qwen35 (dense)", "NVFP4"),
    "local_model_moe_512_1024.json": ("local_model.gguf", "qwen35moe (33 层专家在 CPU)", "Q4_K"),
    "local_model_moe_2048.json": ("local_model.gguf", "qwen35moe (33 层专家在 CPU)", "Q4_K"),
    "flint_moe_512_819.json": ("flint-nvfp4.gguf", "MoE (28 层专家在 CPU)", "NVFP4"),
}

COLUMNS = ["模型", "架构", "量化", "ctx", "prompt_tok", "-ub", "compute_MiB",
           "显存增量_MiB", "加载_s", "选轮1_t/s", "选轮2_t/s", "选轮3_t/s",
           "稳态prefill_t/s", "相对512", "来源文件"]


def steady(r: dict) -> float:
    """第 1 轮含该 ub 组合的 CUDA JIT（实测 9B 上 47s），稳态看后几轮。"""
    rates = [x for x in (r.get("rates") or [])[1:]] or (r.get("rates") or [])
    return sorted(rates)[len(rates) // 2] if rates else 0.0


def build() -> list[dict]:
    rows: list[dict] = []
    base: dict[str, float] = {}
    for fname, (model, arch, quant) in LABELS.items():
        path = SRC / fname
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in data.get("rows") or []:
            if r.get("error"):
                continue
            rates = r.get("rates") or []
            med = steady(r)
            if r["ub"] == 512:
                base[model] = med
            rows.append({
                "模型": model, "架构": arch, "量化": quant,
                "ctx": data.get("ctx"), "prompt_tok": (r.get("prompt_n") or [None])[0],
                "-ub": r["ub"], "compute_MiB": r.get("compute_buf"),
                "显存增量_MiB": r.get("delta_mb"), "加载_s": r.get("load_s"),
                "选轮1_t/s": round(rates[0]) if rates else "",
                "选轮2_t/s": round(rates[1]) if len(rates) > 1 else "",
                "选轮3_t/s": round(rates[2]) if len(rates) > 2 else "",
                "稳态prefill_t/s": round(med),
                "相对512": round(med / base[model], 3) if model in base and base[model] else "",
                "来源文件": f"ub_scan_20261116/{fname}",
            })
    return rows


def anchors(rows: list[dict]) -> dict[str, float]:
    got = {}
    for r in rows:
        got[f"{r['模型']}|{r['-ub']}"] = r["稳态prefill_t/s"]
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    rows = build()
    if not rows:
        print("没有原始数据")
        return 2

    got = anchors(rows)
    expect = {
        "Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf|512": 4114,
        "Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf|1024": 3671,
        "Qwen3.8-27B-NVFP4-MTP-LOW.gguf|512": 890,
        "local_model.gguf|512": 628,
        "local_model.gguf|1024": 992,
        "local_model.gguf|2048": 1299,
        "flint-nvfp4.gguf|512": 463,
        "flint-nvfp4.gguf|819": 607,
    }
    bad = []
    for k, v in expect.items():
        actual = got.get(k)
        if actual is None:
            bad.append(f"{k} 缺")
        elif abs(actual - v) > max(3, v * 0.02):
            bad.append(f"{k}: 期望 {v}, 实得 {actual}")

    if args.check:
        if bad:
            print("锚点不符：")
            for b in bad:
                print("  -", b)
            return 1
        # 方向关系也要守住：dense 越大越慢、MoE 越大越快
        d9 = {r["-ub"]: r["稳态prefill_t/s"] for r in rows
              if r["模型"].startswith("Qwen3.8-9B")}
        if not (d9.get(512, 0) > d9.get(1024, 0) > d9.get(2048, 0)):
            print(f"dense 9B 的单调性反了：{d9}")
            return 1
        moe = {r["-ub"]: r["稳态prefill_t/s"] for r in rows
               if r["模型"] == "local_model.gguf"}
        if not (moe.get(512, 0) < moe.get(1024, 0) < moe.get(2048, 0)):
            print(f"MoE 的单调性反了：{moe}")
            return 1
        print(f"锚点全部对上（{len(rows)} 行，{len(expect)} 个数值锚 + 2 组单调性）")
        return 0

    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"写出 {OUT}（{len(rows)} 行）")
    if bad:
        print("注意，以下锚点与记忆不符：")
        for b in bad:
            print("  -", b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
