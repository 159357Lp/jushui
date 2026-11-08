"""驱动更新前后解码/prefill 速度对比：同模型、同 build、同命令行，只换驱动。

背景：显卡驱动在 2026-11-05 更新到 621.14（驱动包 32.0.16.2114，INF 日期 2026-10-27），
想知道"生成速度有没有被优化"。能拿来当基线的只有 2026-10-20/21 的 llama-bench 存档
（_pydiag/llbench_results.csv，94 行，build 一律 fastest-b11552）：

  ngl=66 tg128  36.73897 ±0.339305 / 37.143034 ±0.048159   ← 同一条命令行跑了两次
  ngl=66 pp512  2556.908385 ±160.827472 / 2527.53446 ±201.194170

同命令行两次的极差是 1.1%（tg）/ 1.2%（pp），所以这把尺子的分辨率在 1% 量级。
另外两条被排除的"更近的"基线不能用，理由写在这里免得下次又捡起来：
  * bench_flint_ncmoe.csv（10-27）：同配置 5 次跑 53.6~71.3 t/s，散布 33%，
    HTTP 台架带真实生成与并发热，分辨率远不如 llama-bench；
  * spec_flags_results.csv（10-21）：base 档 59.2 / 62.0，5% 散布，同样太粗。

前提闸门（这是本探针最重要的一条）：ngl=66 要把 14.81 GiB 权重全压上卡。基线那两轮
跑完后的空闲显存是 15364 / 15240 MiB（桌面底噪 ~940 MiB）。空闲不足时 llama-bench
不报错，它把放不下的层悄悄留在 CPU —— 实测留在 CPU 的档是 ngl=61，tg128 只有
15.4~15.6 t/s，比全驻留慢 2.4 倍。带着这种数回来会直接得出"新驱动慢了 60%"的假结论。
所以空闲显存不到闸门值，这里拒绝跑，而不是跑完再解释。

判据按噪声带来定：band = max(2*sqrt(σa^2 + σb^2), 3%*基线)。落在带内就是"测不出差别"，
不许说谁快。

    python -X utf8 _pydiag/driver_ab.py --check      # 只读：基线/命令行/闸门，不加载模型
    python -X utf8 _pydiag/driver_ab.py              # 实测 3 轮并判定（要加载 14.8 GiB 模型）
    python -X utf8 _pydiag/driver_ab.py --break band0        # 反向对照：取消噪声带必须报"有差别"
    python -X utf8 _pydiag/driver_ab.py --break wrongbase    # 反向对照：基线取错档必须报"变慢"
    python -X utf8 _pydiag/driver_ab.py --break noconfig     # 反向对照：配置核验松掉必须放过 build 漂移
    python -X utf8 _pydiag/driver_ab.py --break faithful     # 正向对照：原样复刻必须零异议
"""
import csv
import io
import json
import math
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # D:\掬水\lmloader
WORKDIR = os.path.dirname(ROOT)              # D:\掬水（llama-bench 的 argv 中文会乱码，模型用相对路径）
BASELINE = os.path.join(HERE, "llbench_results.csv")
OUT = os.path.join(HERE, "driver_ab_results.csv")

BUILD = "fastest-b11552"
NGL = "66"                 # 可被 --ngl 覆盖；覆盖后基线只认真等于该 config 串的存档行
TESTS = ["-p", "512", "-n", "128", "-r", "3"]
TOTAL_LAYERS = 66          # 这只模型的总层数：-ngl 66 才是"全驻留"
MODEL_BYTES = 15523550528  # 存档 CSV 里的 model_size，与基线同一个数
# 权重之外还要给 KV / 计算缓冲 / CUDA 上下文留的零头。ngl=66 时这个式子算出
# 15212 MiB，与实测能跑的两轮（跑完后空闲 15364 / 15240 MiB）吻合。
NON_WEIGHT_MARGIN_MIB = 400


def required_free_mib(ngl):
    """这一档要多少空闲显存才谈得上"和基线一样全驻留"。

    估算按层数线性摊权重：NVFP4 各层同量级，误差在几十 MiB。真正不能碰的是
    低估——低估会让 llama-bench 悄悄把放不下的层留在 CPU，速度直接砍一半，
    读成"驱动变慢"。
    """
    return int(MODEL_BYTES / 1048576 * int(ngl) / TOTAL_LAYERS) + NON_WEIGHT_MARGIN_MIB


MODEL_REL = os.path.relpath(
    os.path.join(ROOT, "models", "esatapedico",
                 "Qwen3.8-27B-NVFP4-MTP-GGUF", "Qwen3.8-27B-NVFP4-MTP-LOW.gguf"),
    WORKDIR)

# 基线跑完后的空闲显存是 15364/15240 MiB；低于 required_free_mib(ngl) 就不足以复刻那条式子。
# 噪声带下限：3%。同命令行两次的实测极差 1.1%，留 3 倍余量才敢叫"优化了"。
BAND_FLOOR_FRACTION = 0.03
# 逐行核验：这些列必须与基线存档里的值一致，否则比的是两条不同的式子。
# 值全部从 llbench_results.csv 现读，不在这儿手写期望值——手写的那份会随引擎升级悄悄过期。
CHECK_COLS = ("model_size", "n_gpu_layers", "n_threads", "n_batch", "n_ubatch",
              "type_k", "type_v", "flash_attn", "repack", "no_kv_offload",
              "lazy_mode", "load_mode")


def decode(raw):
    if isinstance(raw, bytes):
        for enc in ("utf-8", "gbk"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", "replace")
    return raw


def driver_version():
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True,
                         timeout=20).stdout.strip()
    return out.splitlines()[0] if out else "?"


def free_vram_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout.strip()
    return int(out.splitlines()[0])


def gpu_holders():
    """空闲不足时告诉他该关谁——桌面底噪比基线高出多少，得能算出来。"""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                          "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20).stdout
    return [ln for ln in out.strip().splitlines() if ln]


def test_label(row):
    p, g = int(float(row.get("n_prompt") or 0)), int(float(row.get("n_gen") or 0))
    return f"pp{p}" if p and not g else (f"tg{g}" if g and not p else f"pp{p}@tg{g}")


def read_baseline(path=BASELINE, ngl=None, config=None):
    """从存档里取 build 与 config 串都一致的那几行，按 pp/tg 分组。

    config 精确相等才算基线（默认就是 f"ngl={ngl}"）：像 'ngl=66 -nkvo 1' 这种
    只差后缀的档把 KV 留在 CPU，tg128 只有 14.55 t/s —— 按前缀匹配会把它当成基线，
    于是"新驱动提速 155%"。这条正是 --break wrongbase 要打的靶子。

    把存档自带的配置列一起带出来（CHECK_COLS），新跑的才能逐列对账——
    比的是不是同一条式子，不该由我这里手写期望值。
    """
    ngl = NGL if ngl is None else ngl
    want_config = config if config is not None else f"ngl={ngl}"
    got = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("build") != BUILD or r.get("config") != want_config:
                continue
            key = r["test"]
            row = {"tps": float(r["tps"]), "stddev": float(r["stddev"] or 0),
                   "test_time": r["test_time"], "free_after": r.get("free_after")}
            row.update({c: (r.get(c) or "").strip() for c in CHECK_COLS})
            got.setdefault(key, []).append(row)
    if not got:
        raise SystemExit(f"RED: 基线里找不到 build={BUILD} config={want_config!r} 的行（{path}）")
    return got


def cmd_line():
    return [os.path.join(WORKDIR, "engines", BUILD, "llama-bench.exe"),
            "-m", MODEL_REL, "-ngl", NGL, "-o", "csv"] + TESTS


def parse_rows(text):
    lines = [ln for ln in text.splitlines() if "," in ln]
    if not lines:
        raise SystemExit("RED: llama-bench 没有输出 CSV（模型没加载/OOM/被打断）")
    rows = []
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        try:
            row["tps"] = float(row["avg_ts"])
        except (KeyError, TypeError, ValueError):
            continue
        row["test"] = test_label(row)
        rows.append(row)
    if not rows:
        raise SystemExit("RED: CSV 有行但一条都没解析出 avg_ts")
    return rows


def check_config(new_rows, base_rows, strict=True):
    """逐列对账：新跑的 build/量化/KV/线程必须与基线一致，不一致就不许比。

    基线只带 llbench_results.csv 的列名，build_commit 不在其中，所以改从
    本次运行自己核：同一次调用里两轮必须一致，且 build_number 必须是 11552
    （引擎目录名里那个数），否则说明 engines/fastest-b11552 被换过。
    """
    if not strict:
        return []
    problems = []
    numbers = {r.get("build_number") for r in new_rows}
    commits = {r.get("build_commit") for r in new_rows}
    if len(numbers) > 1:
        problems.append(f"本次各轮跑出多个 build_number：{sorted(map(str, numbers))}")
    if numbers != {"11552"}:
        problems.append(f"build_number={sorted(map(str, numbers))} 不是引擎名里的 11552，"
                        f"engines/{BUILD} 已被换过，基线不可比")
    if len(commits) > 1:
        problems.append(f"同一目录出现多个 build_commit：{sorted(map(str, commits))}")

    base_vals = {}
    for b in (base_rows or []):
        for col in CHECK_COLS:
            v = (b.get(col) or "").strip()
            if v:
                base_vals.setdefault(col, set()).add(v)
    for col in CHECK_COLS:
        got = {(r.get(col) or "").strip() for r in new_rows}
        if len(got) > 1:
            problems.append(f"本次各轮的 {col} 不自洽：{sorted(got)}")
        if col in base_vals and got != base_vals[col]:
            problems.append(f"{col} 基线 {sorted(base_vals[col])} → 本次 {sorted(got)}，"
                            f"这不是同一条式子，速度差不能记在驱动头上")
    if not base_vals:
        problems.append("基线行没带出任何可核对的配置列，对账无从谈起")
    return problems


def judge(base, new, break_mode=None):
    """基线组 vs 新测组，按噪声带出结论。返回 [(test, 判定, 明细)]。

    base/new 都是 [{"tps":..,"stddev":..}]。σ 取两者里更大的那个：组内 stddev
    与组间极差都要算进来，否则会把"两轮刚好挨着"当成高精度。
    """
    out = []
    for key in sorted(set(base) | set(new)):
        b = [x["tps"] for x in base.get(key, [])]
        n = [x["tps"] for x in new.get(key, [])]
        if not b or not n:
            out.append((key, "RED", f"缺一头：基线 {len(b)} 行 / 本次 {len(n)} 行"))
            continue
        mb, mn = statistics.mean(b), statistics.mean(n)
        sb = max(statistics.pstdev(b) if len(b) > 1 else 0.0,
                 max((x["stddev"] for x in base[key]), default=0.0))
        sn = max(statistics.pstdev(n) if len(n) > 1 else 0.0,
                 max((x["stddev"] for x in new[key]), default=0.0))
        band = 2 * math.sqrt(sb * sb + sn * sn)
        floor = BAND_FLOOR_FRACTION * abs(mb)
        if break_mode == "band0":
            band, floor = 0.0, 0.0
        lo = max(band, floor)
        d = mn - mb
        detail = (f"基线 {mb:.2f}（{len(b)} 轮 σ={sb:.2f}）→ 本次 {mn:.2f}"
                  f"（{len(n)} 轮 σ={sn:.2f}）Δ={d:+.2f}（{d / mb * 100:+.1f}%）"
                  f" 噪声带 ±{lo:.2f}")
        if abs(d) <= lo:
            out.append((key, "测不出差别", detail))
        elif d > 0:
            out.append((key, "快了", detail))
        else:
            out.append((key, "慢了", detail))
    return out


def selfcheck(break_mode=None):
    """反向对照台：不动显卡，纯用存档数字证明三条把关都是活的。

    恒真的探针等于没测，所以这里造两组"只差一丁点"的新数据：
      band0     —— 把噪声带取消，0.1% 的差也必须被报成"有差别"；正常模式下它必须落在带内。
      wrongbase —— 基线取 'ngl=66 -nkvo 1'（同 build、同 -ngl，但 KV 留在 CPU，
                   tg128 只有 14.55 t/s），同一批新数据必须被读成翻倍"快了"；
                   证明 config 逐字相等这条匹配在拦"看着像同一档"的行。
      noconfig  —— 配置核验松掉，build_number 漂到 99999 也必须放行；
                   正常模式必须拦住它。证明逐列对账在管事。
    """
    rows66 = read_baseline(ngl="66")
    fake_new = {k: [{"tps": v["tps"] * 1.001, "stddev": v["stddev"]} for v in vs]
                for k, vs in rows66.items()}
    normal = judge(rows66, fake_new)
    if break_mode == "band0":
        brk = judge(rows66, fake_new, break_mode="band0")
        any_diff = any(v in ("快了", "慢了") for _k, v, _d in brk)
        quiet_normal = all(v == "测不出差别" for _k, v, _d in normal)
        print("  正常模式（带内）: " + "; ".join(f"{k}={v}" for k, v, _ in normal))
        print("  band0（无噪声带）: " + "; ".join(f"{k}={v}" for k, v, _ in brk))
        print("  → " + ("报红成立：取消噪声带后 0.1% 被当成提速，说明带确实在拦"
                        if any_diff and quiet_normal else
                        "探针恒真：这条变异没能改变结论，噪声带不是把关项"))
        return 0 if (any_diff and quiet_normal) else 1
    if break_mode == "wrongbase":
        wrong = read_baseline(config="ngl=66 -nkvo 1")
        brk = judge(wrong, fake_new)
        hit = [(k, v) for k, v, _ in brk if v != "快了"]
        quiet_normal = all(v == "测不出差别" for _k, v, _d in normal)
        print("  正常基线（config 精确等于 ngl=66）: "
              + "; ".join(f"{k}={v}" for k, v, _ in normal))
        print("  错基线（ngl=66 -nkvo 1，KV 留在 CPU）: "
              + "; ".join(f"{k}={v}｜{d}" for k, v, d in brk))
        ok = not hit and quiet_normal
        print("  → " + ("报红成立：基线取错一档就把同一批数据读成翻倍提速，"
                        "config 精确匹配这条是活的" if ok
                        else f"探针失灵：{hit} 或正常模式没有全静默"))
        return 0 if ok else 1
    if break_mode == "noconfig":
        base = read_baseline()["tg128"]
        drift = dict(base[0])
        drift.update({"build_number": "99999", "build_commit": "deadbeef",
                      "type_k": "q4_0", "tps": 40.0})
        strict_problems = check_config([drift], base, strict=True)
        loose = check_config([drift], base, strict=False)
        print(f"  严格核验: {len(strict_problems)} 条异议")
        for s in strict_problems:
            print("     - " + s)
        print(f"  松掉核验: {len(loose)} 条异议")
        ok = len(strict_problems) >= 2 and not loose
        print("  → " + ("报红成立：build 漂移和 KV 类型漂移都会被逐列对账拦住" if ok
                        else "探针失灵：逐列对账没同时拦住 build_number=99999 与 type_k=q4_0"))
        return 0 if ok else 1
    if break_mode == "faithful":
        # 正向对照：把存档行原样扮成"本次跑出来的行"，严格核验必须一条异议都不提。
        # 少了这条，对账可以永远报红、探针永远不出数字，看着严实则废。
        rows = []
        for vs in read_baseline().values():
            for b in vs:
                r = dict(b)
                r.update({"build_number": "11552", "build_commit": "23b0202a1"})
                rows.append(r)
        problems = check_config(rows, rows, strict=True)
        print(f"  扮成同一条式子的 {len(rows)} 行 → 严格核验异议 {len(problems)} 条")
        for s in problems:
            print("     - " + s)
        ok = not problems
        print("  → " + ("绿灯成立：对账能通过，实测时有机会出结论" if ok
                        else "对账失灵：连原样复刻都被拦住，实测永远出不了数"))
        return 0 if ok else 1
    raise SystemExit(f"--break 只认 band0 / wrongbase / noconfig / faithful，给了 {break_mode}")


def write_rows(results, meta):
    fresh = not os.path.exists(OUT)
    with open(OUT, "a", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        if fresh:
            w.writerow(["run_id", "driver_version", "free_before_mib", "round",
                        "test", "tps", "stddev", "build_number", "build_commit",
                        "model_size", "baseline"])
        w.writerows(results)
        if meta:
            w.writerow(["#", meta, "", "", "", "", "", "", "", "", ""])


def main():
    global NGL
    args = sys.argv[1:]
    if "--ngl" in args:
        try:
            NGL = args[args.index("--ngl") + 1]
        except (IndexError, ValueError):
            raise SystemExit("--ngl 后面要跟一个层数（基线只认 ngl=46 / 56 / 61 / 66 这四个档）")
        if NGL not in {"46", "56", "61", "66"}:
            # 只放行存档里 config 串恰好等于该档的：新档位没有旧驱动基线，
            # 跑出来的数没人能对比。
            raise SystemExit(f"--ngl 只能是 46 / 56 / 61 / 66（旧驱动基线所在的四档），给了 {NGL}")
    if "--break" in args:
        mode = args[args.index("--break") + 1] if len(args) > args.index("--break") + 1 else None
        if not mode:
            raise SystemExit("--break 后面要跟 band0 / wrongbase / noconfig / faithful")
        sys.exit(selfcheck(mode))

    need = required_free_mib(NGL)
    base = read_baseline()
    print(f"基线（旧驱动 {BUILD} / ngl={NGL}，来自 {os.path.basename(BASELINE)}）：")
    for key, vs in sorted(base.items()):
        print(f"  {key:<8} " + " / ".join(f"{v['tps']:.2f}±{v['stddev']:.2f}"
                                         f"（{v['test_time']}）" for v in vs))
    cmd = cmd_line()
    print(f"待跑命令行：cd {WORKDIR} && " + " ".join(cmd))

    free = free_vram_mib()
    print(f"当前驱动 {driver_version()}  空闲显存 {free} MiB"
          f"（ngl={NGL} 需要 ≥{need} MiB = 权重 {MODEL_BYTES/1073741824*int(NGL)/TOTAL_LAYERS:.2f} GiB"
          f" + 零头 {NON_WEIGHT_MARGIN_MIB} MiB）")
    if "--check" in args:
        print(f"模型文件：{MODEL_REL} 存在={os.path.exists(os.path.join(WORKDIR, MODEL_REL))}")
        print(f"空闲低于闸门时 llama-bench 不报错，它把放不下的层留在 CPU，"
              f"速度直接跌到那一档的量级（ngl=61 只有 15.5 t/s、ngl=46 只有 5.4），"
              f"读出来会像『驱动变慢』。" if free < need else "空闲达标，可以跑实测。")
        print("--check：只读，没加载模型")
        return

    if free < need:
        holders = gpu_holders()
        print(f"RED: 空闲显存 {free} < 闸门 {need}，跑出来的会是'部分驻留'的速度，"
              f"不能和新驱动比。基线那几轮跑完后的空闲是 15364 / 15240 MiB。")
        print(f"卡上进程 {len(holders)} 个（nvidia-smi 在 Windows 不给逐进程显存数，"
              f"只能按名字判断）：")
        for h in holders[:12]:
            print("   " + h)
        sys.exit(1)

    rounds = 3
    all_rows = []
    for i in range(rounds):
        p = subprocess.run(cmd, capture_output=True, cwd=WORKDIR, timeout=3600)
        rows = parse_rows(decode(p.stdout) + decode(p.stderr))
        for r in rows:
            r["_round"] = i + 1
        all_rows += rows
        print("  第 %d 轮：" % (i + 1) + "  ".join(
            f"{r['test']}={r['tps']:.2f}±{float(r['stddev_ts'] or 0):.2f}" for r in rows))

    problems = check_config(all_rows, base.get("tg128"))
    if problems:
        print("RED: 条件对账不过，不比速度：")
        for s in problems:
            print("   " + s)
        sys.exit(1)

    grouped = {}
    for r in all_rows:
        grouped.setdefault(r["test"], []).append(
            {"tps": r["tps"], "stddev": float(r.get("stddev_ts") or 0)})
    print(f"\n判定（噪声带 = max(2√(σa²+σb²), {BAND_FLOOR_FRACTION:.0%}×基线)）：")
    for key, verdict, detail in judge(base, grouped):
        print(f"  {key:<8} {verdict:<6} {detail}")

    drv = driver_version()
    rid = f"{drv}-{statistics.median([r['tps'] for r in all_rows]):.1f}"
    write_rows([[rid, drv, free, r["_round"], r["test"], f"{r['tps']:.6f}",
                 r.get("stddev_ts", ""), r.get("build_number", ""),
                 r.get("build_commit", ""), r.get("model_size", ""),
                 json.dumps({k: [x["tps"] for x in v] for k, v in base.items()},
                            ensure_ascii=False)] for r in all_rows],
               f"本轮基线来自 2026-10-20/21 存档；命令行 {' '.join(cmd[1:])}")
    print(f"逐轮数据已追加 -> {OUT}")


if __name__ == "__main__":
    main()
