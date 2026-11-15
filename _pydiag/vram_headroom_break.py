"""反向对照台：把显存预算的"实测头寸 + 逐笔明码"改坏，逐条确认判据报红。

只会变绿的判据等于没测。每个变异都还原成原始字节再跑下一个。
锚点名单由 tests/test_mutation_anchors.py 通过 _pydiag/anchor_table.py 审：
每条必须在其目标文件里恰好命中一次，命中 0 次（正文搬走了）也算红。
所以本表的 old/new 全部写成字面量，不用变量拼 —— 拼出来的锚点审不了。

变异全部选"判断改了但代码还跑得起来"的那种：崩在第几行不说明判据把住了什么。
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "lmloader"
TESTS = "tests/test_vram_headroom.py"


def read(p): return p.read_text(encoding="utf-8")
def write(p, t): p.write_text(t, encoding="utf-8")


MUTATIONS = [
    # 头寸那条式子整体失效：所有卡都退回盲扣比例
    ("实测头寸分支被关掉（所有卡退回盲扣比例）", SRC / "engine/planner/offload.py",
     '    if cost.vram_headroom_mb > 0:\n',
     '    if False:\n'),

    # 反过来：折扣分支被改成绝对值，"没量过头寸的卡一条决策都不改"就没人守了
    ("兜底折扣分支被改成不折扣（空闲量全额可用）", SRC / "engine/planner/offload.py",
     '        budget = (free_vram_mb * cost.vram_safety_fraction\n'
     '                  - cost.base_overhead_mb - rs_charged)\n',
     '        budget = (free_vram_mb\n'
     '                  - cost.base_overhead_mb - rs_charged)\n'),

    # 引擎上下文不再计价：每进程一份的 CUDA 上下文白送
    ("引擎上下文从预算里漏记", SRC / "engine/planner/offload.py",
     '                  - cost.engine_context_mb - cost.base_overhead_mb - rs_charged)\n',
     '                  - cost.base_overhead_mb - rs_charged)\n'),

    # prompt 缓存没设上限时当成 0：正是 14:39 那次塌陷漏掉的那笔
    ("没设 --cache-ram 时预留记 0（引擎自带的 8192 白送）", SRC / "engine/planner/offload.py",
     '    return ENGINE_DEFAULT_CACHE_RAM_MB if value < 0 else value\n',
     '    return max(value, 0.0)\n'),

    # 填 0 = 关掉缓存，也要强收 8192：把明码变成一刀切
    ("显式填 0 关掉缓存时仍按 8192 计价", SRC / "engine/planner/offload.py",
     '    return ENGINE_DEFAULT_CACHE_RAM_MB if value < 0 else value\n',
     '    return ENGINE_DEFAULT_CACHE_RAM_MB if value <= 0 else value\n'),

    # 非数字不回落到最贵的口径，而是当 0 —— 等于白送窟窿
    ("读不懂的 cache_ram_mb 当成 0 而不是引擎默认", SRC / "engine/planner/offload.py",
     '    except (TypeError, ValueError):\n'
     '        return ENGINE_DEFAULT_CACHE_RAM_MB\n',
     '    except (TypeError, ValueError):\n'
     '        return 0.0\n'),

    # 循环状态又被收第二遍：base_overhead 里那 188MB 白扣
    ("循环状态回到双重计价", SRC / "engine/planner/offload.py",
     '    rs_charged = max(0.0, (rs_full or 0.0) - cost.overhead_rs_mb)\n',
     '    rs_charged = (rs_full or 0.0)\n'),

    # 日志账目不再来自真实式子：数字对不上账的日志等于没账
    ("单模型分支的日志改回只报折扣", SRC / "engine/planner/offload.py",
     '        f"自动分层：{budget_split} − {rs_note} → 预算 {max(budget_mb, 0):.0f}MB；"\n',
     '        f"自动分层：空闲显存×{cost.vram_safety_fraction:.2f} − {rs_note}"\n'
     '        f" → 预算 {max(budget_mb, 0):.0f}MB"\n'),

    ("MoE 分支的日志改回只报折扣", SRC / "engine/planner/offload.py",
     '            f"MoE 专家分层：{budget_split} − {rs_note} → 预算 {budget_mb:.0f}MB"\n',
     '            f"MoE 专家分层：空闲显存×{cost.vram_safety_fraction:.2f} − {rs_note}"\n'
     '            f" → 预算 {budget_mb:.0f}MB"\n'),

    # 通用行带上头寸：没量过的卡也被拖进新式子
    ("通用兜底行自带实测头寸", SRC / "engine/hardware_costs.py",
     '    "vram_headroom_mb": 0.0,\n',
     '    "vram_headroom_mb": 128.0,\n'),

    # 4GB 天花板松掉：头寸重新变成折扣的替身
    ("头寸上限放宽到 400GB（等于不设限）", SRC / "engine/hardware_costs.py",
     '    if checked["vram_headroom_mb"] > 4096.0:\n',
     '    if checked["vram_headroom_mb"] > 409600.0:\n'),

    # 下限松掉：负头寸等于给预算加钱
    ("头寸允许填负数", SRC / "engine/hardware_costs.py",
     '                       ("vram_headroom_mb", 0.0)):\n',
     '                       ("vram_headroom_mb", -1e9)):\n'),
]


def run(label, target, mutated):
    original = read(target)
    write(target, mutated)
    try:
        p = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", TESTS, "-q", "--no-header",
             "-p", "no:cacheprovider"],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        )
    finally:
        write(target, original)
    failed = p.returncode != 0
    crashed = "SyntaxError" in p.stdout or "INTERNALERROR" in p.stdout
    tail = [ln for ln in p.stdout.splitlines() if ln.startswith("FAILED")]
    summary = [ln for ln in p.stdout.splitlines()
               if "passed" in ln or "failed" in ln or "error" in ln]
    print(("  报红 " if failed else "  没报红!! ") + label
          + ("（且是编译崩，判据没把关）" if crashed else "")
          + " | " + (summary[-1] if summary else p.stdout[-200:]))
    for ln in tail[:4]:
        print("      " + ln.split(" - ")[0])
    assert read(target) == original, f"还原失败: {target}"
    return failed


if __name__ == "__main__":
    # --only 关键字：只跑标签里含该关键字的那几条（排查"某条到底动了谁"）
    only = None
    if "--only" in sys.argv[1:]:
        only = sys.argv[1:][sys.argv[1:].index("--only") + 1]
    picked = [(lab, t, o, n) for lab, t, o, n in MUTATIONS
              if only is None or only in lab]
    if not picked:
        raise SystemExit(f"--only {only} 一条都没选中，现有标签见 MUTATIONS")
    print(f"变异台：{len(picked)} 条，每条都必须报红")
    ok = 0
    for label, target, old, new in picked:
        text = read(target)
        if text.count(old) != 1:
            raise SystemExit(
                f"锚点「{label}」在 {target.name} 里命中 {text.count(old)} 次（要求恰好 1 次）")
        ok += run(label, target, text.replace(old, new, 1))
    print(f"\n{ok}/{len(picked)} 个变异被抓住")
    sys.exit(0 if ok == len(picked) else 1)
