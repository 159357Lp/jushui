"""反向对照台：把 -ngl 默认档与内存侧硬门改坏，逐条确认 test_auto_tier_default 报红。

只会变绿的判据等于没测。每个变异都还原成原始字节再跑下一个。
锚点名单由 tests/test_mutation_anchors.py 通过 _pydiag/anchor_table.py 审：
每条必须在其目标文件里恰好命中一次，命中 0 次（正文搬走了）也算红。
所以本表的 old/new 全部写成字面量，不用变量拼 —— 拼出来的锚点审不了。
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "lmloader"
TESTS = "tests/test_auto_tier_default.py"


def read(p): return p.read_text(encoding="utf-8")
def write(p, t): p.write_text(t, encoding="utf-8")


MUTATIONS = [
    ("没存过配置仍按槽默认 999 执行", SRC / "engine/router.py",
     '    if run_config:\n'
     '        saved = run_config.get("n_gpu_layers")\n'
     '        return slot_default if saved is None else int(saved)\n'
     '    return -1\n',
     '    if run_config:\n'
     '        saved = run_config.get("n_gpu_layers")\n'
     '        return slot_default if saved is None else int(saved)\n'
     '    return slot_default\n'),

    ("存过的值也一律被改成自动分层", SRC / "engine/router.py",
     '        return slot_default if saved is None else int(saved)\n',
     '        return -1\n'),

    ("存档行的真假不再区分", SRC / "engine/router.py",
     '    if run_config:\n'
     '        saved = run_config.get("n_gpu_layers")\n',
     '    if False:\n'
     '        saved = run_config.get("n_gpu_layers")\n'),

    ("内存侧硬门永不判不可行", SRC / "engine/planner/offload.py",
     '    if disk > 0 and free_ram_mb and free_ram_mb > 0 and cpu_side_mb > ram_avail_mb:\n',
     '    if False:\n'),

    ("空闲内存测不到时猜一个界", SRC / "engine/planner/offload.py",
     '    if disk > 0 and free_ram_mb and free_ram_mb > 0 and cpu_side_mb > ram_avail_mb:\n',
     '    if disk > 0 and cpu_side_mb > (ram_avail_mb or 0):\n'),

    ("硬门无条件判不可行（假阳性）", SRC / "engine/planner/offload.py",
     '    infeasible = ""\n',
     '    infeasible = "假阳性"\n'),

    ("判了不可行仍然继续拼启动命令", SRC / "engine/router.py",
     '            elif plan.infeasible:\n',
     '            elif False:\n'),

    ("接口把不可行回成没有账目的 500", SRC / "api/routes/models.py",
     '    except ModelInfeasibleError as e:\n'
     '        raise HTTPException(status_code=400, detail=str(e))\n'
     '    if not success:\n'
     '        raise HTTPException(status_code=500, detail="Failed to load model")\n',
     '    except ModelInfeasibleError as e:\n'
     '        raise HTTPException(status_code=500, detail=str(e))\n'
     '    if not success:\n'
     '        raise HTTPException(status_code=500, detail="Failed to load model")\n'),

    ("GET /config 继续回显槽默认", SRC / "api/routes/models.py",
     '    config["n_gpu_layers"] = default_n_gpu_layers(saved, defaults["n_gpu_layers"])\n',
     '    config["n_gpu_layers"] = defaults["n_gpu_layers"]\n'),

    ("GUI 把后端的账目丢掉只报 HTTP 状态", SRC / "gui/api_client.py",
     '        try:\n'
     '            resp.raise_for_status()\n'
     '        except httpx.HTTPStatusError as e:\n'
     '            raise RuntimeError(_http_detail(e)) from e\n',
     '        try:\n'
     '            resp.raise_for_status()\n'
     '        except httpx.HTTPStatusError as e:\n'
     '            raise RuntimeError(str(e)) from e\n'),
]


def run(label, target, mutated):
    original = read(target)
    write(target, mutated)
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pytest", TESTS, "-q", "--no-header",
             "-p", "no:cacheprovider"],
            cwd=ROOT, capture_output=True, text=True,
        )
    finally:
        write(target, original)
    failed = p.returncode != 0
    tail = [ln for ln in p.stdout.splitlines() if ln.startswith("FAILED")]
    summary = [ln for ln in p.stdout.splitlines()
               if "passed" in ln or "failed" in ln or "error" in ln]
    print(("  报红 " if failed else "  没报红!! ") + label
          + " | " + (summary[-1] if summary else p.stdout[-200:]))
    for ln in tail[:4]:
        print("      " + ln.split(" - ")[0])
    assert read(target) == original, f"还原失败: {target}"
    return failed


if __name__ == "__main__":
    print("变异台：每条都必须报红")
    ok = 0
    for label, target, old, new in MUTATIONS:
        text = read(target)
        if text.count(old) != 1:
            raise SystemExit(
                f"锚点「{label}」在 {target.name} 里命中 {text.count(old)} 次（要求恰好 1 次）")
        ok += run(label, target, text.replace(old, new, 1))
    print(f"\n{ok}/{len(MUTATIONS)} 个变异被抓住")
    sys.exit(0 if ok == len(MUTATIONS) else 1)
