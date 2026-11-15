"""Read the mutation tables of every reverse-control harness without running it.

Extra roots' harness executes its whole suite at module level, so importing a
harness to ask "where does this anchor point?" would edit product source and
burn nine pytest runs. The tables are therefore parsed with ``ast``.

Shapes differ per harness and are matched explicitly, never guessed:
  run_stats_break.ANCHORS      [(label, relpath, old, new, test_name), ...]
  coexistence_break.MUTATIONS  {label: (old, new, test_name), ...} anchored on SRC
  extra_roots_break.MUTATIONS  [(label, SRC / relpath, old, new), ...]
  auto_tier_break.MUTATIONS    同上，锚点写在模块级常量里（跨四个文件）
  vram_headroom_break.MUTATIONS 同上（跨 planner/offload.py 与 hardware_costs.py）
  monitor_gpu_break.MUTATIONS   同上（跨 api/routes/monitor.py 与 gui/pages/monitor.py）
  strata_break.MUTATIONS        同上（跨 router/proc_launch/lifecycle_instance/strata）
  *_break.MUT                  [(label, old, new, key), ...] anchored on SRC
  mutate_audit_fixes           [(label, target_key, old, new), ...] on TARGETS
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESSES = {
    "_pydiag/run_stats_break.py": "labeled-file",
    "_pydiag/resident_break.py": "labeled-file",
    "_pydiag/coexistence_break.py": "one-file-dict",
    "_pydiag/extra_roots_break.py": "path-per-row",
    "_pydiag/auto_tier_break.py": "path-per-row",
    "_pydiag/vram_headroom_break.py": "path-per-row",
    "_pydiag/monitor_gpu_break.py": "path-per-row",
    "_pydiag/strata_break.py": "path-per-row",
    "_pydiag/cache_ram_obs_b_break.py": "one-file-list",
    "_pydiag/llbench_e_break.py": "one-file-list",
    "_pydiag/llbench_f_break.py": "one-file-list",
    "mutate_audit_fixes.py": "keyed-targets",
}


def rel(target) -> str:
    """Normalise any spelling of a target to a repo-relative path."""
    s = str(target).replace("\\", "/")
    root = str(ROOT).replace("\\", "/").rstrip("/") + "/"
    return s[len(root):] if s.startswith(root) else s


def _assign(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    raise AssertionError(f"no {name} in {[type(n).__name__ for n in tree.body][:3]}")


def _literal_call(node):
    if isinstance(node, ast.Call):
        node = node.args[0]
    return node


def src_of(tree) -> str:
    return rel(ast.literal_eval(_literal_call(_assign(tree, "SRC"))))


def row_path(node) -> str:
    """Resolve `SRC / "a/b.py"` to a repo-relative path under lmloader/."""
    if isinstance(node, ast.BinOp):
        node = node.right
    return "lmloader/" + str(ast.literal_eval(_literal_call(node))).replace("\\", "/").lstrip("./")


def anchors():
    """[(harness, label, target-relative-path, anchor-text), ...] for every table."""
    out = []
    for name, shape in HARNESSES.items():
        path = ROOT / name
        if not path.exists():
            # 有的台子只活在本地工作区（.gitignore 挡掉的 mutate_*.py 和离线探针）。
            # 干净检出里没有它，就没有它的锚点可审——这不叫跳过，没正文可锚。
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if shape == "labeled-file":
            for label, target, old, _new, _test in ast.literal_eval(_assign(tree, "ANCHORS")):
                out.append((name, label, str(target).replace("\\", "/"), old))
        elif shape == "one-file-dict":
            base = src_of(tree)
            for label, (old, _new, _test) in ast.literal_eval(_assign(tree, "MUTATIONS")).items():
                out.append((name, label, base, old))
        elif shape == "one-file-list":
            base = src_of(tree)
            for label, old, _new, _key in ast.literal_eval(_assign(tree, "MUT")):
                out.append((name, label, base, old))
        elif shape == "keyed-targets":
            keys = ast.literal_eval(_assign(tree, "TARGETS"))
            for label, key, old, _new in ast.literal_eval(_assign(tree, "MUTATIONS")):
                out.append((name, label, keys[key], old))
        else:
            for el in _assign(tree, "MUTATIONS").elts:
                label, target, old, _new = el.elts
                out.append((name, ast.literal_eval(label), row_path(target), ast.literal_eval(old)))
    return out
