"""反向对照台的锚点必须各自命中恰好一处。

拆包把正文搬了家（lifecycle → lifecycle_instance、offload_planner →
planner/coexistence、i18n → locales/en），变异台的锚点却还写在旧文件里。锚点
命中 0 次时，台子只会说"没找到变异点"——那等于这一轮什么都没改坏就宣布判据有效。
本判据把"每条锚点在其目标文件里恰好命中一次"钉成常态，搬家时它会先红。

负对照见最后一条测试：搬走的正文如果被当作"还在原文件里"，判据必须报错。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("anchor_table", ROOT / "_pydiag" / "anchor_table.py")
anchor_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(anchor_table)


def _sources():
    out = {}
    for sub in ("lmloader", "_pydiag"):
        for path in (ROOT / sub).rglob("*.py"):
            if "__pycache__" in path.parts or "split_backup" in path.parts:
                continue
            out[str(path.relative_to(ROOT)).replace("\\", "/")] = path.read_text(encoding="utf-8")
    return out


def _stale(rows, sources):
    """[(harness, label, target, hits)] —— 命中次数不是恰好 1 的锚点。"""
    bad = []
    for harness, label, target, old in rows:
        if target not in sources:
            bad.append((harness, label, target, "文件不存在"))
            continue
        hits = sources[target].count(old)
        if hits != 1:
            bad.append((harness, label, target, hits))
    return bad


def test_harness_tables_are_all_read():
    """在场台子的每一条表都要被解析出来；某张表改了写法时这条先红，而不是静默少测。

    仓库只跟踪 run_stats / coexistence 两台（其余是本地变异台与离线探针），
    所以下限按跟踪部分定：44 条锚点，低于 40 就是有一台整表没解析出来。
    """
    rows = anchor_table.anchors()
    present = {name for name in anchor_table.HARNESSES if (ROOT / name).exists()}
    per = {}
    for harness, _label, _target, _old in rows:
        per[harness] = per.get(harness, 0) + 1
    assert set(per) == present, (
        f"有的台子一条锚点都没解析出来：缺 {present - set(per)}")
    assert len(per) >= 2 and sum(per.values()) >= 40, per


def test_every_mutation_anchor_hits_exactly_one_place():
    sources = _sources()
    bad = _stale(anchor_table.anchors(), sources)
    assert not bad, "\n".join(
        f"{h} · {label} · {t} 命中 {hits} 次" for h, label, t, hits in bad)


def test_an_anchor_left_behind_by_a_move_is_reported():
    """搬走的正文若仍被锚在旧文件，判据必须报红——不能因为"没找到"就放行。"""
    sources = _sources()
    moved = ("run_stats_break.py", "假想：正文搬进 lifecycle_instance.py 了",
             "lmloader/engine/lifecycle.py", "rec = self._parse_timing(cleaned)")
    ambiguous = ("extra_roots_break.py", "假想：两处一模一样的 commit",
                 "lmloader/infra/database.py", "            await db.commit()")
    flagged = {(h, label) for h, label, _t, _hits in _stale([moved, ambiguous], sources)}
    assert (moved[0], moved[1]) in flagged, "锚点落空却没被判据抓住"
    assert (ambiguous[0], ambiguous[1]) in flagged, "锚点有歧义却没被判据抓住"
