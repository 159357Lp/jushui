"""资源监控页：同一行卡片的数值/进度条/说明行必须对齐、卡片等高。

回归背景：卡片内部是「数值 → 进度条 → legend → detail」四槽。修复前 legend 行
只在有拆分数据时才 show()，其余卡片直接 hide() 把槽位塌掉——于是同一行里
内存/显存/磁盘是 4 行、CPU/交换区/GPU 是 3 行，detail 行（在 legend 之后）被
顶高约 26px，看起来"高的高低的低"（用户截图）。

修复：legend 槽位在每张卡里始终占位（不 hide，空文本 + 最小高度）+ 卡片内部
末尾加底部 stretch，把网格拉伸出的多余高度统一推到底部。

本测试锁：
  1. legend 槽位始终占位（不 hide）；
  2. 卡片内部末尾有底部 stretch；
  3. 结果：真实布局下同一行 value/bar/detail 同 y、同行卡片等高。

为什么用 show()+processEvents()：layout().activate() 只激活外层网格、不激活
group 内部子布局（内层 widget 会停在原点 y=40 的假象）；必须 show + 事件循环
才能拿到真实内层几何。为什么不用 sizeHint：wordWrap 标签的多行估算让 sizeHint
偏大，而网格会把同行卡片一律拉等高，sizeHint 高度 ≠ 实际渲染高度。
"""

import pytest
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPoint

GB = 1024 ** 3

MONITOR = {
    "cpu": {"percent": 3.7, "cores": 32},
    "memory": {"percent": 53.5, "used": int(16.7 * GB), "total": int(31.2 * GB)},
    "memory_breakdown": {
        "ram": {"weights": 0, "kv": 0, "recurrent": 0, "compute": 0, "output": 0},
        "vram": {"weights": 0, "kv": 0, "recurrent": 0, "compute": 0, "output": 0},
        "engine_rss_mib": 0,
    },
    "swap": {"percent": 1.0, "used": int(0.1 * GB), "total": int(8.0 * GB)},
    "gpu": {"gpus": [{
        "utilization": 0.0,
        "memory_used": int(2.2 * 1024),
        "memory_total": int(15.9 * 1024),
        "temperature": 38,
        "name": "NVIDIA GeForce RTX 5080 Laptop GPU",
    }]},
    "disk": {
        "busy_percent": 0, "read_mb_s": 0.0, "write_mb_s": 0.8,
        "used": int(122 * GB), "total": int(150 * GB), "drive": "D:",
    },
}
ENGINE = {"engines": {}, "loaded_models": []}

_CARDS = ("cpu_bar", "ram_bar", "swap_bar", "gpu_bar", "vram_bar", "disk_bar")
_ROWS = (("row0", _CARDS[0:3]), ("row1", _CARDS[3:6]))


class _FakeApi:
    """回样本数据：后台刷新的排队回调被 processEvents 处理时，结果也一致。"""

    def get_monitor(self):
        return MONITOR

    def get_engine(self):
        return ENGINE


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(qapp):
    from lmloader.gui.pages.monitor import MonitorPage
    p = MonitorPage(_FakeApi())
    p._render_data(MONITOR, ENGINE)
    return p


def _activate(page):
    """按真实窗口尺寸 show + 跑一轮事件循环，拿到 activate 之后的真实内层几何。

    processEvents 也会把后台刷新线程的排队回调跑掉（同样本数据，结果一致），
    因此几何是确定性的。
    """
    page.resize(940, 600)
    page.show()
    QApplication.processEvents()


def _y(page, widget):
    return widget.mapTo(page, QPoint(0, 0)).y()


def test_legend_slot_is_reserved_in_every_card(page):
    """legend 行必须始终占位——任一卡片把它 hide() 掉，detail 就会被顶高、重新错位。"""
    for attr in _CARDS:
        legend = getattr(page, attr)["legend"]
        assert not legend.isHidden(), f"{attr} 的 legend 槽位被隐藏了（塌槽→重新错位）"


def test_every_card_has_a_bottom_stretch(page):
    """卡片内部末尾必须是 stretch，网格拉伸出的多余高度才会统一沉到底部，
    而不是在 value/bar/legend/detail 之间按份数分摊导致各卡漂移不同。"""
    for attr in _CARDS:
        inner = getattr(page, attr)["group"].layout()
        last = inner.itemAt(inner.count() - 1)
        assert last.spacerItem() is not None, f"{attr} 内部缺底部 stretch"


def test_row_content_lines_up_and_cards_share_height(page):
    """同一行 value/bar/detail 必须在同一 y，且同行卡片等高——截图"高的高低的低"的
    直接判据。旧代码 hide legend 会让 detail 错位约 26px；修复后占位则对齐。
    （不判跨行全等：网格分窗口高度到两行会有 1px 取整差，非缺陷。）"""
    _activate(page)
    for row, attrs in _ROWS:
        cards = [getattr(page, a) for a in attrs]
        for key in ("value", "bar", "detail"):
            ys = {_y(page, c[key]) for c in cards}
            assert len(ys) == 1, f"{row} 的 {key} 行不同高：{ys}"
        hs = {c["group"].height() for c in cards}
        assert len(hs) == 1, f"{row} 卡片高度不齐：{hs}"
    # 只锁行内等高/对齐：跨行高度可能因网格把窗口高度分到两行而有 1px 取整差
    # （随全局样式表浮动），那不是缺陷，故不判跨行全等。
    page.close()
