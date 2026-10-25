"""设置页的结构判据：两张内置引擎卡并排 + 可插拔引擎自成一节 + 一张版本表。

重排前更新/回退长在两张卡片里、可插拔引擎单独一大块还没有回退；这三条一旦回退
成旧布局，测试就该报红。行为（提交给后端什么参数）在 _pydiag/shot_settings_page.py
里连着截图一起判。
"""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
)


class _FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(qapp):
    from lmloader.gui.pages.settings import SettingsPage
    return SettingsPage(_FakeApi())


DISCOVERED = [
    {"name": "primary", "kind": "llama", "binary_path": "D:/e/official/llama-server.exe",
     "formats": [".gguf"], "source": "config"},
    {"name": "ternary", "kind": "llama", "binary_path": "D:/e/ternary/llama-server.exe",
     "formats": [".gguf", ".gggf"], "source": "config"},
    {"name": "vllm@vllm-server", "kind": "vllm", "binary_path": "D:/vllm/vllm-server.exe",
     "formats": [".safetensors"], "source": "scan"},
    {"name": "rwkv-runner", "kind": "rwkv", "binary_path": "D:/e/rwkv/runner.exe",
     "formats": [".bin"], "source": "custom"},
]
CUSTOMS = [
    {"name": "rwkv-runner", "kind": "rwkv", "binary_path": "D:/e/rwkv/runner.exe",
     "history": [{"binary_path": "D:/e/rwkv/old.exe", "version": "b1719"}]},
    {"name": "onnx-clip", "kind": "onnx", "binary_path": "D:/e/onnx/clip.exe"},
]


def _titles(page):
    return [g.title() for g in page.findChildren(QGroupBox)]


def _buttons_in_row(page, row: int) -> list[QPushButton]:
    widget = page.version_table.cellWidget(row, 5)
    return [] if widget is None else widget.findChildren(QPushButton)


def test_builtin_engine_cards_share_one_row(page):
    """重排后的结构：两张内置引擎卡并排一行，可插拔引擎自成一节。

    原来这条判"三张卡同一行"，但可插拔引擎已经改成整幅表格单独一节，
    三卡并排不再是目标布局；崩溃（QPushButton 没有 title）把这点盖住了。
    """
    from lmloader.gui.i18n import tr

    titles = _titles(page)
    pair = {tr("settings.primary_engine"), tr("settings.ternary_engine")}
    assert pair <= set(titles), f"缺内置引擎卡：{pair - set(titles)}"
    assert tr("settings.pluggable_engine") in titles, "缺可插拔引擎区"

    rows = [l for l in page.findChildren(QHBoxLayout)
            if l.count() == 2
            and all(l.itemAt(i).widget() is not None for i in (0, 1))
            and all(hasattr(l.itemAt(i).widget(), "title") for i in (0, 1))]
    assert any({l.itemAt(0).widget().title(), l.itemAt(1).widget().title()} == pair
               for l in rows), "两张内置引擎卡不在同一行"


def test_update_controls_live_in_the_table_not_the_cards(page):
    from lmloader.gui.i18n import tr

    table = page.version_table
    assert table.rowCount() == 2, "槽位行没建出来"
    for row, slot in enumerate(("primary", "ternary")):
        texts = [b.text() for b in _buttons_in_row(page, row)]
        for key in ("settings.check_update", "settings.update_engine",
                    "settings.rollback_engine"):
            assert tr(key) in texts, f"{slot} 行少了 {key}"
        assert getattr(page, f"{slot}_check_btn").parentWidget() is not None

    cards = [g for g in page.findChildren(QGroupBox)
             if g.title() in {tr("settings.primary_engine"), tr("settings.ternary_engine")}]
    assert cards, "两张内置引擎卡不见了"
    for card in cards:
        assert not [b for b in card.findChildren(QPushButton)
                    if b.text() == tr("settings.check_update")], "更新按钮还留在卡片里"


def test_registered_and_scanned_engines_get_their_own_rows(page):
    from lmloader.gui.i18n import tr

    page._fill_engine_rows(DISCOVERED, CUSTOMS)
    table = page.version_table
    assert table.rowCount() == 2 + 2 + 1, "两条登记 + 一条扫描，行数不对"

    texts = [table.item(r, 0).text() for r in range(table.rowCount())]
    assert texts[:2] == [tr("settings.engine_row_primary"), tr("settings.engine_row_ternary")]
    assert "rwkv-runner" in texts and "onnx-clip" in texts
    assert table.item(0, 3) is not None and ".gguf" in table.item(0, 3).text()

    swap, rollback = page._custom_actions["rwkv-runner"]
    assert swap.text() == tr("settings.swap_binary")
    assert rollback.isEnabled(), "有历史却不让回退"
    swap2, rollback2 = page._custom_actions["onnx-clip"]
    assert not rollback2.isEnabled(), "没历史也能点回退"

    scan_row = texts.index("vllm@vllm-server")
    assert table.item(scan_row, 5).text() == tr("settings.action_none")
    assert _buttons_in_row(page, scan_row) == []


def test_only_one_save_button_for_the_whole_page(page):
    from lmloader.gui.i18n import tr

    saves = [b for b in page.findChildren(QPushButton) if b.text() == tr("settings.save")]
    assert len(saves) == 1
    assert tr("settings.download_save") not in [b.text() for b in page.findChildren(QPushButton)]
    download = [g for g in page.findChildren(QGroupBox) if g.title() == tr("settings.download")]
    assert download, "下载卡没了"
    assert tr("settings.download_saved_hint") in [l.text() for l in download[0].findChildren(QLabel)], \
        "下载卡没说明它跟着哪个按钮保存"


def test_version_column_shares_elastic_width_with_path(page):
    """版本列不能退回 ResizeToContents：它会被挤到两百来像素。

    截图里路径列 1392px、版本列 232px，短路径旁边空出半屏；路径列独占
    Stretch 就是这个结果。两列同为 Stretch 才是目标版面。
    """
    page.setAttribute(Qt.WA_DontShowOnScreen, True)
    page.resize(1300, 900)
    page.show()
    QApplication.processEvents()

    table = page.version_table
    header = table.horizontalHeader()
    assert header.sectionResizeMode(2) == QHeaderView.Stretch
    assert header.sectionResizeMode(4) == QHeaderView.Stretch, \
        "版本列必须是 Stretch，否则长版本会竖排"
    path_w, version_w = table.columnWidth(2), table.columnWidth(4)
    page.close()

    assert abs(path_w - version_w) <= 2, f"路径/版本没有平分弹性宽度：{path_w}/{version_w}"
    assert version_w >= 300, f"版本列仍被挤压：{version_w}px"


def test_long_version_text_does_not_blow_up_row_height(page):
    """整段 --version 原文只进 tooltip；表格里是单行身份，行高不随原文变。"""
    raw = (
        "version: 0.6.0-dev (build 11552, commit 23b0202a1; "
        "built with Clang 20.1.8 for Windows x86_64)"
    )
    page.setAttribute(Qt.WA_DontShowOnScreen, True)
    page.resize(1300, 900)
    page.show()
    QApplication.processEvents()

    page._show_engine_version("primary", {"raw": raw, "build": 11552})
    page.primary_latest_lbl.setText("b11871 · 60 MB")
    page._reflow_rows()
    QApplication.processEvents()

    text = page.primary_ver_lbl.text()
    tooltip = page.primary_ver_lbl.toolTip()
    height = page.version_table.rowHeight(0)
    page.close()

    assert text == "0.6.0-dev · b11552 · 23b0202a1", f"版本行没有压成单行身份：{text}"
    assert "built with" not in text
    assert "built with" in tooltip, "完整原文丢了，应该留在 tooltip 里"
    assert height <= 90, f"长版本把行高撑到 {height}px，又回到竖排老样子"
