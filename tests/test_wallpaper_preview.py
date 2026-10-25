"""Wallpaper preview: cheap, page-scoped, and leaves no stale stylesheet behind.

The panel-opacity slider used to re-polish the whole QApplication on every notch
(~92ms measured) and pages that bake c()/canvas() into inline styles never
followed it. These tests pin the two properties of the fix without constructing
the real MainWindow (whose pages poll the backend and start timers):

1. a preview styles the *current page*, not the app, and leaves the app-level
   stylesheet alone so dialogs keep their committed palette;
2. the switch-page helper applies the same QSS to the newly visible page.
"""

import pytest
from PySide6.QtGui import QImage, QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QStackedWidget, QVBoxLayout, QWidget,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def fake_window(qapp):
    """The minimum `preview_wallpaper` looks for: a WallpaperHost central widget
    plus a `stack` attribute."""
    from lmloader.gui.wallpaper import WallpaperHost
    from lmloader.gui.styles import apply_theme

    apply_theme(qapp, "light")
    win = QMainWindow()
    host = WallpaperHost()
    layout = QVBoxLayout(host)
    stack = QStackedWidget()
    stack.addWidget(QWidget())
    stack.addWidget(QWidget())
    layout.addWidget(stack)
    win.setCentralWidget(host)
    win.stack = stack
    win.show()
    qapp.processEvents()
    yield win
    win.close()


@pytest.fixture()
def picture(tmp_path):
    img = QImage(320, 200, QImage.Format_RGB32)
    p = QPainter(img)
    grad = QLinearGradient(0, 0, 320, 200)
    grad.setColorAt(0, QColor("#1b2a4a"))
    grad.setColorAt(1, QColor("#e8d7b8"))
    p.fillRect(img.rect(), grad)
    p.end()
    path = tmp_path / "wall.png"
    img.save(str(path))
    return str(path)


def test_preview_styles_only_the_current_page(qapp, fake_window, picture):
    from lmloader.gui.wallpaper import preview_wallpaper

    before = qapp.styleSheet()
    preview_wallpaper(picture, True, 100, 50)
    qapp.processEvents()

    assert qapp.styleSheet() == before, "预览不应重抛光整个应用"
    assert fake_window.stack.currentWidget().styleSheet(), "当前页必须拿到预览 QSS"
    other = fake_window.stack.widget(1)
    assert other.styleSheet() == "", "未显示的页面不该被顺带抛光"
    assert fake_window._preview_qss == fake_window.stack.currentWidget().styleSheet()


def test_switch_page_helper_reapplies_preview_qss(fake_window):
    """Real MainWindow method, exercised on a stub (no window construction)."""
    from lmloader.gui.window import MainWindow

    fake_window._preview_qss = "QWidget { color: red; }"
    fake_window.stack.setCurrentIndex(1)

    MainWindow._apply_preview_to_current(fake_window)
    assert fake_window.stack.currentWidget().styleSheet() == "QWidget { color: red; }"
