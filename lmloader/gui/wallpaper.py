"""背景图层：把主题源图画在整个窗口的最底下。

为什么不用 QSS 的 ``background-image``：它按图片原始尺寸绘制、**不随控件缩放**，
窗口一 resize 就会被裁切或平铺。这里改成在控件的 ``paintEvent`` 里
``drawPixmap``，按当前尺寸做 cover 缩放，缩放结果按 (源图, 尺寸) 缓存。

解码结果也缓存（见 :func:`source_image`）：拖窗口时每一帧都要一张新尺寸的
位图，如果每帧都 ``QImage(source)``，4K 照片一次解码 ~65ms，整段拖拽就掉到
15fps，看起来就是"图片没跟着窗口实时缩放"。缓存后单帧只剩一次平滑缩放
（1~3ms），帧率由绘制而不是解码决定。

透明度也不走色值：Qt 把 8 位十六进制读成 ``#AARRGGBB``（见 styles.tint 的注释），
所以浓度用 ``QPainter.setOpacity`` 表达，面板半透明用 ``rgba()`` 函数式写法。
"""

import os

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

from lmloader.gui import styles, ui_config

_CACHE_LIMIT = 6
_cache: dict[tuple[str, int, int, float], QPixmap] = {}
# 解码缓存：键是 (路径, mtime_ns, 大小)，源图换文件/被覆盖都会自然失效。
_SOURCE_LIMIT = 2
_SOURCE_MAX_EDGE = 4096
_source_cache: dict[tuple[str, int, int], QImage] = {}
_MEAN_LIMIT = 8
_mean_cache: dict[str, str | None] = {}


def average_colour(source: str) -> str | None:
    """The picture's own average pixel as #RRGGBB, or None if it can't be read.

    Decoded at 32×32 through ``QImageReader.setScaledSize`` so the whole
    multi-megabyte file never lands in memory just to answer "is this painting
    light or dark", and the answer is cached per path: every slider notch asks.
    """
    if source in _mean_cache:
        return _mean_cache[source]

    colour = None
    reader = QImageReader(source)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid():
        reader.setScaledSize(QSize(32, 32))
        image = reader.read()
        if not image.isNull():
            image = image.convertToFormat(QImage.Format_RGB32)
            total = [0, 0, 0]
            for y in range(image.height()):
                for x in range(image.width()):
                    p = image.pixelColor(x, y)
                    total[0] += p.red()
                    total[1] += p.green()
                    total[2] += p.blue()
            count = image.width() * image.height()
            colour = "#{:02X}{:02X}{:02X}".format(*(round(v / count) for v in total))
    if len(_mean_cache) >= _MEAN_LIMIT:
        _mean_cache.pop(next(iter(_mean_cache)), None)
    _mean_cache[source] = colour
    return colour


def source_image(source: str) -> QImage:
    """The picture decoded once and kept in memory, keyed on (path, mtime, size).

    A resize storm asks for a new size on every frame; without this cache each
    frame paid a full decode of the original photo (~65ms for 4K JPEG), which
    throttled live resizing to ~15fps and made the background look frozen. The
    returned image is never mutated by callers — ``scaled()`` copies.
    """
    try:
        stat = os.stat(source)
    except OSError:
        return QImage()
    key = (source, stat.st_mtime_ns, stat.st_size)
    cached = _source_cache.get(key)
    if cached is not None:
        return cached
    image = QImage(source)
    if image.isNull():
        return image
    if max(image.width(), image.height()) > _SOURCE_MAX_EDGE:
        # 4K 位图就 31.6MB，再大的源图只会白吃内存——宿主永远画不满屏幕。
        image = image.scaled(_SOURCE_MAX_EDGE, _SOURCE_MAX_EDGE,
                             Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    # 同一张图换了内容（mtime 变了）时把旧键丢掉，别让两张图一起占内存。
    for stale in [k for k in _source_cache if k[0] == source]:
        _source_cache.pop(stale, None)
    while len(_source_cache) >= _SOURCE_LIMIT:
        _source_cache.pop(next(iter(_source_cache)), None)
    _source_cache[key] = image
    return image


def cover_pixmap(source: str, size: QSize, dpr: float = 1.0) -> QPixmap:
    """`source` scaled to *cover* `size`, cropped from the centre.

    Cached per size because a resize storm must not re-decode a multi-megabyte
    picture on every paint; the cache is keyed on the device-pixel target so a
    HiDPI screen gets a genuinely sharp bitmap instead of an upscaled one.
    """
    target = QSize(max(1, round(size.width() * dpr)), max(1, round(size.height() * dpr)))
    key = (source, target.width(), target.height(), dpr)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    image = source_image(source)
    if image.isNull():
        return QPixmap()
    scaled = image.scaled(target, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                          Qt.TransformationMode.SmoothTransformation)
    x = max(0, (scaled.width() - target.width()) // 2)
    y = max(0, (scaled.height() - target.height()) // 2)
    pixmap = QPixmap.fromImage(scaled.copy(x, y, target.width(), target.height()))
    pixmap.setDevicePixelRatio(dpr)
    if len(_cache) >= _CACHE_LIMIT:
        _cache.pop(next(iter(_cache)), None)
    _cache[key] = pixmap
    return pixmap


def clear_cache() -> None:
    _cache.clear()
    _source_cache.clear()


class WallpaperHost(QWidget):
    """Central widget: paints the picture, then lets the pages sit on top of it.

    Children only show it through their own ``rgba()`` fills, which is exactly
    what :func:`styles.with_panel_alpha` produces while a wallpaper is active.
    """

    def paintEvent(self, event):
        super().paintEvent(event)
        state = styles.wallpaper_state()
        if not state:
            return
        pixmap = cover_pixmap(state["source"], self.size(), self.devicePixelRatioF())
        if pixmap.isNull():
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(styles.hexify(styles.c("bg"))))
        painter.setOpacity(state["strength"])
        painter.drawPixmap(0, 0, pixmap)
        # Scrim: dim the picture before the translucent panels are painted on
        # top, so a bright photograph can't lift the effective background above
        # the surface colour the text tokens were balanced against. The picture's
        # surviving weight is strength * (1 - WALLPAPER_SCRIM) — see
        # styles.artwork_colour, which models the same composite for ink choice.
        painter.setOpacity(styles.WALLPAPER_SCRIM)
        painter.fillRect(self.rect(), QColor(styles.hexify(styles.c("bg"))))
        painter.end()


def preview_wallpaper(source: str, enabled: bool, strength: int, panel_alpha: int):
    """Repaint with these numbers right now; writes nothing to config.

    The sliders must answer while they are being dragged — waiting for 保存设置
    would leave the user guessing at every notch. The durable write stays in the
    commit handler so a preview that gets abandoned never lands on disk.
    """
    app = QApplication.instance()
    if app is None:
        return None
    state = None if (not enabled or not source) else {
        "enabled": True, "source": str(source),
        "strength": strength / 100, "panel_alpha": panel_alpha / 100}
    base, overrides = ui_config.active_theme()
    previewed = []
    for widget in app.topLevelWidgets():
        # topLevelWidgets 里什么都有（对话框、行控件、隐藏的辅助窗口），
        # 只有主窗口才有 centralWidget，别对着普通 QWidget 找它。
        host = getattr(widget, "centralWidget", None)
        if callable(host) and isinstance(host(), WallpaperHost):
            # 只抛光"当前页"（~9ms），不是整个应用（~92ms）也不是整窗（~37ms）。
            # 拖动时用户只看得到当前页；翻页由 window 补应用同一份 QSS。
            stack = getattr(widget, "stack", None)
            target = widget
            if stack is not None and stack.currentWidget() is not None:
                target = stack.currentWidget()
            styles.apply_theme(app, base, overrides, wallpaper=state, target=target)
            try:
                widget._preview_qss = target.styleSheet()
            except Exception:  # noqa: BLE001 - preview must never break the drag
                widget._preview_qss = None
            # QSS 管不到的部件（页面根部 canvas()、聊天气泡、统计卡）由页面自己
            # 重算内联样式；没有这个钩子的页面纯靠 QSS，无需处理。
            hook = getattr(widget, "apply_wallpaper_preview", None)
            if callable(hook):
                hook()
            host().update()
            previewed.append(widget)
    if not previewed:
        # No main window (unit tests / scripts): keep the app-wide behaviour.
        styles.apply_theme(app, base, overrides, wallpaper=state)
    return state
