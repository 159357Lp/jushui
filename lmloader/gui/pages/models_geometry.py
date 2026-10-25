"""Column widths and the responsive layout modes of the model card list.

从 pages/models.py 拆出。这张表是行宽的唯一出处：行一旦超过列表视口，Qt 就长出
横向滚动条，把「删除」挤出可见区（这个回归已经上线过一次），所以宽度声明集中在这
里，模式（full/compact/minimal）由它推导，不再用猜出来的阈值。
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QLabel, QSizePolicy

# --------------------------------------------------------------- row geometry
#
# The row must never need more width than the list viewport: when it does, Qt
# grows a horizontal scrollbar and the 删除 button slides out of sight (that
# regression shipped once already). So the widths are declared here, in one
# table, and the layout modes below are DERIVED from it — an earlier version
# used a hard-coded 1120px threshold that was wrong on both sides and silently
# overflowed at the default window size.
#
# The name column is deliberately absent: it is the elastic one. It takes
# whatever the fixed columns leave over and elides, so it never forces the row
# wider than the viewport.

COL_SPACING = 7
COL_MARGIN = 22          # layout left (12) + right (10)

COL_WIDTHS = {
    "copy":    32,
    "cfg":     64,
    "quant":   88,
    "params":  64,
    "arch":    84,
    "fmt":     44,
    "size":    62,
    "badge":   62,
    "engine":  76,
    "eye":     34,
    "gear":    32,
    "load":    62,
    "delete":  58,
}

# Columns that get a wider share when a sparser mode frees up room, so the
# visible ones stay readable instead of collapsing to 8-character stubs.
# mode id -> {column: width}. Kept empty: the base widths already clear the
# 976px compact threshold, and widening here pushed compact past it.
MODE_WIDTH_OVERRIDES = {}

# Densest first. "hidden" lists the optional columns a mode drops; "name_min"
# is the floor the elastic name column may shrink to in that mode.
#
# The name_min values are tuned so each mode's threshold lands between real
# viewports rather than on top of one: compact must fit 976px (a 1200px window
# with the rail expanded — the app's default and most common case) or the row
# would drop straight to minimal and lose params/arch/format there.
LAYOUT_MODES = (
    {"id": "full",    "hidden": (),                                    "name_min": 168},
    {"id": "compact", "hidden": ("fmt",),                              "name_min": 144},
    # name_min 100 leaves headroom for the narrowest supported layout: a 1000px
    # window with the rail expanded leaves a ~774px viewport, and QListWidget's
    # frame plus item spacing eat a few px more than the arithmetic assumes.
    {"id": "minimal", "hidden": ("fmt", "params", "arch"),             "name_min": 100},
)


def column_width(column: str, mode: dict) -> int:
    return MODE_WIDTH_OVERRIDES.get(mode["id"], {}).get(column, COL_WIDTHS[column])


def row_min_width(mode: dict) -> int:
    """Width the row needs when every column is at its declared width.

    Layout spacing is charged per gap, and the row has one gap more than it has
    fixed columns (the gaps that flank the elastic name and the stretch). This
    is a *predictive* figure used only to choose a mode — `_build_card` is the
    source of truth and the test suite asserts the two agree.
    """
    hidden = set(mode["hidden"])
    fixed_cols = [name for name in COL_WIDTHS if name not in hidden]
    fixed = sum(column_width(name, mode) for name in fixed_cols)
    gaps = len(fixed_cols) + 1
    return COL_MARGIN + fixed + COL_SPACING * gaps + mode["name_min"]


def pick_layout_mode(viewport_width: int) -> dict:
    """Densest mode whose predicted minimum width still fits the viewport.

    Derived from COL_WIDTHS rather than a guessed constant, so adding or
    widening a column can never silently reintroduce the overflow that pushed
    删除 off-screen at the default 1200px window.
    """
    for mode in LAYOUT_MODES:
        if row_min_width(mode) <= viewport_width:
            return mode
    return LAYOUT_MODES[-1]


class _ElidedLabel(QLabel):
    """A label that shows as much of its text as it has room for.

    Qt's QLabel does not elide — it either clips mid-glyph or, worse, reports
    its full text width and stretches the whole row. Horizontal
    ``QSizePolicy.Ignored`` makes the layout treat the width as free, and the
    resizeEvent re-elides against the real width.
    """

    def __init__(self, text: str = "", min_width: int = 120, parent=None):
        super().__init__(parent)
        self._full = text
        self.setMinimumWidth(min_width)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setToolTip(text)
        self._apply()

    def setText(self, text: str):  # noqa: N802 - Qt naming
        self._full = text
        self.setToolTip(text)
        self._apply()

    def full_text(self) -> str:
        return self._full

    def _apply(self):
        width = max(self.minimumWidth(), self.width() or self.minimumWidth())
        metrics = QFontMetrics(self.font())
        super().setText(metrics.elidedText(self._full, Qt.ElideRight, width))

    def resizeEvent(self, event):  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._apply()
