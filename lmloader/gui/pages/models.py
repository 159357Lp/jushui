"""Model management page — LM Studio-style aligned card list.

Vision encoders (mmproj / CLIP) are hidden from the list; their load/unload
is controlled through the eye button on the paired text model.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``pages/models_geometry.py``       列宽表 + 响应式排版模式 + _ElidedLabel
  * ``pages/models_card.py``           一行卡片怎么摆（ModelsCardMixin）
  * ``pages/models_actions.py``        加载/卸载/视觉/配置/删除（ModelsActionMixin）
  * ``pages/models_pick.py``           目录挑选登记 + ExtraRootsDialog（ModelsPickMixin）
  * ``pages/models_config_dialog.py``  每模型运行参数对话框
留在本模块的是页面骨架（__init__/_init_ui/列表填充/搜索过滤）和**已加载集合的轮询**：
``_poll_loaded`` / ``_refresh`` / ``on_navigate`` / ``on_leave`` /
``POLL_INTERVAL_MS`` 有测试和变异台按源码文本切这个文件来找它们，搬走等于拆判据的锚。
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QListView, QLineEdit,
)
from PySide6.QtCore import Qt, QTimer

from lmloader.gui.api_client import LMLoaderAPI, run_in_thread
from lmloader.gui.i18n import tr
from lmloader.gui.pages.models_actions import ModelsActionMixin
from lmloader.gui.pages.models_card import ModelsCardMixin
from lmloader.gui.pages.models_config_dialog import ModelConfigDialog  # noqa: F401
from lmloader.gui.pages.models_geometry import (  # noqa: F401
    COL_SPACING,
    COL_WIDTHS,
    LAYOUT_MODES,
    MODE_WIDTH_OVERRIDES,
    _ElidedLabel,
    column_width,
    pick_layout_mode,
    row_min_width,
)
from lmloader.gui.pages.models_pick import ExtraRootsDialog, ModelsPickMixin  # noqa: F401

# How often the model page re-reads the loaded-model set. Short enough that a
# dead engine's badge disappears promptly, long enough to stay cheap (one GET).
POLL_INTERVAL_MS = 3000


def _extract_author(model: dict) -> str:
    meta = model.get("metadata") or {}
    author = meta.get("general.author")
    if author:
        return str(author)
    p = model.get("path", "").replace("\\", "/")
    parts = p.split("/")
    try:
        idx = parts.index("models")
        if idx + 1 < len(parts) - 1:
            return parts[idx + 1]
    except ValueError:
        pass
    return ""


class ModelsPage(ModelsCardMixin, ModelsActionMixin, ModelsPickMixin, QWidget):
    def __init__(self, api: LMLoaderAPI):
        super().__init__()
        self.api = api
        self._threads: list = []
        self._models: list[dict] = []
        self._loaded_names: set[str] = set()
        self._loaded_info: dict = {}
        self._refreshing = False
        self._refresh_thread = None
        self._relayout_timer = QTimer(self)
        self._relayout_timer.setSingleShot(True)
        self._relayout_timer.timeout.connect(self._relayout)
        self._init_ui()
        # Poll the loaded-model set so an engine that dies outside this process
        # (taskkill, crash, or the kill-on-close job object taking it down when
        # the window closes) cannot leave a stale "已加载" badge on screen. The
        # backend already reaps dead engines in /api/models/loaded; without this
        # poll the cards keep whatever snapshot they got when the page was last
        # opened. Mirrors the pattern already used by the logs page.
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_loaded)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Debounced responsive re-layout (hide secondary columns when narrow).
        self._relayout_timer.start(150)

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel(tr("models.title"))
        title.setObjectName("title")
        header.addWidget(title)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("搜索模型名称…")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.setMaximumWidth(260)
        self.search_box.textChanged.connect(self._apply_filter)
        header.addWidget(self.search_box)

        header.addStretch()

        self.pick_btn = QPushButton(tr("models.pick_paths"))
        self.pick_btn.setToolTip(tr("models.pick_paths_tip"))
        self.pick_btn.clicked.connect(self._pick_paths)
        # One button, two very different costs: choosing a folder registers and
        # remembers a whole library, while a single file is a one-off. The native
        # Windows folder picker can't mix the two in one dialog, so the file is
        # reached through the context menu instead.
        self.pick_btn.setContextMenuPolicy(Qt.CustomContextMenu)
        self.pick_btn.customContextMenuRequested.connect(self._show_paths_menu)
        header.addWidget(self.pick_btn)

        self.scan_btn = QPushButton(tr("models.scan_files"))
        self.scan_btn.clicked.connect(self._scan)
        header.addWidget(self.scan_btn)

        self.refresh_btn = QPushButton(tr("models.refresh"))
        self.refresh_btn.clicked.connect(self._refresh)
        header.addWidget(self.refresh_btn)

        layout.addLayout(header)

        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.NoSelection)
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setSpacing(6)
        self.list.setResizeMode(QListView.Adjust)
        # The row is laid out to fit (see pick_layout_mode), so a horizontal
        # scrollbar would only ever appear for the few px QListWidget adds on
        # top of the item's own size hint — and when it did, it pushed 删除
        # out of sight. Keep it off: the responsive modes are the mechanism
        # for coping with narrow windows.
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setStyleSheet(
            "QListWidget { background: transparent; border: none; }"
            "QListWidget::item { background: transparent; }"
        )
        layout.addWidget(self.list, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("subtitle")
        layout.addWidget(self.status_label)

    def on_navigate(self):
        self._refresh()
        self._poll_timer.start(POLL_INTERVAL_MS)

    def on_leave(self) -> None:
        """Stop polling when navigating away so a hidden page issues no requests."""
        self._poll_timer.stop()

    # ---------------------------------------------------------------- polling

    def _poll_loaded(self) -> None:
        """Refresh only the loaded-model set, and only rebuild the cards when
        that set actually changed.

        A full ``_refresh()`` on every tick would rebuild all 8 cards several
        times a minute, which resets scroll position and makes the buttons
        flicker. Fetching just the loaded set is one cheap request and keeps the
        displayed state honest.

        A failed request returns ``None`` rather than ``[]``. That distinction is
        the whole point: ``[]`` means "the backend says nothing is loaded" and
        legitimately clears every badge, while ``None`` means "we could not ask"
        and must leave the display untouched. Using the list-returning variant
        here would conflate the two and blank the page on any timeout.
        """
        if self._refreshing:
            return
        self._refreshing = True

        def on_result(loaded):
            self._refreshing = False
            self._refresh_thread = None
            if loaded is None:
                # Query failed: keep whatever is on screen.
                return
            names = {item["model"]["name"] for item in loaded}
            info = {item["model"]["name"]: item for item in loaded}
            if names == self._loaded_names:
                # Same set, but the detail dict may have new live metrics.
                self._loaded_info = info
                return
            self._loaded_names = names
            self._loaded_info = info
            self._populate_list()
            self._update_status_counts()

        def on_error(_err):
            # A transient network blip must NOT be interpreted as "nothing is
            # loaded" — leaving the badges as they were is the safe direction.
            self._refreshing = False
            self._refresh_thread = None

        self._refresh_thread = run_in_thread(
            self.api.fetch_loaded_models_or_none, on_result, on_error
        )

    def _update_status_counts(self) -> None:
        count = len([m for m in self._models if not m.get("is_vision")])
        self.status_label.setText(
            tr("models.found").format(count=count, loaded=len(self._loaded_names))
        )

    def _refresh(self):
        if self._refreshing:
            return
        self._refreshing = True
        self.status_label.setText(tr("models.loading"))
        self.refresh_btn.setEnabled(False)

        def fetch():
            models = self.api.list_models()
            loaded = self.api.get_loaded_models()
            return models, loaded

        def on_result(result):
            models, loaded = result
            self._refreshing = False
            self._models = models
            self._loaded_names = {item["model"]["name"] for item in loaded}
            self._loaded_info = {item["model"]["name"]: item for item in loaded}
            self._populate_list()
            self._update_status_counts()
            self.refresh_btn.setEnabled(True)

        def on_error(err):
            self._refreshing = False
            self.status_label.setText(tr("models.error_prefix").format(err=err))
            self.refresh_btn.setEnabled(True)

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    # ---------------------------------------------------------------- cards

    def _relayout(self):
        if self._models:
            self._populate_list()

    def _populate_list(self):
        # Responsive layout: the densest column set whose minimum width still
        # fits the viewport. Derived from COL_WIDTHS, not a magic number.
        mode = pick_layout_mode(self.list.viewport().width())
        self.list.clear()
        for model in self._models:
            if model.get("is_vision"):
                # Vision encoders are managed through the eye button on the
                # paired text model — they are not shown as standalone rows.
                continue
            card = self._build_card(model, self._loaded_info, mode)
            item = QListWidgetItem()
            item.setSizeHint(card.sizeHint())
            item.setData(Qt.UserRole, model["name"])
            self.list.addItem(item)
            self.list.setItemWidget(item, card)
        self._apply_filter()

    def _apply_filter(self):
        """Hide rows whose name does not contain the search text (case-insensitive)."""
        needle = self.search_box.text().strip().lower()
        shown = 0
        for i in range(self.list.count()):
            it = self.list.item(i)
            name = (it.data(Qt.UserRole) or "").lower()
            hit = needle in name
            it.setHidden(not hit)
            shown += hit
        self.status_label.setText(f"匹配 {shown} / {self.list.count()} 个模型")
