"""Local Server page — LM Studio style: server status, loaded models,
OpenAI-compatible endpoints, and a terminal-style runtime log.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``pages/logs_shared.py``  端点表与配色助手（模块级函数）
  * ``pages/logs_server.py``  服务面板与模型行（LogsServerMixin）
  * ``pages/logs_stream.py``  事件轮询、格式化与工具栏（LogsStreamMixin）
留在本模块的是页面骨架（``__init__`` / ``_init_ui`` / ``_terminal_style``）、
导航与主题钩子（``on_navigate`` / ``on_leave`` / ``retheme``）。``_primary_path``
和 ``_endpoints_for`` 原样 re-export —— tests/test_pinned_decision_model.py 按
``pages.logs._primary_path`` 取用。
"""

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QGroupBox, QPlainTextEdit,
)

from lmloader.gui.api_client import LMLoaderAPI
from lmloader.gui.i18n import tr
from lmloader.gui.pages.logs_server import LogsServerMixin
from lmloader.gui.pages.logs_shared import (  # noqa: F401  (旧 import 路径)
    _CHAT_ENDPOINTS, _DECISION_ENDPOINTS, _endpoints_for, _level_style,
    _primary_path, _fmt_gb, _source_color,
)
from lmloader.gui.pages.logs_stream import LogsStreamMixin
from lmloader.gui.styles import c


class LogsPage(LogsServerMixin, LogsStreamMixin, QWidget):
    def __init__(self, api: LMLoaderAPI):
        super().__init__()
        self.api = api
        self._threads: list = []
        self._last_id = 0
        self._paused = False
        self._event_count = 0
        self._refreshing = False
        self._refresh_thread = None
        self._loaded_signature = None
        self._init_ui()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_server)

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        title = QLabel(tr("logs.title"))
        title.setObjectName("title")
        layout.addWidget(title)

        # ---- server panel (LM Studio Local Server style) ------------------
        self.server_group = QGroupBox(tr("logs.server_panel"))
        sv = QVBoxLayout(self.server_group)
        sv.setContentsMargins(12, 14, 12, 12)
        sv.setSpacing(8)

        # status line
        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {c('dim')}; font-size: 16px;")
        status_row.addWidget(self.status_dot)
        self.status_label = QLabel(tr("logs.server_stopped"))
        self.status_label.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {c('muted')};")
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        self.refresh_btn = QPushButton(tr("logs.refresh"))
        self.refresh_btn.clicked.connect(self._refresh_server)
        status_row.addWidget(self.refresh_btn)
        sv.addLayout(status_row)

        # loaded models list
        self.loaded_box = QVBoxLayout()
        self.loaded_box.setSpacing(4)
        self.loaded_container = QWidget()
        self.loaded_container.setLayout(self.loaded_box)
        sv.addWidget(self.loaded_container)

        # endpoints
        ep_label = QLabel(tr("logs.endpoints_title"))
        ep_label.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
        sv.addWidget(ep_label)
        self.ep_box = QVBoxLayout()
        self.ep_box.setSpacing(2)
        self.ep_container = QWidget()
        self.ep_container.setLayout(self.ep_box)
        sv.addWidget(self.ep_container)

        layout.addWidget(self.server_group)

        # ---- terminal-style log panel -------------------------------------
        log_group = QGroupBox(tr("logs.log_panel"))
        lg = QVBoxLayout(log_group)
        lg.setContentsMargins(12, 14, 12, 12)
        lg.setSpacing(8)

        toolbar = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.addItem(tr("logs.filter_all"), "all")
        self.filter_combo.addItem(tr("logs.level_info"), "info")
        self.filter_combo.addItem(tr("logs.level_warning"), "warning")
        self.filter_combo.addItem(tr("logs.level_error"), "error")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        toolbar.addWidget(self.filter_combo)
        toolbar.addStretch()
        self.pause_btn = QPushButton(tr("logs.pause"))
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        toolbar.addWidget(self.pause_btn)
        self.copy_all_btn = QPushButton(tr("logs.copy_all"))
        self.copy_all_btn.clicked.connect(self._copy_all)
        toolbar.addWidget(self.copy_all_btn)
        self.clear_btn = QPushButton(tr("logs.clear"))
        self.clear_btn.setObjectName("danger")
        self.clear_btn.clicked.connect(self._clear)
        toolbar.addWidget(self.clear_btn)
        lg.addLayout(toolbar)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setFont(QFont("Consolas", 10))
        self.log_view.setStyleSheet(self._terminal_style())
        lg.addWidget(self.log_view, 1)

        self.count_label = QLabel("")
        self.count_label.setObjectName("subtitle")
        lg.addWidget(self.count_label)

        layout.addWidget(log_group, 1)

    @staticmethod
    def _terminal_style() -> str:
        return (
            f"QPlainTextEdit {{ background-color: {c('log_bg')}; color: {c('log_fg')};"
            f" border: 1px solid {c('border')}; border-radius: 10px;"
            " font-family: Consolas, 'Courier New', monospace; }"
        )

    # ---------------------------------------------------------------- server

    def on_navigate(self):
        self._timer.start(2000)
        self._refresh_server()

    def on_leave(self):
        self._timer.stop()

    def retheme_preview(self):
        """Wallpaper-slider preview: re-colour only, never clear the log tail."""
        self.log_view.setStyleSheet(self._terminal_style())

    def retheme(self):
        """Rebuild server panel + log rows after a theme switch."""
        self.log_view.setStyleSheet(self._terminal_style())
        self.log_view.clear()
        self._last_id = 0
        self._event_count = 0
        self._loaded_signature = None
        if self._timer.isActive():
            self._refresh_server()
