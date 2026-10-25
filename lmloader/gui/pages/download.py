"""Download center page — HuggingFace search and download.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``pages/download_workers.py``  四个 QObject worker（HF 搜索 / 文件树 / Ollama / pull 流）
  * ``pages/download_hf.py``       HF 结果表与展开（DownloadHFMixin）
  * ``pages/download_ollama.py``   Ollama 库浏览与 pull（DownloadOllamaMixin）
  * ``pages/download_tasks.py``    任务行、进度、停止/清理（DownloadTasksMixin）
留在本模块的是页面骨架（``__init__`` / ``_init_ui`` / ``on_navigate``）和
``_fmt_file_size`` —— 后者被 HF 与 Ollama 两张表共用，放进任何一边都会让另一边
跨 mixin 摸函数。``_DownloadWorker`` 在这里 re-export：tests/test_download_tasks.py
按 ``pages.download._DownloadWorker`` 导入。
"""

from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton,
    QLabel, QFrame, QTabWidget,
)

from lmloader.gui.i18n import tr
from lmloader.gui.pages.download_hf import DownloadHFMixin
from lmloader.gui.pages.download_ollama import DownloadOllamaMixin
from lmloader.gui.pages.download_tasks import DownloadTasksMixin
from lmloader.gui.pages.download_workers import _DownloadWorker  # re-export
from lmloader.gui.styles import c


class DownloadPage(DownloadHFMixin, DownloadOllamaMixin,
                   DownloadTasksMixin, QWidget):
    def __init__(self, api):
        super().__init__()
        self.api = api
        self._threads: list[QThread] = []
        self._dl_widgets: dict = {}
        # worker -> reached a terminal state (completed / failed / cancelled).
        # Kept apart from worker.stopped, which only means "user pressed Stop".
        self._finished_workers: dict = {}
        self._hf_mirror = "https://hf-mirror.com"
        self._search_seq = 0
        self._search_results: list = []
        # row -> {"repo": id, "file": path | None}  (None = repo-level fallback)
        self._row_repos: dict[int, dict] = {}
        # Single source of truth for the Ollama table; rows are always
        # re-derived from it (see _render_ollama_rows).
        self._ollama_models_cache: list[dict] = []
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        title = QLabel(tr("download.title"))
        title.setObjectName("title")
        layout.addWidget(title)

        # ---- manual-fetch card: HF repo search + Ollama pull ------------
        card = QFrame()
        card.setObjectName("card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(10)

        card_title = QLabel(tr("download.manual_title"))
        card_title.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {c('title')};")
        card_layout.addWidget(card_title)

        def _field_row(label_text: str, placeholder: str, *buttons) -> QHBoxLayout:
            row = QHBoxLayout()
            row.setSpacing(8)
            label = QLabel(label_text)
            label.setFixedWidth(104)
            label.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
            row.addWidget(label)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            row.addWidget(edit, 1)
            for btn in buttons:
                row.addWidget(btn)
            return row, edit

        search_btn = QPushButton(tr("download.search"))
        search_btn.setObjectName("primary")
        search_btn.clicked.connect(self._search)

        direct_btn = QPushButton(tr("download.direct_download"))
        direct_btn.clicked.connect(self._direct_download)

        # ---- HuggingFace repo row ---------------------------------------
        search_row, self.search_input = _field_row(
            tr("download.hf_label"), tr("download.search_placeholder"),
            search_btn, direct_btn,
        )
        card_layout.addLayout(search_row)

        # ---- Ollama registry row ----------------------------------------
        ollama_btn = QPushButton(tr("download.ollama_pull"))
        ollama_btn.setObjectName("primary")
        ollama_btn.clicked.connect(self._ollama_pull_builtin)

        ollama_cli_btn = QPushButton(tr("download.ollama_cli"))
        ollama_cli_btn.setToolTip(tr("download.ollama_cli_tip"))
        ollama_cli_btn.clicked.connect(self._ollama_pull_cli)

        ollama_browse_btn = QPushButton(tr("download.ollama_browse"))
        ollama_browse_btn.setToolTip(tr("download.ollama_browse_tip"))
        ollama_browse_btn.clicked.connect(self._ollama_search)

        ollama_row, self.ollama_input = _field_row(
            tr("download.ollama_label"), tr("download.ollama_placeholder"),
            ollama_browse_btn, ollama_btn, ollama_cli_btn,
        )
        card_layout.addLayout(ollama_row)

        layout.addWidget(card)

        # Two result tables behind a switcher: HuggingFace repos and the
        # Ollama library are different shapes (repo/author vs tags/context),
        # so they get separate column layouts instead of one overloaded grid.
        self.tabs = QTabWidget()
        self.tabs.setObjectName("tabs")

        hf_tab = QWidget()
        hf_lay = QVBoxLayout(hf_tab)
        hf_lay.setContentsMargins(0, 8, 0, 0)
        hf_lay.addWidget(self._build_hf_table())
        self.tabs.addTab(hf_tab, "HuggingFace")

        ollama_tab = QWidget()
        ollama_lay = QVBoxLayout(ollama_tab)
        ollama_lay.setContentsMargins(0, 8, 0, 0)
        ollama_lay.addWidget(self._build_ollama_table())
        self.tabs.addTab(ollama_tab, "Ollama")

        layout.addWidget(self.tabs, 1)

        self.progress_area = QVBoxLayout()
        layout.addLayout(self.progress_area)

        # Bulk housekeeping: individual rows clear themselves, this clears
        # every finished row at once.
        self.clear_btn = QPushButton(tr("download.clear_all_done"))
        self.clear_btn.setToolTip(tr("download.clear_all_done_tip"))
        self.clear_btn.clicked.connect(self.clear_finished_tasks)
        self.clear_btn_row = QHBoxLayout()
        self.clear_btn_row.setContentsMargins(0, 0, 0, 0)
        self.clear_btn_row.addStretch(1)
        self.clear_btn_row.addWidget(self.clear_btn, 0)
        layout.addLayout(self.clear_btn_row)

        self.status_label = QLabel(tr("download.status_default"))
        self.status_label.setObjectName("subtitle")
        layout.addWidget(self.status_label)

    def _fmt_file_size(self, size_bytes: int) -> str:
        if size_bytes >= 1024**3:
            return f"{size_bytes / 1024**3:.2f} GB"
        return f"{size_bytes / 1024**2:.0f} MB"

    def on_navigate(self):
        pass
