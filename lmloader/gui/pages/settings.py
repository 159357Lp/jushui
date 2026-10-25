"""Settings page — configure engine paths, ports, defaults.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``pages/settings_engine.py``  引擎槽 + 版本表 + 可播放引擎登记（SettingsEngineMixin）
  * ``pages/settings_config.py``  服务/外观/路径/下载 + config.yaml 读写（SettingsConfigMixin）
留在本模块的是页面骨架（``__init__`` / ``_init_ui`` / ``on_navigate``）、
``theme_changed`` 信号，以及 ``_get_config_path`` —— 这个名字和它的唯一调用者必须同
模块（tests/test_theme_entry.py 按 ``pages.settings._get_config_path`` 打桩），搬走就
等于把判据的锚拔了。
"""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
)

from lmloader.gui.api_client import LMLoaderAPI
from lmloader.gui.i18n import tr
from lmloader.gui.pages.settings_config import SettingsConfigMixin
from lmloader.gui.pages.settings_engine import SettingsEngineMixin


def _get_config_path() -> Path:  # FIXED: G4
    for candidate in [
        Path("config.yaml"),
        Path.home() / ".lmloader" / "config.yaml",
    ]:
        if candidate.exists():
            return candidate
    return Path("config.yaml")


class SettingsPage(SettingsEngineMixin, SettingsConfigMixin, QWidget):
    theme_changed = Signal(str)

    def __init__(self, api: LMLoaderAPI):
        super().__init__()
        self.api = api
        self._config_path = _get_config_path()  # FIXED: G4
        self._threads: list = []
        self._download_save_pending = False
        self._custom_actions: dict[str, tuple] = {}
        self._custom_targets: dict[str, dict] = {}
        self._init_ui()
        self._load_settings()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)
        # 壁纸分页纪律：设置页是表单密集型页，强制实底、不让山水壁纸透到输入框。
        self.setProperty("solidPanel", True)

        title = QLabel(tr("settings.title"))
        title.setObjectName("title")
        layout.addWidget(title)

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 0, 0)
        scroll_layout.setSpacing(14)

        # ① 引擎二选一：标准 + 三进制两张等宽等高卡。可播放引擎内容最多，
        #    单独占整行（见 ⑦），避免塞进 1/3 列被挤成超高的瘦卡。
        engines = QHBoxLayout()
        engines.setSpacing(12)
        engines.addWidget(self._build_engine_group(tr("settings.primary_engine"), "primary"), 1)
        engines.addWidget(self._build_engine_group(tr("settings.ternary_engine"), "ternary"), 1)
        scroll_layout.addLayout(engines)

        # ② 引擎版本：全宽表格，路径列自动省略、操作列自适应宽度。
        scroll_layout.addWidget(self._build_version_group())

        # ③④ 服务 + 外观 并排（等高）。
        row2 = QHBoxLayout()
        row2.setSpacing(12)
        row2.addWidget(self._build_server_group(), 1)
        row2.addWidget(self._build_appearance_group(), 1)
        scroll_layout.addLayout(row2)

        # ⑤⑥ 路径 + 下载 并排（等高）。
        row3 = QHBoxLayout()
        row3.setSpacing(12)
        row3.addWidget(self._build_paths_group(), 1)
        row3.addWidget(self._build_download_group(), 1)
        scroll_layout.addLayout(row3)

        # ⑦ 可播放引擎：内容多，独占整行、内部两栏排布。
        scroll_layout.addWidget(self._build_pluggable_group())

        scroll_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)

        btn_bar = QHBoxLayout()
        btn_bar.addStretch()
        save_btn = QPushButton(tr("settings.save"))
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._save_settings)
        btn_bar.addWidget(save_btn)
        reset_btn = QPushButton(tr("settings.reset"))
        reset_btn.clicked.connect(self._load_settings)
        btn_bar.addWidget(reset_btn)
        layout.addLayout(btn_bar)

    def on_navigate(self):
        self._load_engine_status("primary")
        self._load_engine_status("ternary")
        self._load_download_config()
        self._refresh_engines()

