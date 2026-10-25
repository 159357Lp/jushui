"""Settings page — configure engine paths, ports, defaults."""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QSpinBox, QCheckBox, QPushButton, QLabel,
    QGroupBox, QFileDialog, QMessageBox, QComboBox, QScrollArea,
    QTableWidget, QTableWidgetItem, QHeaderView, QSizePolicy,
)
from PySide6.QtCore import Qt, Signal
import re
import yaml
from pathlib import Path

from lmloader.gui.api_client import LMLoaderAPI
from lmloader.gui.i18n import tr, set_language
from lmloader.gui.styles import c
from lmloader.gui.theme_picker import CustomThemeRow


def _get_config_path() -> Path:  # FIXED: G4
    for candidate in [
        Path("config.yaml"),
        Path.home() / ".lmloader" / "config.yaml",
    ]:
        if candidate.exists():
            return candidate
    return Path("config.yaml")


# The two built-in slots always own the first rows of the version table, so their
# widgets survive every rescan and the update/rollback code can keep addressing
# them by attribute name.
_SLOT_ROWS = (("primary", "settings.engine_row_primary"),
              ("ternary", "settings.engine_row_ternary"))

_VERSION_RE = re.compile(r"version:\s*([^\s(]+)")
_BUILD_RE = re.compile(r"build\s+(\d+)")
_COMMIT_RE = re.compile(r"commit\s+([0-9a-f]{7,})", re.IGNORECASE)


def _short_engine_version(ver: dict) -> str:
    """Collapse llama-server's --version dump into one readable line.

    The raw text carries the compiler and OS in the same sentence, so keeping
    it visible forced the version column to wrap. The table shows only the
    identity; the full dump stays in the label's tooltip.
    """
    raw = str((ver or {}).get("raw") or "unknown")
    version = _VERSION_RE.search(raw)
    build = (ver or {}).get("build")
    if build is None:
        found = _BUILD_RE.search(raw)
        build = int(found.group(1)) if found else None
    commit = _COMMIT_RE.search(raw)

    parts = []
    if version:
        parts.append(version.group(1))
    if build is not None:
        parts.append(f"b{int(build)}")
    if commit:
        parts.append(commit.group(1))
    if parts:
        return " · ".join(parts)
    return next((line.strip() for line in raw.splitlines() if line.strip()), "unknown")


class SettingsPage(QWidget):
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

    def _build_engine_group(self, title: str, slot: str) -> QGroupBox:
        group = QGroupBox(title)
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        form = QFormLayout(group)
        form.setSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        path_edit = QLineEdit()
        path_edit.setPlaceholderText(tr("settings.binary_placeholder"))
        browse_btn = QPushButton(tr("settings.browse"))
        browse_btn.clicked.connect(lambda: self._browse_file(path_edit))

        path_row = QHBoxLayout()
        path_row.addWidget(path_edit, 1)
        path_row.addWidget(browse_btn)
        path_label_key = (
            "settings.ternary_path" if slot == "ternary" else "settings.binary_path"
        )
        form.addRow(tr(path_label_key), path_row)
        setattr(self, f"{slot}_path", path_edit)

        flash_check = QCheckBox(tr("settings.enable_flash"))
        flash_check.setChecked(True)
        form.addRow("", flash_check)
        setattr(self, f"{slot}_flash", flash_check)

        cuda_lbl = QLabel("...")
        cuda_lbl.setObjectName("subtitle")
        cuda_lbl.setWordWrap(True)
        form.addRow(cuda_lbl)
        setattr(self, f"{slot}_cuda_lbl", cuda_lbl)

        # Per-slot startup timeout. Lives on the slot (not on defaults) because
        # that is where LifecycleManager._wait_for_health reads it.
        timeout_spin = QSpinBox()
        timeout_spin.setRange(10, 600)
        timeout_spin.setValue(120)
        timeout_spin.setSuffix("s")
        timeout_spin.setToolTip(tr("settings.startup_timeout_tip"))
        form.addRow(tr("settings.startup_timeout"), timeout_spin)
        setattr(self, f"{slot}_timeout", timeout_spin)

        return group

    def _build_pluggable_group(self) -> QGroupBox:
        """其他格式引擎：扫描目录 + 自定义注册。独占整行，内部两栏排布，
        避免塞进 1/3 列被挤成超高的瘦卡。"""
        group = QGroupBox(tr("settings.pluggable_engine"))
        vbox = QVBoxLayout(group)
        vbox.setSpacing(10)

        tip = QLabel(tr("settings.pluggable_tip"))
        tip.setObjectName("subtitle")
        tip.setWordWrap(True)
        vbox.addWidget(tip)

        cols = QHBoxLayout()
        cols.setSpacing(28)

        # 左栏：引擎扫描
        left = QFormLayout()
        left.setSpacing(8)
        left.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.scan_dirs_edit = QLineEdit()
        self.scan_dirs_edit.setPlaceholderText("D:/engines;D:/rwkv")
        self.save_dirs_btn = QPushButton(tr("settings.save_dirs"))
        self.save_dirs_btn.clicked.connect(self._save_scan_dirs)
        dirs_row = QHBoxLayout()
        dirs_row.addWidget(self.scan_dirs_edit, 1)
        dirs_row.addWidget(self.save_dirs_btn)
        left.addRow(tr("settings.engine_scan_dirs"), dirs_row)

        self.rescan_btn = QPushButton(tr("settings.rescan"))
        self.rescan_btn.clicked.connect(self._refresh_engines)
        rescan_row = QHBoxLayout()
        rescan_row.addWidget(self.rescan_btn)
        rescan_row.addStretch()
        left.addRow("", rescan_row)
        cols.addLayout(left, 1)

        # 右栏：自定义引擎注册
        right = QFormLayout()
        right.setSpacing(8)
        right.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.custom_name_edit = QLineEdit()
        self.custom_name_edit.setPlaceholderText(tr("settings.engine_name_ph"))
        right.addRow(tr("settings.engine_name"), self.custom_name_edit)

        self.custom_kind_combo = QComboBox()
        right.addRow(tr("settings.engine_type"), self.custom_kind_combo)

        self.custom_path_edit = QLineEdit()
        self.custom_path_edit.setPlaceholderText("D:/engines/rwkv-server.exe")
        browse_btn = QPushButton(tr("settings.browse"))
        browse_btn.clicked.connect(self._browse_custom_engine)
        path_row = QHBoxLayout()
        path_row.addWidget(self.custom_path_edit, 1)
        path_row.addWidget(browse_btn)
        right.addRow(tr("settings.engine_path"), path_row)

        self.add_engine_btn = QPushButton(tr("settings.add_engine"))
        self.add_engine_btn.setObjectName("primary")
        self.add_engine_btn.clicked.connect(self._add_custom_engine)
        add_row = QHBoxLayout()
        add_row.addWidget(self.add_engine_btn)
        add_row.addStretch()
        right.addRow("", add_row)
        cols.addLayout(right, 1)

        vbox.addLayout(cols)
        return group

    def _build_version_group(self) -> QGroupBox:
        """One row per engine: version, what it can run, and its update controls."""
        group = QGroupBox(tr("settings.section_versions"))
        vbox = QVBoxLayout(group)
        vbox.setSpacing(8)

        tip = QLabel(tr("settings.versions_tip"))
        tip.setObjectName("subtitle")
        tip.setWordWrap(True)
        vbox.addWidget(tip)

        table = QTableWidget(len(_SLOT_ROWS), 6)
        table.setHorizontalHeaderLabels([
            tr("settings.col_engine"), tr("settings.col_kind"), tr("settings.col_path"),
            tr("settings.engine_formats"), tr("settings.col_version"), tr("settings.col_action"),
        ])
        # 长路径列左省略（…前缀）避免把右侧「操作」列挤出可视区（横向滚动已禁用）。
        table.setTextElideMode(Qt.ElideLeft)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        # 路径与版本平分弹性宽度。只给版本列 ResizeToContents 会被挤到一百多
        # 像素，而路径列独占 Stretch 又会在短路径旁边留下半屏空白；两列同为
        # Stretch 时 Qt 把剩余宽度对半分，版本和更新标签都不用挤。
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        # 三个按钮横向排布，ResizeToContents 报的宽度比单元格实际可用宽度少
        # 约 13px（表格自己的内边距），按钮会被压掉 4px；给操作列固定一点余量。
        header.setSectionResizeMode(5, QHeaderView.Interactive)
        table.setColumnWidth(5, 280)
        table.verticalHeader().setVisible(False)
        # Cell widgets (version labels, button rows) do not drive row height,
        # so the default has to leave room for them.
        table.verticalHeader().setDefaultSectionSize(72)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setMaximumHeight(460)
        self.version_table = table
        vbox.addWidget(table)

        for row, (slot, name_key) in enumerate(_SLOT_ROWS):
            self._set_cell(row, 0, tr(name_key))
            self._set_cell(row, 1, "llama")

            ver_lbl = QLabel("...")
            # 版本/更新两行都按单行排版：整段 --version 原文进 tooltip，
            # 表格里只留版本号·build·commit 和 tag·体积，行高不再随原文变。
            ver_lbl.setWordWrap(False)
            ver_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            latest_lbl = QLabel("-")
            latest_lbl.setObjectName("subtitle")
            latest_lbl.setWordWrap(False)
            setattr(self, f"{slot}_ver_lbl", ver_lbl)
            setattr(self, f"{slot}_latest_lbl", latest_lbl)
            cell = QWidget()
            cell_box = QVBoxLayout(cell)
            cell_box.setContentsMargins(4, 2, 4, 2)
            cell_box.setSpacing(2)
            cell_box.addWidget(ver_lbl)
            cell_box.addWidget(latest_lbl)
            table.setCellWidget(row, 4, cell)

            btn_row = QHBoxLayout()
            btn_row.setContentsMargins(2, 2, 2, 2)
            btn_row.setSpacing(6)
            check_btn = QPushButton(tr("settings.check_update"))
            check_btn.clicked.connect(lambda _=False, s=slot: self._check_engine_update(s))
            setattr(self, f"{slot}_check_btn", check_btn)
            btn_row.addWidget(check_btn)

            upd_btn = QPushButton(tr("settings.update_engine"))
            upd_btn.setObjectName("primary")
            upd_btn.setEnabled(False)
            upd_btn.clicked.connect(lambda _=False, s=slot: self._update_engine(s))
            setattr(self, f"{slot}_update_btn", upd_btn)
            btn_row.addWidget(upd_btn)

            rollback_btn = QPushButton(tr("settings.rollback_engine"))
            rollback_btn.setEnabled(False)
            rollback_btn.setToolTip(tr("settings.rollback_tip"))
            rollback_btn.clicked.connect(lambda _=False, s=slot: self._rollback_engine(s))
            setattr(self, f"{slot}_rollback_btn", rollback_btn)
            btn_row.addWidget(rollback_btn)
            cell = QWidget()
            cell.setLayout(btn_row)
            table.setCellWidget(row, 5, cell)

        return group

    def _set_cell(self, row: int, col: int, text: str):
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        self.version_table.setItem(row, col, item)

    def _reflow_rows(self):
        """Size rows to whatever the cell widgets actually need.

        Two Qt quirks stack up here: a row never expands because a cell widget
        got taller, and QTableView hands an index widget a rect a few pixels
        shorter than the row — that gap is measured off Qt instead of guessed.
        Wrapping labels are measured at their real width; single-line labels
        count as one line and keep long text in a tooltip.
        """
        table = self.version_table
        chrome = 0
        for row in range(table.rowCount()):
            for col in (4, 5):
                cell = table.cellWidget(row, col)
                if cell is not None and cell.height() > 0:
                    chrome = max(chrome, table.rowHeight(row) - cell.height())
        for row in range(table.rowCount()):
            height = table.verticalHeader().defaultSectionSize()
            for col in (4, 5):
                cell = table.cellWidget(row, col)
                box = cell.layout() if cell is not None else None
                if box is None:
                    continue
                margins = box.contentsMargins()
                inner_w = max(60, table.columnWidth(col) - margins.left() - margins.right() - 8)
                labels = cell.findChildren(QLabel)
                if labels:
                    needed = margins.top() + margins.bottom()
                    needed += box.spacing() * (len(labels) - 1)
                    for lbl in labels:
                        lbl.setFixedWidth(inner_w)
                        # QLabel caches its hint, so heightForWidth is asked before
                        # the new text has been laid out. QFontMetrics is the only
                        # number that agrees with what ends up on screen; +8 covers
                        # the document margin.
                        if lbl.wordWrap():
                            text_h = lbl.fontMetrics().boundingRect(
                                0, 0, inner_w, 10000, Qt.TextWordWrap,
                                lbl.text()).height()
                        else:
                            text_h = lbl.fontMetrics().height()
                        needed += text_h + 8
                else:
                    needed = box.totalSizeHint().height()
                height = max(height, needed + chrome)
            table.setRowHeight(row, height)

    def _show_engine_version(self, slot: str, ver: dict | None):
        """Put a compact identity in the cell, the full --version dump in the tooltip."""
        lbl = getattr(self, f"{slot}_ver_lbl", None)
        if lbl is None:
            return
        ver = ver or {}
        raw = str(ver.get("raw") or "unknown")
        lbl.setText(_short_engine_version(ver))
        lbl.setToolTip(raw)

    def _check_engine_update(self, slot: str):
        from lmloader.gui.api_client import run_in_thread

        check_btn = getattr(self, f"{slot}_check_btn")
        upd_btn = getattr(self, f"{slot}_update_btn")
        latest_lbl = getattr(self, f"{slot}_latest_lbl")
        check_btn.setEnabled(False)
        check_btn.setText(tr("settings.checking"))

        def fetch():
            return self.api.check_engine_update(slot)

        def on_result(data):
            check_btn.setEnabled(True)
            check_btn.setText(tr("settings.check_update"))
            ver = data.get("local", {})
            latest = data.get("latest", {})
            self._show_engine_version(slot, ver)
            if data.get("has_update"):
                size_mb = (latest.get("size") or 0) // 1048576
                tag = latest.get("tag", "?")
                latest_lbl.setText(f"{tag} · {size_mb} MB" if size_mb else tag)
                latest_lbl.setToolTip(
                    f'{tag} · {latest.get("asset_name", "")}'
                    + (f" · {size_mb} MB" if size_mb else "")
                )
                upd_btn.setEnabled(True)
            else:
                latest_lbl.setText(tr("settings.no_update"))
                latest_lbl.setToolTip("")
                upd_btn.setEnabled(False)
            self._reflow_rows()

        def on_error(err):
            check_btn.setEnabled(True)
            check_btn.setText(tr("settings.check_update"))
            latest_lbl.setText(tr("settings.update_error").format(err=err))
            self._reflow_rows()

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _update_engine(self, slot: str):
        from lmloader.gui.api_client import run_in_thread

        reply = QMessageBox.question(
            self, tr("settings.update_confirm_title"), tr("settings.update_confirm_msg"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        upd_btn = getattr(self, f"{slot}_update_btn")
        upd_btn.setEnabled(False)
        upd_btn.setText(tr("settings.updating"))

        def fetch():
            return self.api.update_engine(slot)

        def on_result(data):
            upd_btn.setText(tr("settings.update_engine"))
            upd_btn.setEnabled(False)
            ver = data.get("local", {})
            self._show_engine_version(slot, ver)
            getattr(self, f"{slot}_latest_lbl").setText(
                tr("settings.updated_ok").format(tag=data.get("result", {}).get("tag", ""))
            )
            getattr(self, f"{slot}_latest_lbl").setToolTip("")
            self._reflow_rows()
            # path field may have changed (slot moved into its own directory)
            installed = data.get("result", {}).get("installed")
            if installed:
                path_edit = getattr(self, f"{slot}_path", None)
                if path_edit is not None:
                    path_edit.setText(installed)
                self._set_cell(self._slot_row(slot), 2, installed)
            QMessageBox.information(self, tr("settings.updated_title"), tr("settings.updated_msg"))

        def on_error(err):
            upd_btn.setText(tr("settings.update_engine"))
            upd_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), tr("settings.update_error").format(err=err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _rollback_engine(self, slot: str):
        from lmloader.gui.api_client import run_in_thread

        reply = QMessageBox.question(
            self, tr("settings.rollback_confirm_title"),
            tr("settings.rollback_confirm_msg"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        rb_btn = getattr(self, f"{slot}_rollback_btn")
        rb_btn.setEnabled(False)
        rb_btn.setText(tr("settings.rolling_back"))

        def fetch():
            return self.api.rollback_engine(slot)

        def on_result(data):
            rb_btn.setText(tr("settings.rollback_engine"))
            rb_btn.setEnabled(True)
            # Refresh version label.
            self._show_engine_version(slot, {"raw": str(data.get("to") or "unknown")})
            # Path may have changed.
            path_edit = getattr(self, f"{slot}_path", None)
            if path_edit is not None:
                path_edit.setText(str(Path(data.get("backup_dir", "")).parent / "llama-server.exe")
                                  if data.get("backup_dir") else path_edit.text())
            QMessageBox.information(
                self, tr("settings.rolled_back_title"),
                tr("settings.rolled_back_msg").format(
                    frm=data.get("from", "?"), to=data.get("to", "?"),
                ),
            )
            # Re-check status so rollback button reflects remaining backups.
            self._load_engine_status(slot)

        def on_error(err):
            rb_btn.setText(tr("settings.rollback_engine"))
            rb_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def on_navigate(self):
        self._load_engine_status("primary")
        self._load_engine_status("ternary")
        self._load_download_config()
        self._refresh_engines()

    def _load_engine_status(self, slot: str):
        from lmloader.gui.api_client import run_in_thread

        def fetch():
            return self.api.engine_update_status(slot)

        def on_result(data):
            ver = data.get("local", {})
            lbl = getattr(self, f"{slot}_ver_lbl", None)
            if lbl is not None:
                if data.get("installed"):
                    self._show_engine_version(slot, ver)
                else:
                    fb = data.get("fallback")
                    if fb:
                        fb_ver = (fb.get("local") or {}).get("raw", "unknown")
                        lbl.setText(tr("settings.engine_fallback").format(
                            ver=_short_engine_version({"raw": fb_ver})
                        ))
                        lbl.setToolTip(fb_ver)
                    else:
                        lbl.setText(tr("settings.engine_not_installed"))
                        lbl.setToolTip("")
            latest_lbl = getattr(self, f"{slot}_latest_lbl", None)
            if latest_lbl is not None and not data.get("bundled"):
                latest_lbl.setText(tr("settings.engine_not_bundled"))
                latest_lbl.setToolTip("")

            # Enable rollback button if backups exist.
            rb_btn = getattr(self, f"{slot}_rollback_btn", None)
            if rb_btn is not None:
                backups = data.get("backups", [])
                rb_btn.setEnabled(bool(backups))
                if backups:
                    rb_btn.setToolTip(tr("settings.rollback_tip").format(ver=backups[0].get("version", "?")))
                else:
                    rb_btn.setToolTip(tr("settings.rollback_no_backup"))

            # Show CUDA runtime status.
            cuda_lbl = getattr(self, f"{slot}_cuda_lbl", None)
            if cuda_lbl is not None:
                if data.get("cuda_runtime_available"):
                    cuda_lbl.setText(tr("settings.cuda_ok"))
                else:
                    cuda_lbl.setText(tr("settings.cuda_missing"))
            self._reflow_rows()

        def on_error(_err):
            lbl = getattr(self, f"{slot}_ver_lbl", None)
            if lbl is not None:
                lbl.setText("...")
                lbl.setToolTip("")

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _refresh_engines(self):
        """Re-read discovery + registrations and rebuild the non-slot rows."""
        from lmloader.gui.api_client import run_in_thread

        self.rescan_btn.setEnabled(False)
        self.rescan_btn.setText(tr("settings.scanning"))

        def fetch():
            return self.api.engine_discover(), self.api.list_custom_engines(), self.api.engine_kinds()

        def on_result(data):
            discovered, customs, kinds = data
            self.rescan_btn.setEnabled(True)
            self.rescan_btn.setText(tr("settings.rescan"))
            self.scan_dirs_edit.setText(";".join(discovered.get("scan_dirs", [])))
            if kinds and self.custom_kind_combo.count() == 0:
                for k in kinds:
                    self.custom_kind_combo.addItem(k["label"], k["kind"])
            self._fill_engine_rows(discovered.get("discovered", []), customs)

        def on_error(err):
            self.rescan_btn.setEnabled(True)
            self.rescan_btn.setText(tr("settings.rescan"))
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _fill_engine_rows(self, discovered: list[dict], customs: list[dict]):
        while self.version_table.rowCount() > len(_SLOT_ROWS):
            self.version_table.removeRow(len(_SLOT_ROWS))
        self._custom_actions.clear()
        self._custom_targets.clear()

        formats_by_name: dict[str, str] = {}
        slot_row = {slot: i for i, (slot, _) in enumerate(_SLOT_ROWS)}
        for eng in discovered:
            name = eng.get("name", "")
            formats_by_name[name] = ", ".join(eng.get("formats", []))
            if eng.get("source") == "config" and name in slot_row:
                self._set_cell(slot_row[name], 2, eng.get("binary_path", ""))
                self._set_cell(slot_row[name], 3, ", ".join(eng.get("formats", [])))

        for entry in customs:
            self._append_custom_row(entry, formats_by_name.get(entry.get("name", ""), ""))

        for eng in discovered:
            if eng.get("source") != "scan":
                continue
            row = self.version_table.rowCount()
            self.version_table.insertRow(row)
            self._set_cell(row, 0, eng.get("name", ""))
            self._set_cell(row, 1, eng.get("kind", ""))
            self._set_cell(row, 2, eng.get("binary_path", ""))
            self._set_cell(row, 3, ", ".join(eng.get("formats", [])))
            self._set_cell(row, 4, tr("settings.auto_discovered"))
            self._set_cell(row, 5, tr("settings.action_none"))

        if not customs and not any(e.get("source") == "scan" for e in discovered):
            row = self.version_table.rowCount()
            self.version_table.insertRow(row)
            self._set_cell(row, 0, tr("settings.no_discovered"))
        self._reflow_rows()

    def _append_custom_row(self, entry: dict, formats: str):
        table = self.version_table
        name = entry.get("name", "")
        history = entry.get("history") or []
        row = table.rowCount()
        table.insertRow(row)
        self._set_cell(row, 0, name)
        self._set_cell(row, 1, entry.get("kind", ""))
        self._set_cell(row, 2, entry.get("binary_path", ""))
        self._set_cell(row, 3, formats)

        ver_lbl = QLabel(tr("settings.manual_registered"))
        ver_lbl.setObjectName("subtitle")
        hist_lbl = QLabel(
            tr("settings.custom_history").format(n=len(history)) if history
            else tr("settings.custom_no_history")
        )
        hist_lbl.setObjectName("subtitle")
        hist_lbl.setWordWrap(False)
        cell = QWidget()
        cell_box = QVBoxLayout(cell)
        cell_box.setContentsMargins(4, 2, 4, 2)
        cell_box.setSpacing(2)
        cell_box.addWidget(ver_lbl)
        cell_box.addWidget(hist_lbl)
        table.setCellWidget(row, 4, cell)

        swap_btn = QPushButton(tr("settings.swap_binary"))
        swap_btn.clicked.connect(lambda _=False, n=name: self._swap_custom_binary(n))
        rb_btn = QPushButton(tr("settings.rollback_engine"))
        rb_btn.setEnabled(bool(history))
        rb_btn.clicked.connect(lambda _=False, n=name: self._rollback_custom(n))
        if history:
            self._custom_targets[name] = history[0]
            rb_btn.setToolTip(
                tr("settings.rollback_tip").format(ver=history[0].get("version", "?"))
                + f"\n{history[0].get('binary_path', '')}"
            )
        else:
            rb_btn.setToolTip(tr("settings.custom_no_history"))
        self._custom_actions[name] = (swap_btn, rb_btn)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(2, 2, 2, 2)
        btn_row.setSpacing(6)
        btn_row.addWidget(swap_btn)
        btn_row.addWidget(rb_btn)
        cell = QWidget()
        cell.setLayout(btn_row)
        table.setCellWidget(row, 5, cell)

    def _slot_row(self, slot: str) -> int:
        for i, (name, _) in enumerate(_SLOT_ROWS):
            if name == slot:
                return i
        raise KeyError(slot)

    def _swap_custom_binary(self, name: str):
        from lmloader.gui.api_client import run_in_thread

        path, _ = QFileDialog.getOpenFileName(
            self, tr("settings.swap_binary_title"), "",
            "Engine binaries (*.exe);;All files (*)",
        )
        if not path:
            return
        reply = QMessageBox.question(
            self, tr("settings.swap_confirm_title"),
            tr("settings.custom_swap_confirm_msg").format(name=name, to=path),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        swap_btn, rb_btn = self._custom_actions[name]
        swap_btn.setEnabled(False)
        rb_btn.setEnabled(False)
        swap_btn.setText(tr("settings.working"))

        def fetch():
            return self.api.update_custom_engine(name, path)

        def on_result(data):
            swap_btn.setText(tr("settings.swap_binary"))
            if data.get("status") == "already_current":
                QMessageBox.information(
                    self, tr("settings.added_title"),
                    tr("settings.custom_already_current").format(name=name),
                )
            else:
                QMessageBox.information(
                    self, tr("settings.custom_swapped_title"),
                    tr("settings.custom_swapped_msg").format(name=name),
                )
            self._refresh_engines()

        def on_error(err):
            swap_btn.setText(tr("settings.swap_binary"))
            swap_btn.setEnabled(True)
            rb_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _rollback_custom(self, name: str):
        from lmloader.gui.api_client import run_in_thread

        target = self._custom_targets.get(name) or {}
        to = target.get("binary_path", "?")
        reply = QMessageBox.question(
            self, tr("settings.rollback_confirm_title"),
            tr("settings.rollback_custom_confirm_msg").format(name=name, to=to),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        swap_btn, rb_btn = self._custom_actions[name]
        swap_btn.setEnabled(False)
        rb_btn.setEnabled(False)
        rb_btn.setText(tr("settings.rolling_back"))

        def fetch():
            return self.api.rollback_custom_engine(name)

        def on_result(data):
            rb_btn.setText(tr("settings.rollback_engine"))
            QMessageBox.information(
                self, tr("settings.rolled_back_title"),
                tr("settings.custom_rolled_back_msg").format(
                    name=name, to=data.get("binary_path", "?"),
                ),
            )
            self._refresh_engines()

        def on_error(err):
            rb_btn.setText(tr("settings.rollback_engine"))
            swap_btn.setEnabled(True)
            rb_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _browse_custom_engine(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("settings.browse"), "",
            "Engine binaries (*.exe);;All files (*)",
        )
        if path:
            self.custom_path_edit.setText(path)

    def _save_scan_dirs(self):
        from lmloader.gui.api_client import run_in_thread

        dirs = [d.strip() for d in self.scan_dirs_edit.text().replace("；", ";").split(";") if d.strip()]
        self.save_dirs_btn.setEnabled(False)

        def fetch():
            return self.api.set_engine_scan_dirs(dirs)

        def on_result(_data):
            self.save_dirs_btn.setEnabled(True)
            self._refresh_engines()

        def on_error(err):
            self.save_dirs_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _add_custom_engine(self):
        from lmloader.gui.api_client import run_in_thread

        name = self.custom_name_edit.text().strip()
        kind = self.custom_kind_combo.currentData()
        path = self.custom_path_edit.text().strip()
        if not name or not path:
            QMessageBox.warning(self, tr("settings.error_title"), tr("settings.add_engine_missing"))
            return
        self.add_engine_btn.setEnabled(False)

        def fetch():
            return self.api.add_custom_engine(name, kind, path)

        def on_result(_data):
            self.add_engine_btn.setEnabled(True)
            self.custom_name_edit.clear()
            self.custom_path_edit.clear()
            QMessageBox.information(self, tr("settings.added_title"), tr("settings.added_msg"))
            self._refresh_engines()

        def on_error(err):
            self.add_engine_btn.setEnabled(True)
            QMessageBox.critical(self, tr("settings.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _build_server_group(self) -> QGroupBox:
        group = QGroupBox(tr("settings.server"))
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        form = QFormLayout(group)

        port_start = QSpinBox()
        port_start.setRange(1024, 65535)
        port_start.setValue(8100)
        form.addRow(tr("settings.port_start"), port_start)
        self.port_start = port_start

        port_end = QSpinBox()
        port_end.setRange(1024, 65535)
        port_end.setValue(8200)
        form.addRow(tr("settings.port_end"), port_end)
        self.port_end = port_end

        auto_unload = QCheckBox(tr("settings.auto_unload"))
        auto_unload.setChecked(True)
        form.addRow("", auto_unload)
        self.auto_unload = auto_unload

        return group

    def _build_appearance_group(self) -> QGroupBox:
        group = QGroupBox(tr("settings.appearance"))
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        form = QFormLayout(group)

        lang_combo = QComboBox()
        lang_combo.addItem(tr("settings.lang_zh"), "zh")
        lang_combo.addItem(tr("settings.lang_en"), "en")
        form.addRow(tr("settings.language"), lang_combo)
        self.language_combo = lang_combo

        theme_combo = QComboBox()
        theme_combo.addItem(tr("settings.theme_dark"), "dark")
        theme_combo.addItem(tr("settings.theme_light"), "light")
        theme_combo.addItem(tr("settings.theme_custom"), "custom")
        form.addRow(tr("settings.theme"), theme_combo)
        self.theme_combo = theme_combo

        # The picker writes ui.custom_theme and switches immediately; keeping the
        # combo in sync is what stops 保存设置 from quietly dropping back to dark.
        self.theme_row = CustomThemeRow()
        self.theme_row.theme_applied.connect(self._on_custom_theme)
        form.addRow(tr("settings.custom_theme"), self.theme_row)

        return group

    def _on_custom_theme(self, theme: str):
        index = self.theme_combo.findData(theme)
        if index >= 0:
            self.theme_combo.setCurrentIndex(index)
        self.theme_changed.emit(theme)

    def _build_paths_group(self) -> QGroupBox:
        group = QGroupBox(tr("settings.paths"))
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        form = QFormLayout(group)

        model_dir = QLineEdit()
        model_dir.setPlaceholderText(tr("settings.model_dir_placeholder"))
        browse_btn = QPushButton(tr("settings.browse"))
        browse_btn.clicked.connect(lambda: self._browse_dir(model_dir))
        row = QHBoxLayout()
        row.addWidget(model_dir, 1)
        row.addWidget(browse_btn)
        form.addRow(tr("settings.model_directory"), row)
        self.model_dir = model_dir

        cuda_path = QLineEdit()
        cuda_path.setPlaceholderText(tr("settings.cuda_placeholder"))
        form.addRow(tr("settings.cuda_path"), cuda_path)
        self.cuda_path = cuda_path

        return group

    def _build_download_group(self) -> QGroupBox:
        group = QGroupBox(tr("settings.download"))
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        form = QFormLayout(group)

        proxy = QLineEdit()
        proxy.setPlaceholderText(tr("settings.proxy_placeholder"))
        form.addRow(tr("settings.proxy"), proxy)
        self.dl_proxy = proxy

        ollama_dir = QLineEdit()
        ollama_dir.setPlaceholderText(tr("settings.ollama_dir_placeholder"))
        browse_btn = QPushButton(tr("settings.browse"))
        browse_btn.clicked.connect(lambda: self._browse_dir(ollama_dir))
        row = QHBoxLayout()
        row.addWidget(ollama_dir, 1)
        row.addWidget(browse_btn)
        form.addRow(tr("settings.ollama_dir_label"), row)
        self.dl_ollama_dir = ollama_dir
        # The auto-detected path is shown separately and is NOT written into
        # the editable box: it used to be loaded as the field's text, so simply
        # opening this page and pressing save would freeze the probe result
        # into config.yaml as if the user had typed it.
        self.dl_ollama_detected = QLabel("")
        self.dl_ollama_detected.setObjectName("subtitle")
        self.dl_ollama_detected.setWordWrap(True)
        form.addRow("", self.dl_ollama_detected)

        # Download settings are saved by the page-level 保存设置 button now; this
        # label is where that save reports the outcome of the second write.
        self.dl_status = QLabel(tr("settings.download_saved_hint"))
        self.dl_status.setObjectName("subtitle")
        self.dl_status.setWordWrap(True)
        form.addRow("", self.dl_status)
        return group

    def _apply_download_config(self, cfg: dict):
        # Only the SAVED value goes into the editable field. The detected
        # path is read-only context — copying it into the field would make
        # an unrelated save silently persist it.
        self.dl_proxy.setText(cfg.get("proxy", "") or "")
        self.dl_ollama_dir.setText(cfg.get("ollama_dir", "") or "")
        detected = cfg.get("detected_ollama_root", "") or ""
        saved = cfg.get("ollama_dir", "") or ""
        if detected and not saved:
            self.dl_ollama_detected.setText(
                tr("settings.ollama_detected_empty").format(path=detected)
            )
        elif detected and saved and detected.lower() == saved.lower():
            self.dl_ollama_detected.setText(
                tr("settings.ollama_detected_current").format(path=detected)
            )
        else:
            self.dl_ollama_detected.setText("")

    def _load_download_config(self):
        from lmloader.gui.api_client import run_in_thread

        def fetch():
            return self.api.get_download_config()

        def on_result(cfg):
            self._apply_download_config(cfg)

        t = run_in_thread(fetch, on_result, lambda _err: None)
        self._threads.append(t)

    def _browse_file(self, line_edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, tr("settings.browse_file_title"), "", "Executables (*.exe);;All Files (*)")
        if path:
            line_edit.setText(path)

    def _browse_dir(self, line_edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, tr("settings.browse_dir_title"))
        if path:
            line_edit.setText(path)

    def _load_settings(self):
        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        except Exception:
            return

        engines = config.get("engines", {})

        for slot in ("primary", "ternary"):
            slot_config = engines.get(slot, {})
            defaults = slot_config.get("defaults", {})

            path_edit = getattr(self, f"{slot}_path", None)
            if path_edit:
                path_edit.setText(slot_config.get("binary_path", ""))
                self._set_cell(self._slot_row(slot), 2, slot_config.get("binary_path", ""))

            gpu = getattr(self, f"{slot}_gpu_layers", None)
            if gpu:
                gpu.setValue(defaults.get("n_gpu_layers", 999))

            ctx = getattr(self, f"{slot}_ctx", None)
            if ctx:
                ctx.setValue(defaults.get("ctx_size", 65536))

            flash = getattr(self, f"{slot}_flash", None)
            if flash:
                flash.setChecked(defaults.get("flash_attn", True))

            threads = getattr(self, f"{slot}_threads", None)
            if threads:
                threads.setValue(defaults.get("threads", 8))

            # Slot-level (not defaults) — matches the engine's read path.
            timeout = getattr(self, f"{slot}_timeout", None)
            if timeout:
                timeout.setValue(slot_config.get("startup_timeout", 120))

        port_range = config.get("port_range", {})
        self.port_start.setValue(port_range.get("start", 8100))
        self.port_end.setValue(port_range.get("end", 8200))

        router_config = config.get("router", {})
        self.auto_unload.setChecked(router_config.get("auto_unload_on_switch", True))

        model_dirs = config.get("model_dirs", [])  # FIXED: G4
        if model_dirs:
            self.model_dir.setText(model_dirs[0])

        self.cuda_path.setText(config.get("cuda_path", ""))

        ui_cfg = config.get("ui", {})
        lang = ui_cfg.get("language", "zh")
        idx = self.language_combo.findData(lang)
        if idx >= 0:
            self.language_combo.setCurrentIndex(idx)
        theme = ui_cfg.get("theme", "dark")
        t_idx = self.theme_combo.findData(theme)
        if t_idx >= 0:
            self.theme_combo.setCurrentIndex(t_idx)

    def _save_settings(self):
        try:
            with open(self._config_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        except Exception:
            config = {}

        if "engines" not in config:
            config["engines"] = {}

        for slot in ("primary", "ternary"):
            if slot not in config["engines"]:
                config["engines"][slot] = {"defaults": {}}
            if "defaults" not in config["engines"][slot]:
                config["engines"][slot]["defaults"] = {}

            slot_cfg = config["engines"][slot]
            defaults = slot_cfg["defaults"]

            path_edit = getattr(self, f"{slot}_path", None)
            if path_edit and path_edit.text():
                slot_cfg["binary_path"] = path_edit.text()
                self._set_cell(self._slot_row(slot), 2, path_edit.text())

            gpu = getattr(self, f"{slot}_gpu_layers", None)
            if gpu:
                defaults["n_gpu_layers"] = gpu.value()

            ctx = getattr(self, f"{slot}_ctx", None)
            if ctx:
                defaults["ctx_size"] = ctx.value()

            flash = getattr(self, f"{slot}_flash", None)
            if flash:
                defaults["flash_attn"] = flash.isChecked()

            threads = getattr(self, f"{slot}_threads", None)
            if threads:
                defaults["threads"] = threads.value()

            timeout = getattr(self, f"{slot}_timeout", None)
            if timeout:
                slot_cfg["startup_timeout"] = timeout.value()

        config["port_range"] = {
            "start": self.port_start.value(),
            "end": self.port_end.value(),
        }

        if "router" not in config:
            config["router"] = {}
        config["router"]["auto_unload_on_switch"] = self.auto_unload.isChecked()

        if self.model_dir.text():
            config["model_dirs"] = [self.model_dir.text()]  # FIXED: G4

        if self.cuda_path.text():
            config["cuda_path"] = self.cuda_path.text()

        # Merge instead of replacing: ui.* also holds sidebar_collapsed and
        # system_prompt, which a wholesale overwrite would silently delete.
        ui = config.get("ui") or {}
        ui["language"] = self.language_combo.currentData() or "zh"
        ui["theme"] = self.theme_combo.currentData() or "dark"
        config["ui"] = ui
        set_language(config["ui"]["language"])

        try:
            with open(self._config_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
            # Emit only once the file holds the new value: the window resolves a
            # "custom" theme by reading ui.custom_theme back off disk, and a save
            # that failed midway would repaint from the palette it just rejected.
            self.theme_changed.emit(config["ui"]["theme"])
        except Exception as e:
            QMessageBox.critical(self, tr("settings.error_title"), tr("settings.save_error").format(err=e))
            return

        # The download config lives behind its own endpoint, so it is a second
        # write — reported in its own group rather than merged into this dialog.
        # It MUST run off the UI thread: the endpoint waits for ConfigGuardian's
        # approval dialog, and that dialog is driven by this same thread's poll
        # timer. A synchronous POST would freeze until the client timeout,
        # holding back the theme repaint that was just applied.
        if not self._download_save_pending:
            from lmloader.gui.api_client import run_in_thread

            self._download_save_pending = True
            self.dl_status.setText(tr("settings.download_saving"))
            self.dl_status.setStyleSheet(f"color: {c('muted')};")
            payload = {
                "proxy": self.dl_proxy.text().strip(),
                "ollama_dir": self.dl_ollama_dir.text().strip(),
            }

            def fetch_download():
                self.api.set_download_config(payload)
                return self.api.get_download_config()

            def on_download_saved(cfg):
                self._download_save_pending = False
                self._apply_download_config(cfg)
                self.dl_status.setText(tr("settings.download_saved"))
                self.dl_status.setStyleSheet(f"color: {c('green')};")

            def on_download_error(err):
                self._download_save_pending = False
                self.dl_status.setText(
                    tr("settings.download_save_failed").format(err=str(err)))
                self.dl_status.setStyleSheet(f"color: {c('red')};")

            t = run_in_thread(fetch_download, on_download_saved, on_download_error)
            self._threads.append(t)
        else:
            self.dl_status.setText(tr("settings.download_saving"))

        QMessageBox.information(self, tr("settings.saved_title"), tr("settings.saved_msg"))
