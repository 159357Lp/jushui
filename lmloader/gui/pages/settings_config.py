"""服务/外观/路径/下载四组表单，以及 config.yaml 的读与写。

从 pages/settings.py 拆出。写盘只有 ``_save_settings`` 一处，而且只在文件真的落下去
之后才 emit ``theme_changed``——窗口解析 "custom" 主题时要把 ui.custom_theme 从盘上
读回来，中途失败的保存会拿着它刚拒绝的调色板重绘。``ui.*`` 是合并写入而非整块替换：
侧栏折叠状态和 system_prompt 也住在这下面。

打桩提示：本模块的方法在测试里被 ``monkeypatch.setattr(settings_config, ...)``
拦截（QMessageBox 就在这一层），因为被 patch 的名字必须和调用者同模块。
"""

import yaml

from PySide6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QFormLayout,
    QLineEdit, QSpinBox, QCheckBox, QPushButton, QLabel,
    QGroupBox, QFileDialog, QMessageBox, QComboBox, QSizePolicy,
)

from lmloader.gui.i18n import tr, set_language
from lmloader.gui.styles import c
from lmloader.gui.theme_picker import CustomThemeRow

class SettingsConfigMixin:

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
