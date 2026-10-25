"""Card button actions — each one is a run_in_thread call plus a status line.

从 pages/models.py 拆出。这些方法只通过 self 读写页面（status_label /
self._threads / self._refresh / pick_btn / scan_btn 都在 façade），搬走的是职责
而不是状态。
"""

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMessageBox

from lmloader.gui.api_client import run_in_thread
from lmloader.gui.i18n import tr
from lmloader.gui.pages.models_config_dialog import ModelConfigDialog

class ModelsActionMixin:

    # ---------------------------------------------------------------- actions

    def _copy_model_name(self, model_name: str):
        QGuiApplication.clipboard().setText(model_name)
        self.status_label.setText(tr("models.name_copied"))

    def _scan(self):
        self.scan_btn.setEnabled(False)
        self.status_label.setText(tr("models.scanning"))

        def do_scan():
            return self.api.scan_models()

        def on_result(result):
            count = result.get("scanned", 0)
            self.status_label.setText(tr("models.scan_complete").format(count=count))
            self.scan_btn.setEnabled(True)
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))
            self.scan_btn.setEnabled(True)

        t = run_in_thread(do_scan, on_result, on_error)
        self._threads.append(t)


    def _open_config(self, model_name: str):
        self.status_label.setText(tr("models.cfg_loading").format(name=model_name))

        def fetch():
            # VRAM total lets the dialog cap parallel slots per model+ctx.
            vram_mb = None
            try:
                mon = self.api.get_monitor()
                gpus = (mon.get("gpu") or {}).get("gpus") or []
                if gpus and gpus[0].get("memory_total"):
                    vram_mb = int(gpus[0]["memory_total"])
            except Exception:
                pass
            return self.api.get_model_run_config(model_name), vram_mb

        def on_result(result):
            config, vram_mb = result
            dlg = ModelConfigDialog(self.api, model_name, config, parent=self,
                                    vram_total_mb=vram_mb)
            dlg.exec()
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))
            QMessageBox.critical(self, tr("models.error_title"), str(err))

        t = run_in_thread(fetch, on_result, on_error)
        self._threads.append(t)

    def _load(self, model_name: str):
        self.status_label.setText(tr("models.loading_model").format(name=model_name))

        def do_load():
            return self.api.load_model(model_name)

        def on_result(result):
            self.status_label.setText(tr("models.loaded").format(name=model_name))
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_load, on_result, on_error)
        self._threads.append(t)

    def _unload(self, model_name: str):
        self.status_label.setText(tr("models.unloading").format(name=model_name))

        def do_unload():
            return self.api.unload_model(model_name)

        def on_result(result):
            self.status_label.setText(tr("models.unloaded").format(name=model_name))
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_unload, on_result, on_error)
        self._threads.append(t)

    def _toggle_vision(self, model_name: str, enabled: bool):
        action = tr("models.vision_enabling") if enabled else tr("models.vision_disabling")
        self.status_label.setText(action.format(name=model_name))

        def do_toggle():
            return self.api.toggle_vision(model_name, enabled)

        def on_result(result):
            if enabled:
                self.status_label.setText(tr("models.vision_enabled").format(name=model_name))
            else:
                self.status_label.setText(tr("models.vision_disabled").format(name=model_name))
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))
            self._refresh()

        t = run_in_thread(do_toggle, on_result, on_error)
        self._threads.append(t)

    def _delete(self, model_id: int, model_name: str):
        reply = QMessageBox.question(
            self, tr("models.confirm_delete_title"),
            tr("models.confirm_delete_msg").format(name=model_name),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        import httpx

        def do_delete():
            resp = httpx.delete(f"{self.api.base_url}/api/models/{model_id}", timeout=10.0)
            resp.raise_for_status()
            return resp.json()

        def on_result(result):
            self.status_label.setText(tr("models.deleted").format(name=model_name))
            self._refresh()

        def on_error(err):
            self.status_label.setText(tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_delete, on_result, on_error)
        self._threads.append(t)
