"""模型下拉 — 拉列表、填充、切换已加载模型。

从 pages/chat.py 拆出。切换动作最终走页面的 self.api，与发送逻辑共用
同一个 _FakeApi 测试替身。
"""

from lmloader.gui.api_client import run_in_thread
from lmloader.gui.i18n import tr
from lmloader.gui.styles import c


class ChatModelPickerMixin:
    def _load_models(self):
        """Fetch every model + the loaded set off the main thread.

        Called from the constructor, navigation and the refresh button. A
        synchronous request here froze the window for up to the request timeout
        whenever the backend was still booting, so both fetches run in a worker
        and the combo fills on the result.
        """
        from lmloader.gui.api_client import run_in_thread

        if getattr(self, "_models_loading", False):
            return
        self._models_loading = True

        def fetch():
            return self.api.list_models(), self.api.get_loaded_models()

        def on_result(res):
            self._models_loading = False
            all_models, loaded = res
            self._populate_model_combo(all_models or [], loaded or [])

        def on_error(_err):
            self._models_loading = False
            self._populate_model_combo([], [])

        run_in_thread(fetch, on_result, on_error)

    def _populate_model_combo(self, all_models: list, loaded: list):
        prev = self.model_combo.currentData()
        self._programmatic_change = True
        try:
            self.model_combo.clear()
            self._decision_models = set()
            self._model_loaded_map = {}

            loaded_by_name = {}
            for item in loaded:
                nm = (item.get("model") or {}).get("name")
                if nm:
                    loaded_by_name[nm] = item

            # Loaded models first (with their live port), then the rest.
            ordered = [(nm, True, item) for nm, item in loaded_by_name.items()]
            ordered += [
                (m.get("name"), False, m)
                for m in all_models
                if m.get("name") and m.get("name") not in loaded_by_name
            ]

            for nm, is_loaded, item in ordered:
                self._model_loaded_map[nm] = is_loaded
                if is_loaded:
                    port = item.get("port")
                    if item.get("engine_kind") == "d3":
                        self._decision_models.add(nm)
                        self.model_combo.addItem(
                            f"{nm} (:{port}) · {tr('chat.decision_tag')} ✓", nm
                        )
                    else:
                        self.model_combo.addItem(f"{nm} (:{port}) ✓", nm)
                else:
                    meta = item.get("metadata") or {}
                    if item.get("is_decision_model") or meta.get("decision_type"):
                        self._decision_models.add(nm)
                    self.model_combo.addItem(
                        f"{nm} · {tr('chat.unloaded_suffix')}", nm
                    )

            if not ordered:
                self.model_combo.addItem(tr("chat.no_models_available"), "")

            # Prefer the user's pick while it is still resident; otherwise follow
            # whatever is actually loaded. A refresh that lands mid-load must not
            # steal the model the user just chose, so keep prev while switching.
            if self._model_switching and prev:
                target = prev
            elif prev in loaded_by_name:
                target = prev
            elif loaded_by_name:
                target = next(iter(loaded_by_name))
            else:
                target = prev
            index = self.model_combo.findData(target) if target else -1
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
        finally:
            self._programmatic_change = False

    def _on_model_selected(self, _index: int):
        """Auto-load a model the moment it is chosen from the dropdown.

        Programmatic repopulation and an in-flight switch must not retrigger a
        load, so both are guarded. Already-loaded models are a no-op: the combo
        value is simply read at send time.
        """
        if getattr(self, "_programmatic_change", False) or getattr(self, "_model_switching", False):
            return
        name = self.model_combo.currentData()
        if not name or self._model_loaded_map.get(name, True):
            return
        self._switch_to_model(name)

    def _switch_to_model(self, name: str):
        from lmloader.gui.api_client import run_in_thread

        self._model_switching = True
        self.model_combo.setEnabled(False)
        idx = self.model_combo.currentIndex()
        if idx >= 0:
            self.model_combo.setItemText(idx, tr("chat.model_loading"))

        def work():
            # keep_previous=True: never unload the models already resident.
            return self.api.load_model(name, keep_previous=True)

        def on_result(_data):
            self._model_switching = False
            self.model_combo.setEnabled(True)
            self._load_models()
            self._append_message_bubble(
                tr("chat.system"), tr("chat.model_load_ok").format(name=name),
                c("accent_soft"), c("accent_border"),
            )

        def on_error(err):
            self._model_switching = False
            self.model_combo.setEnabled(True)
            self._load_models()
            self._append_message_bubble(
                tr("chat.system"), tr("chat.model_load_fail").format(err=str(err)),
                c("red_bg"), c("red_border"),
            )

        run_in_thread(work, on_result, on_error)
