"""Ollama 库这一半：模型/标签表、展开取标签、两个 pull 入口。

从 pages/download.py 拆出。``_ollama_models_cache`` 是唯一数据源，行永远由它推导，
所以没有"行号 → 模型"的平行索引会失配。行种类存在 ``Qt.UserRole``/``UserRole+1``
上，点击处理只认单元格自己的数据，不认闭包捕获的值。
"""

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView

from lmloader.gui.i18n import tr
from lmloader.gui.pages.download_workers import _OllamaSearchWorker
from lmloader.gui.styles import c

class DownloadOllamaMixin:

    def _build_ollama_table(self) -> QTableWidget:
        """Model / tag table. Rows carry their kind in Qt.UserRole+1 so one
        click handler can tell a model row (expand tags) from a tag row
        (pull it) without a parallel data structure."""
        self.ollama_table = QTableWidget()
        self.ollama_table.setColumnCount(5)
        self.ollama_table.setHorizontalHeaderLabels([
            tr("download.ollama_col_model"), tr("download.ollama_col_info"),
            tr("download.col_size"), tr("download.ollama_col_stat"),
            tr("download.col_action"),
        ])
        hdr = self.ollama_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col, width in ((1, 150), (2, 110), (3, 100), (4, 84)):
            hdr.setSectionResizeMode(col, QHeaderView.Fixed)
            self.ollama_table.setColumnWidth(col, width)
        self.ollama_table.setWordWrap(False)
        self.ollama_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.ollama_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.ollama_table.verticalHeader().setVisible(False)
        self.ollama_table.setMouseTracking(True)
        self.ollama_table.cellClicked.connect(self._on_ollama_clicked)
        self.ollama_table.cellDoubleClicked.connect(self._on_ollama_double_clicked)
        self.ollama_table.cellEntered.connect(self._on_ollama_entered)
        return self.ollama_table


    def _ollama_pull_builtin(self):
        spec = self.ollama_input.text().strip()
        if spec:
            self._start_download(spec, endpoint="/api/ollama/pull")

    def _ollama_pull_cli(self):
        spec = self.ollama_input.text().strip()
        if spec:
            self._start_download(spec, endpoint="/api/ollama/pull", extra_params={"mode": "cli"})


    # --- Ollama library browsing -----------------------------------------

    # UserRole holds the action ("expand" | "pull"), UserRole+1 the row kind
    # ("model" | "tag"). Keeping both on the item means no parallel row->model
    # dict to fall out of sync when rows are inserted or removed.
    _ROW_ACTION = Qt.UserRole
    _ROW_KIND = Qt.UserRole + 1


    def _ollama_search(self):
        query = self.ollama_input.text().strip()
        if not query:
            return
        self.tabs.setCurrentIndex(1)
        self.status_label.setText(tr("download.ollama_searching").format(query=query))
        worker = _OllamaSearchWorker(self.api.base_url, query=query)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(lambda m, t: self._on_ollama_search_done(query, m, t))
        worker.failed.connect(self._on_ollama_search_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread._worker = worker
        worker._thread = thread
        thread.start()
        self._threads.append(thread)

    def _on_ollama_search_done(self, query: str, models, tags):
        if tags is not None:                       # tags response
            self._on_ollama_tags_done(query, tags)
            return
        self._ollama_models_cache = [
            {**m, "tags": [], "expanded": False} for m in models
        ]
        self._render_ollama_rows()
        self.status_label.setText(
            tr("download.ollama_found").format(count=len(models)))

    def _render_ollama_rows(self):
        """Rebuild the table from the model cache.

        The cache is the single source of truth: search replaces it, and
        expanding a model only mutates its 'tags'/'expanded' keys. Rows are
        always derived, so there is no row->model index to desynchronise.
        """
        rows: list[tuple[str, dict]] = []
        for m in self._ollama_models_cache:
            rows.append(("model", m))
            if m.get("expanded"):
                for t in m.get("tags", []):
                    rows.append(("tag", t))

        table = self.ollama_table
        table.setUpdatesEnabled(False)
        table.setRowCount(len(rows))
        for r, (kind, payload) in enumerate(rows):
            if kind == "model":
                name_item = QTableWidgetItem(payload["name"])
                name_item.setData(self._ROW_KIND, "model")
                f = name_item.font()
                f.setBold(True)
                name_item.setFont(f)
                name_item.setToolTip(payload.get("description") or payload["name"])
                table.setItem(r, 0, name_item)

                caps = payload.get("capabilities") or []
                meta = " · ".join(x for x in ([payload.get("params")] + caps) if x)
                table.setItem(r, 1, QTableWidgetItem(meta))

                size_item = QTableWidgetItem("")
                size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, 2, size_item)

                dl = payload.get("downloads", 0)
                dl_item = QTableWidgetItem(f"{dl:,}" if dl else "")
                dl_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, 3, dl_item)

                action = QTableWidgetItem(
                    tr("download.ollama_collapse") if payload.get("expanded")
                    else tr("download.ollama_expand_short"))
                action.setTextAlignment(Qt.AlignCenter)
                action.setData(self._ROW_ACTION, "toggle")
                action.setData(self._ROW_KIND, "model")
                action.setForeground(QColor(c("accent")))
                table.setItem(r, 4, action)
            else:
                ref = payload["ref"]
                tag_item = QTableWidgetItem(f"    {ref}")
                tag_item.setData(self._ROW_KIND, "tag")
                table.setItem(r, 0, tag_item)

                bits = []
                if payload.get("context"):
                    bits.append(payload["context"])
                if payload.get("modality") == "vision":
                    bits.append("vision")
                table.setItem(r, 1, QTableWidgetItem(" · ".join(bits)))

                size_txt = (self._fmt_file_size(payload["size_bytes"])
                            if payload.get("size_bytes") else "—")
                size_item = QTableWidgetItem(size_txt)
                size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, 2, size_item)

                upd = payload.get("updated") or ""
                ctx_item = QTableWidgetItem(upd)
                ctx_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, 3, ctx_item)

                action = QTableWidgetItem(tr("download.download"))
                action.setTextAlignment(Qt.AlignCenter)
                action.setData(self._ROW_ACTION, "pull")
                action.setData(self._ROW_KIND, "tag")
                af = action.font()
                af.setBold(True)
                action.setFont(af)
                action.setForeground(QColor(c("green")))
                table.setItem(r, 4, action)
        table.setUpdatesEnabled(True)

    def _on_ollama_search_failed(self, err: str):
        self.status_label.setText(tr("download.ollama_search_failed").format(err=err))

    def _on_ollama_clicked(self, row: int, col: int):
        if col != 4:
            return
        item = self.ollama_table.item(row, 4)
        if item is None:
            return
        action = item.data(self._ROW_ACTION)
        if action == "pull":
            spec_item = self.ollama_table.item(row, 0)
            if spec_item is not None:
                spec = spec_item.text().strip()
                self.ollama_input.setText(spec)
                self._start_download(spec, endpoint="/api/ollama/pull")
        elif action == "toggle":
            name_item = self.ollama_table.item(row, 0)
            if name_item is not None:
                self._toggle_ollama_model(name_item.text())

    def _on_ollama_double_clicked(self, row: int, col: int):
        name_item = self.ollama_table.item(row, 0)
        if name_item is not None and name_item.data(self._ROW_KIND) == "model":
            self._toggle_ollama_model(name_item.text())

    def _on_ollama_entered(self, row: int, col: int):
        if col != 4:
            self.ollama_table.unsetCursor()
            return
        item = self.ollama_table.item(row, 4)
        if item is not None and item.data(self._ROW_ACTION) in ("toggle", "pull"):
            self.ollama_table.setCursor(Qt.PointingHandCursor)
        else:
            self.ollama_table.unsetCursor()

    def _find_cached(self, model: str):
        for m in self._ollama_models_cache:
            if m["name"] == model:
                return m
        return None

    def _toggle_ollama_model(self, model: str):
        """Expand a model (fetch tags on first expand) or collapse it."""
        entry = self._find_cached(model)
        if entry is None:
            return
        if entry.get("expanded"):
            entry["expanded"] = False
            self._render_ollama_rows()
            return
        if entry.get("tags"):
            entry["expanded"] = True
            self._render_ollama_rows()
            return
        self._expand_ollama_model(model)

    def _expand_ollama_model(self, model: str):
        self.status_label.setText(
            tr("download.ollama_tags_loading").format(model=model))
        worker = _OllamaSearchWorker(self.api.base_url, model=model)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(
            lambda _m, t, name=model: self._on_ollama_tags_done(name, t))
        worker.failed.connect(self._on_ollama_search_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread._worker = worker
        worker._thread = thread
        thread.start()
        self._threads.append(thread)

    def _on_ollama_tags_done(self, model: str, tags):
        entry = self._find_cached(model)
        if entry is not None:
            entry["tags"] = tags
            entry["expanded"] = True
        self._render_ollama_rows()
        self.status_label.setText(
            tr("download.ollama_expanded").format(model=model, count=len(tags)))
