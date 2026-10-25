"""HuggingFace 搜索这一半：结果表、仓库文件树展开、行内下载动作。

从 pages/download.py 拆出。两段式：先按搜索结果铺占位行，再拿每仓的文件树把一行
展开成"一个 GGUF 文件一行"；仓库里确实没有 GGUF（``[]``）和取文件树失败（``None``）
必须分开显示 —— 后者允许回落到仓库级下载。动作列是一个可点击的单元格而不是每行一个
QPushButton：几百个按钮会把界面卡死。
"""

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView

from lmloader.gui.i18n import tr
from lmloader.gui.pages.download_workers import _RepoSizeWorker, _SearchWorker
from lmloader.gui.styles import c

class DownloadHFMixin:

    def _build_hf_table(self) -> QTableWidget:
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(5)
        self.results_table.setHorizontalHeaderLabels([
            tr("download.col_model"), tr("download.col_author"), tr("download.col_size"),
            tr("download.col_downloads"), tr("download.col_action"),
        ])
        hdr = self.results_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)      # model fills space
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)        # author
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)        # size
        hdr.setSectionResizeMode(3, QHeaderView.Fixed)        # downloads
        hdr.setSectionResizeMode(4, QHeaderView.Fixed)        # action
        self.results_table.setColumnWidth(1, 150)
        self.results_table.setColumnWidth(2, 110)
        self.results_table.setColumnWidth(3, 100)
        self.results_table.setColumnWidth(4, 84)
        self.results_table.setWordWrap(False)
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.results_table.verticalHeader().setVisible(False)
        # Lightweight action column: a clickable text item instead of one
        # QPushButton widget per row (hundreds of widgets froze the UI).
        self.results_table.cellClicked.connect(self._on_cell_clicked)
        self.results_table.setMouseTracking(True)
        self.results_table.cellEntered.connect(self._on_cell_entered)
        return self.results_table


    def _search(self):  # FIXED: G1
        query = self.search_input.text().strip()
        if not query:
            return

        if "/" in query and ":" in query.split("/")[-1]:
            self._start_download(query)
            return

        self.status_label.setText(tr("download.searching").format(query=query))

        worker = _SearchWorker(query, self._hf_mirror)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_search_results)
        worker.error.connect(self._on_search_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread._worker = worker
        thread.start()
        self._threads.append(thread)

    def _on_search_results(self, results: list):
        self._search_seq += 1
        self._search_results = results
        # row -> {"repo": id, "file": path | None}  (None = repo-level fallback)
        self._row_repos = {}

        # Placeholder rows while file trees are being fetched.
        self.results_table.setRowCount(len(results))
        repos: list[tuple[int, str]] = []
        for row, model in enumerate(results):
            model_id = model.get("id", "")
            parts = model_id.split("/")
            name = parts[-1] if len(parts) > 1 else model_id
            author = parts[0] if len(parts) > 1 else ""

            name_item = QTableWidgetItem(name)
            name_item.setToolTip(model_id)
            self.results_table.setItem(row, 0, name_item)
            self.results_table.setItem(row, 1, QTableWidgetItem(author))
            self.results_table.setItem(row, 2, QTableWidgetItem(tr("download.size_loading")))

            downloads = model.get("downloads", 0)
            dl_item = QTableWidgetItem(f"{downloads:,}")
            dl_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.results_table.setItem(row, 3, dl_item)

            self.results_table.setItem(row, 4, self._action_item(enabled=True))
            self._row_repos[row] = {"repo": model_id, "file": None}

            repos.append((row, model_id))

        self.status_label.setText(tr("download.found").format(count=len(results)))

        # Fetch GGUF file lists, then expand one row per GGUF file.
        worker = _RepoSizeWorker(repos, self._hf_mirror, self._search_seq)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(lambda payload, s=self._search_seq: self._on_repo_sizes(s, payload))
        worker.failed.connect(self._on_search_error)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread._worker = worker
        thread.start()
        self._threads.append(thread)

    def _on_repo_sizes(self, seq: int, payload: list):
        if seq != self._search_seq:
            return
        files_by_idx = {idx: files for idx, _repo, files in payload}

        # Expand: one table row per GGUF file; repos without GGUF keep one row.
        # entry: (model_text, author, size_text, downloads|None, file_path|None, repo_id)
        expanded: list[tuple[str, str, str, int | None, str | None, str]] = []
        for idx, model in enumerate(self._search_results):
            model_id = model.get("id", "")
            parts = model_id.split("/")
            repo_name = parts[-1] if len(parts) > 1 else model_id
            author = parts[0] if len(parts) > 1 else ""
            downloads = model.get("downloads", 0)
            files = files_by_idx.get(idx)

            if files:
                first = True
                for path, size in sorted(files, key=lambda x: x[1]):
                    expanded.append((
                        path.split("/")[-1],
                        author if first else "",
                        self._fmt_file_size(size),
                        downloads if first else None,
                        path,
                        model_id,
                    ))
                    first = False
            else:
                # [] = genuinely no GGUF; None = fetch failed (allow fallback)
                size_text = tr("download.size_no_gguf") if files == [] else "-"
                expanded.append((repo_name, author, size_text, downloads, None, model_id))

        self._row_repos = {}
        table = self.results_table
        table.setUpdatesEnabled(False)
        table.setRowCount(len(expanded))
        n_files = 0
        for r, (text, author, size_text, downloads, file_path, repo_id) in enumerate(expanded):
            name_item = QTableWidgetItem(text)
            name_item.setToolTip(f"{repo_id}/{file_path}" if file_path else repo_id)
            table.setItem(r, 0, name_item)
            table.setItem(r, 1, QTableWidgetItem(author))

            size_item = QTableWidgetItem(size_text)
            size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(r, 2, size_item)

            if downloads is None:
                table.setItem(r, 3, QTableWidgetItem(""))
            else:
                dl_item = QTableWidgetItem(f"{downloads:,}")
                dl_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, 3, dl_item)

            self._row_repos[r] = {"repo": repo_id, "file": file_path}
            if file_path is not None:
                n_files += 1

            no_gguf = size_text == tr("download.size_no_gguf")
            table.setItem(r, 4, self._action_item(enabled=not no_gguf))

        table.setUpdatesEnabled(True)

        self.status_label.setText(
            tr("download.found_files").format(repos=len(self._search_results), files=n_files)
            if n_files else tr("download.found").format(count=len(self._search_results))
        )

    def _action_item(self, enabled: bool) -> QTableWidgetItem:
        item = QTableWidgetItem(tr("download.download") if enabled else "—")
        item.setTextAlignment(Qt.AlignCenter)
        if enabled:
            item.setForeground(QColor(c("green")))
            f = item.font()
            f.setBold(True)
            item.setFont(f)
            item.setData(Qt.UserRole, "download")
        else:
            item.setForeground(QColor(c("muted")))
        return item

    def _on_cell_clicked(self, row: int, col: int):
        if col != 4:
            return
        item = self.results_table.item(row, 4)
        if item is None or item.data(Qt.UserRole) != "download":
            return
        self._download_row(row)

    def _on_cell_entered(self, row: int, col: int):
        if col != 4:
            self.results_table.unsetCursor()
            return
        item = self.results_table.item(row, 4)
        if item is not None and item.data(Qt.UserRole) == "download":
            self.results_table.setCursor(Qt.PointingHandCursor)
        else:
            self.results_table.unsetCursor()


    def _download_row(self, row: int):
        info = self._row_repos.get(row)
        if not info:
            return
        repo_id = info["repo"]
        file_path = info["file"]
        if file_path is None:
            # Repo-level row (fetch failed): let the backend auto-resolve.
            self._start_download(repo_id)
            return
        url = f"{self._hf_mirror}/{repo_id}/resolve/main/{file_path}"
        self._start_download(url)

    def _on_search_error(self, err: str):
        self.status_label.setText(tr("download.search_failed").format(err=err))

    def _direct_download(self):
        spec = self.search_input.text().strip()
        if spec:
            self._start_download(spec)
