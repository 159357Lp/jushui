"""下载任务的生命周期：每个任务的容器、进度、停止与清理。

从 pages/download.py 拆出。一条任务 = 一个容器 QWidget，删除整条就删一个 widget；
三个散件拼进布局的写法会让"清掉这一条"牵动后面所有行。停止/清理共用一颗按钮，
按**按钮当前的字**分派，而不是按 ``worker.stopped`` —— 后者只表示"用户按过停止"，
自己跑完的任务它仍是 False，用它会掉进停止分支，这就是"清除没反应"那次事故。
"""

import httpx
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QProgressBar,
)

from lmloader.gui.i18n import tr
from lmloader.gui.pages.download_workers import _DownloadWorker
from lmloader.gui.styles import c

class DownloadTasksMixin:

    def _start_download(self, repo_or_spec: str, endpoint: str = "/api/pull",
                        extra_params: dict | None = None):
        # Each task lives in its own container so it can be removed as one
        # unit later; adding three loose items per task makes precise removal
        # impossible without shifting every following row.
        container = QWidget()
        row = QVBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 6)
        row.setSpacing(4)

        label = QLabel(tr("download.downloading").format(spec=repo_or_spec))
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        detail = QLabel(tr("download.starting"))

        # One button, two roles: Stop while running, Clear once terminal.
        # A finished row that cannot be removed piles up at the bottom of the
        # page forever, which is what the user reported.
        action_btn = QPushButton(tr("download.ollama_stop"))
        action_btn.setObjectName("danger")
        action_btn.setFixedWidth(72)
        action_btn.setToolTip(tr("download.stop_tip"))

        detail_row = QHBoxLayout()
        detail_row.setContentsMargins(0, 0, 0, 0)
        detail_row.addWidget(detail, 1)
        detail_row.addWidget(action_btn, 0, Qt.AlignRight)

        row.addWidget(label)
        row.addWidget(bar)
        row.addLayout(detail_row)

        self.progress_area.addWidget(container)

        worker = _DownloadWorker(self.api.base_url, repo_or_spec, endpoint, extra_params)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)

        widgets = [label, bar, detail, action_btn, container]
        self._dl_widgets[worker] = widgets
        # Bound-method callbacks run on the main thread (queued connections).
        worker.progress_updated.connect(self._on_dl_progress)
        worker.finished_ok.connect(self._on_dl_done)
        worker.failed.connect(self._on_dl_failed)
        worker.cancelled.connect(self._on_dl_cancelled)

        worker.finished_ok.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.cancelled.connect(thread.quit)

        action_btn.clicked.connect(
            lambda _=False, w=worker, b=action_btn: self._on_task_action(w, b))

        def _release_thread():  # keep wrappers alive until thread exits (crash fix)
            worker._thread = None
            thread._worker = None

        thread.finished.connect(_release_thread)
        thread.finished.connect(thread.deleteLater)

        # Mutual refs prevent GC from deleting the running C++ QThread.
        worker._thread = thread
        thread._worker = worker
        thread.start()

    def _on_task_action(self, worker, btn: QPushButton):
        """Dispatch on the button's current role.

        The role is read from the button's own text, NOT from worker.stopped:
        `stopped` only means "the user pressed Stop", so a task that finished
        on its own still reports False and a Clear click would fall through
        to the stop branch and do nothing.
        """
        if btn.text() in (tr("download.ollama_stop"), tr("download.stopping")):
            self._stop_download(worker, btn)
        else:
            self._remove_task_row(worker, btn)

    def _remove_task_row(self, worker, btn: QPushButton):
        """Delete a finished task's whole row from the progress area.

        Each task owns one container QWidget holding its label / bar / detail
        / button, so removing the container removes exactly that row. Removing
        the individual layout items instead would either leave invisible gaps
        (removeWidget keeps the QLayoutItem) or, once takeAt() is involved,
        shift every following row.
        """
        widgets = self._dl_widgets.pop(worker, None)
        self._finished_workers.pop(worker, None)
        if not widgets:
            return
        container = widgets[4] if len(widgets) > 4 else None
        if container is None:
            return
        self.progress_area.removeWidget(container)
        container.setParent(None)
        container.deleteLater()

    def clear_finished_tasks(self):
        """Remove every task row that reached a terminal state.

        Tracked by the page: worker.stopped only means "the user pressed
        Stop", so a task that completed or failed on its own must be tracked
        separately or bulk-clear would leave those rows behind.
        """
        for worker in list(self._dl_widgets):
            if self._finished_workers.get(worker):
                self._remove_task_row(worker, None)

    def _stop_download(self, worker, btn: QPushButton):
        """Stop button handler (main thread)."""
        if btn is not None:
            btn.setEnabled(False)
            btn.setText(tr("download.stopping"))
        worker.stop()
        # Tell the backend too, so the in-flight .part is removed and a CLI
        # pull gets its subprocess terminated. Fire-and-forget: the local
        # stream is already closing, this only needs to land eventually.
        mode = worker._params.get("mode", "builtin")
        try:
            httpx.post(
                f"{self.api.base_url}/api/ollama/pull/cancel",
                params={"name": worker._spec, "mode": mode},
                timeout=5.0,
                headers=self.api._headers(),
            )
        except Exception:  # noqa: BLE001
            # The backend may not be reachable (already shutting down) — the
            # local stream close above still stops the UI-side download.
            pass

    def _on_dl_progress(self, progress: int, detail_text: str):  # main thread
        worker = self.sender()
        widgets = self._dl_widgets.get(worker)
        if widgets:
            _, bar, detail = widgets[0], widgets[1], widgets[2]
            bar.setValue(int(progress))
            detail.setText(detail_text)

    def _mark_finished(self, worker, widgets, tone: str) -> None:
        """Terminal state: the button stops being 'Stop' and becomes 'Clear'.

        A failed or cancelled row is exactly as removable as a successful one
        — leaving it enabled-but-dead was the bug the user hit.

        The worker is passed in rather than read from self.sender(): the
        latter is None whenever this is called outside a Qt signal (tests,
        programmatic retries), which would silently skip the bookkeeping.
        """
        if worker is not None:
            self._finished_workers[worker] = True
        btn = widgets[3] if len(widgets) > 3 else None
        if btn is None:
            return
        btn.setText(tr("download.clear_task"))
        btn.setToolTip(tr("download.clear_task_tip"))
        btn.setObjectName("" if tone == "green" else "danger")
        btn.setEnabled(True)

    def _on_dl_done(self, path: str):  # main thread
        worker = self.sender()
        widgets = self._dl_widgets.get(worker)
        if widgets:
            label, bar, detail = widgets[0], widgets[1], widgets[2]
            bar.setValue(100)
            detail.setText(tr("download.completed").format(path=path))
            label.setStyleSheet(f"color: {c('green')};")
            self._mark_finished(worker, widgets, "green")

    def _on_dl_failed(self, err: str):  # main thread
        worker = self.sender()
        widgets = self._dl_widgets.get(worker)
        if widgets:
            label, detail = widgets[0], widgets[2]
            detail.setText(tr("download.error").format(err=err))
            label.setStyleSheet(f"color: {c('red')};")
            self._mark_finished(worker, widgets, "red")

    def _on_dl_cancelled(self):  # main thread
        worker = self.sender()
        widgets = self._dl_widgets.get(worker)
        if widgets:
            label, detail = widgets[0], widgets[2]
            detail.setText(tr("download.cancelled"))
            label.setStyleSheet(f"color: {c('muted')};")
            self._mark_finished(worker, widgets, "muted")
