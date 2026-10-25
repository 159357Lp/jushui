"""事件流：2s 轮询、级别过滤、终端渲染与工具栏动作。

从 pages/logs.py 拆出。日志行的颜色是建行时烘进 HTML 的，所以换主题的
retheme() 留在 façade 里统一清空重来；本模块只负责"拿到事件之后怎么显示"。
"""

import datetime
import html as html_lib

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication, QTextCursor
from PySide6.QtWidgets import QMessageBox

from lmloader.gui.api_client import run_in_thread
from lmloader.gui.i18n import tr
from lmloader.gui.pages.logs_shared import _level_style, _source_color
from lmloader.gui.styles import c


class LogsStreamMixin:

    def _refresh_server(self):
        if self._refreshing:
            return
        self._refreshing = True
        level = self._current_level()
        since = self._last_id

        def fetch():
            running = self.api.health()
            loaded = self.api.get_loaded_models()
            events = self.api.get_events(since_id=since, level=level)
            return running, loaded, events

        def on_result(result):
            self._refreshing = False
            self._refresh_thread = None
            if level != self._current_level():
                self._last_id = 0
                QTimer.singleShot(0, self._refresh_server)
                return
            running, loaded, events = result
            signature = (
                running,
                tuple(
                    (
                        item.get("model", {}).get("name"),
                        item.get("port"),
                        item.get("pid"),
                        item.get("engine_slot"),
                    )
                    for item in loaded
                ),
            )
            if signature != self._loaded_signature:
                self._render_server(loaded, running)
                self._loaded_signature = signature

            evs = events.get("events", [])
            sb = self.log_view.verticalScrollBar()
            stick = sb.value() >= sb.maximum() - 4  # user is tailing
            if evs:
                rows = [self._format_event(ev) for ev in evs]
                self.log_view.appendHtml("<br>".join(rows))
                self._event_count += len(evs)
            if evs:
                self._last_id = events.get("last_id", self._last_id)
            if not self._paused and evs and stick:
                self._scroll_to_end()
            self.count_label.setText(tr("logs.event_count").format(count=self._event_count))

        def on_error(err):
            self._refreshing = False
            self._refresh_thread = None
            self.count_label.setText(tr("logs.error_prefix").format(err=err))

        self._refresh_thread = run_in_thread(fetch, on_result, on_error)

    # ---------------------------------------------------------------- logs

    def _current_level(self) -> str:
        return self.filter_combo.currentData()

    def _format_event(self, ev: dict) -> str:
        level = ev.get("level", "info")
        ts = datetime.datetime.fromtimestamp(ev.get("ts", 0)).strftime("%H:%M:%S")
        source = ev.get("source", "")
        message = html_lib.escape(str(ev.get("message", "")))
        # preserve JSON indentation / blank lines
        message = message.replace("  ", "&nbsp;&nbsp;").replace("\n", "<br>")

        level_color, level_text = _level_style(level)
        src_color = _source_color(source)
        if level == "error":
            msg_color = c("red")
        elif source == "timing":
            msg_color = _source_color("timing")
        else:
            msg_color = c("log_fg")
        prefix = "⚡ " if source == "timing" else ""
        row = (
            f'<span style="color:{c("muted")};">{ts}</span>&nbsp;&nbsp;'
            f'<span style="color:{level_color};font-weight:600;">[{level_text}]</span>&nbsp;&nbsp;'
            f'<span style="color:{src_color};">{html_lib.escape(source)}</span>&nbsp;&nbsp;'
            f'<span style="color:{msg_color};font-weight:{700 if source == "timing" else 400};">'
            f'{prefix}{message}</span>'
        )
        return row

    def _scroll_to_end(self):
        self.log_view.moveCursor(QTextCursor.End)
        sb = self.log_view.verticalScrollBar()

        def _roll():
            sb.setValue(sb.maximum())

        QTimer.singleShot(0, _roll)
        QTimer.singleShot(150, _roll)

    # ---------------------------------------------------------------- actions

    def _on_filter_changed(self, _idx: int):
        self.log_view.clear()
        self._last_id = 0
        self._event_count = 0
        self._refresh_server()

    def _on_pause_toggled(self, checked: bool):
        self._paused = checked
        self.pause_btn.setText(tr("logs.resume") if checked else tr("logs.pause"))

    def _copy_all(self):
        """Copy the whole terminal buffer as plain text."""
        text = self.log_view.toPlainText()
        if text.strip():
            QGuiApplication.clipboard().setText(text)
            self.copy_all_btn.setText(tr("logs.copied"))
            QTimer.singleShot(1200, lambda: self.copy_all_btn.setText(tr("logs.copy_all")))

    def _clear(self):
        reply = QMessageBox.question(
            self, tr("logs.clear_confirm_title"), tr("logs.clear_confirm_msg"),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        def do_clear():
            return self.api.clear_events()

        def on_result(_r):
            self.log_view.clear()
            self._last_id = 0
            self._event_count = 0
            self.count_label.setText(tr("logs.cleared"))

        def on_error(err):
            self.count_label.setText(tr("logs.error_prefix").format(err=err))

        t = run_in_thread(do_clear, on_result, on_error)
        self._threads.append(t)
