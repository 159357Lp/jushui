"""服务面板：状态行、已加载模型行、可复制的调用地址。

从 pages/logs.py 拆出。这一半只关心"现在服务上有什么、地址是什么"，事件流在
pages/logs_stream.py。模型卡换字段时只动本模块，日志过滤/格式化不碰它。
"""

from PySide6.QtCore import Qt, QSize, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QLabel, QFrame

from lmloader.gui.api_client import run_in_thread
from lmloader.gui.icons import eye_icon
from lmloader.gui.i18n import tr
from lmloader.gui.pages.logs_shared import (
    _CHAT_ENDPOINTS, _endpoints_for, _primary_path, _fmt_gb, _source_color,
)
from lmloader.gui.styles import c, tint


class LogsServerMixin:

    def _render_server(self, loaded: list[dict], running: bool = True):
        # clear previous rows
        while self.loaded_box.count():
            item = self.loaded_box.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        while self.ep_box.count():
            item = self.ep_box.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        if not loaded:
            if running:
                # 服务在跑、只是没模型驻留——这是"就绪待命"，不是故障。
                # 客户端此时已经能调 /v1，模型会在首个请求里按需加载。
                self.status_dot.setStyleSheet(f"color: {c('green')}; font-size: 16px;")
                self.status_label.setText(tr("logs.server_ready"))
                self.status_label.setStyleSheet(
                    f"font-size: 14px; font-weight: 600; color: {c('green')};"
                )
                hint = QLabel(tr("logs.server_ready_hint"))
                hint.setWordWrap(True)
                hint.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
                self.loaded_box.addWidget(hint)

                # 端点不依赖已加载模型：地址与路径现在就有效，模型是懒加载的。
                self.ep_box.addWidget(self._build_base_url_row())
                self.ep_box.addWidget(self._build_generic_endpoint_row())
                return

            self.status_dot.setStyleSheet(f"color: {c('dim')}; font-size: 16px;")
            self.status_label.setText(tr("logs.server_stopped"))
            self.status_label.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {c('muted')};")

            empty = QLabel(tr("logs.no_models_loaded"))
            empty.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
            self.loaded_box.addWidget(empty)

            # The base address is valid with nothing loaded — clients configure
            # it before the first model is up.
            self.ep_box.addWidget(self._build_base_url_row())
            ep_empty = QLabel(tr("logs.endpoints_empty"))
            ep_empty.setStyleSheet(f"color: {c('dim')}; font-size: 12px;")
            self.ep_box.addWidget(ep_empty)
            return

        self.status_dot.setStyleSheet(f"color: {c('green')}; font-size: 16px;")
        self.status_label.setText(tr("logs.server_running"))
        self.status_label.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {c('green')};")

        for item in loaded:
            self.loaded_box.addWidget(self._build_loaded_row(item))

        self.ep_box.addWidget(self._build_base_url_row())
        for item in loaded:
            self.ep_box.addWidget(self._build_api_base_row(item))
            self.ep_box.addWidget(self._build_endpoint_row(item))

    def _copy_feedback(self, button: QPushButton, text: str):
        QGuiApplication.clipboard().setText(text)
        old = button.text()
        button.setText(tr("logs.copied"))
        button.setEnabled(False)
        QTimer.singleShot(1200, lambda: (button.setText(old), button.setEnabled(True)))

    def _build_base_url_row(self) -> QFrame:
        """The address a client's "Base URL" box wants — no endpoint suffix.

        This row exists because of a real mis-fill: a full call URL
        (``…/v1/systemone``) got pasted into 织澜's Base URL field, that client
        then appended its own ``/models`` and got a 404. The two addresses look
        alike and do different jobs, so both are shown and labelled.
        """
        base = self.api.base_url.rstrip("/") + "/v1"
        row = self._highlight_row()
        lay = row.layout()

        tag = QLabel(tr("logs.base_url"))
        tag.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
        lay.addWidget(tag, 0, Qt.AlignVCenter)

        url = QLabel(base)
        url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        url.setToolTip(tr("logs.base_url_tip"))
        url.setStyleSheet(
            f"color: {c('title')}; font-size: 14px; font-weight: 700;"
            "font-family: Consolas, monospace;"
        )
        lay.addWidget(url, 1, Qt.AlignVCenter)
        self._wire_copy(row, base, lay)
        return row

    def _highlight_row(self) -> QFrame:
        """A card-styled row the user can click anywhere to copy."""
        row = QFrame()
        row.setObjectName("apiBase")
        row.setCursor(Qt.PointingHandCursor)
        row.setToolTip(tr("logs.click_to_copy"))
        row.setStyleSheet(
            f"#apiBase {{ background-color: {c('accent_soft')}; border: 1px solid {c('accent_border')};"
            " border-radius: 10px; }"
            f"#apiBase:hover {{ background-color: {c('accent_hover')}; }}"
        )
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)
        return row

    def _wire_copy(self, row: QFrame, payload: str, lay: QHBoxLayout) -> None:
        """Add the copy button and make the whole row copy the same text."""
        copy = QPushButton(tr("logs.copy"))
        copy.setFixedWidth(60)
        copy.clicked.connect(lambda checked=False, b=copy: self._copy_feedback(b, payload))
        lay.addWidget(copy, 0, Qt.AlignVCenter)
        row.mousePressEvent = lambda _ev=None, b=copy: self._copy_feedback(b, payload)

    def _decision_badge(self) -> QLabel:
        """The pill that says "this one is not a chat model"."""
        badge = QLabel(tr("logs.decision_badge"))
        badge.setToolTip(tr("logs.decision_badge_tip"))
        badge.setStyleSheet(
            f"color: {c('warn')}; background: {tint('warn', 0.16, 'surface_hover')};"
            f" border: 1px solid {tint('warn', 0.4, 'surface_hover')};"
            " border-radius: 8px; padding: 2px 8px;"
            " font-size: 11px; font-weight: 700;"
        )
        return badge

    def _build_api_base_row(self, item: dict) -> QFrame:
        """The URL to actually call — one click copies model + endpoint.

        It used to print the engine's own ``:port`` base, which is the raw
        llama-server behind the proxy: copying it silently skips 掬水's JIT load,
        the idle/pin rules and the decision-model refusal. The proxy base plus
        the endpoint this model actually serves is what a caller needs; the
        engine port stays visible, de-emphasised, for debugging.
        """
        port = item.get("port", "?")
        path = _primary_path(item)
        call_url = f"{self.api.base_url}{path}"

        row = self._highlight_row()
        lay = row.layout()

        tag = QLabel(tr("logs.call_url"))
        tag.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
        lay.addWidget(tag, 0, Qt.AlignVCenter)

        name = QLabel(str((item.get("model") or {}).get("name", "?")))
        name.setStyleSheet(f"color: {c('title')}; font-size: 12px; font-weight: 600;")
        lay.addWidget(name, 0, Qt.AlignVCenter)

        if item.get("is_decision_model"):
            lay.addWidget(self._decision_badge(), 0, Qt.AlignVCenter)

        url = QLabel(call_url)
        url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        url.setStyleSheet(
            f"color: {c('title')}; font-size: 14px; font-weight: 700;"
            "font-family: Consolas, monospace;"
        )
        lay.addWidget(url, 1, Qt.AlignVCenter)

        direct = QLabel(tr("logs.engine_direct").format(port=port))
        direct.setStyleSheet(f"color: {c('muted')}; font-size: 11px;")
        direct.setToolTip(tr("logs.engine_direct_tip"))
        lay.addWidget(direct, 0, Qt.AlignVCenter)

        self._wire_copy(row, call_url, lay)
        return row

    def _build_loaded_row(self, item: dict) -> QFrame:
        model = item.get("model", {})
        name = model.get("name", "?")
        size = _fmt_gb(model.get("size", 0))
        port = item.get("port", "?")
        slot = item.get("engine_slot", "?")
        vision = item.get("mmproj")

        row = QFrame()
        row.setObjectName("serverRow")
        row.setStyleSheet(
            f"#serverRow {{ background-color: {c('surface_hover')}; border: 1px solid {c('border')};"
            " border-radius: 10px; }"
        )
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)

        ready = QLabel("READY")
        ready.setStyleSheet(
            f"color: {c('green')}; background: {c('green_bg')}; border-radius: 8px;"
            "padding: 2px 8px; font-size: 11px; font-weight: 700;"
        )
        lay.addWidget(ready, 0, Qt.AlignVCenter)

        if item.get("is_decision_model"):
            lay.addWidget(self._decision_badge(), 0, Qt.AlignVCenter)

        name_lbl = QLabel(self._model_row_text(name, item.get("metrics")))
        name_lbl.setTextFormat(Qt.RichText)
        name_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {c('title')};")
        lay.addWidget(name_lbl, 1, Qt.AlignVCenter)

        meta = QLabel(f"{slot} :{port}")
        meta.setStyleSheet(f"color: {c('accent')}; font-size: 12px;")
        lay.addWidget(meta, 0, Qt.AlignVCenter)

        if vision:
            v = QPushButton()
            v.setIcon(eye_icon(c("green")))
            v.setFixedSize(22, 20)
            v.setIconSize(QSize(16, 16))
            v.setToolTip(tr("logs.vision_on"))
            v.setStyleSheet("background: transparent; border: none;")
            lay.addWidget(v, 0, Qt.AlignVCenter)
            vtxt = QLabel(tr("logs.vision"))
            vtxt.setStyleSheet(f"color: {c('green')}; font-size: 11px;")
            lay.addWidget(vtxt, 0, Qt.AlignVCenter)

        size_lbl = QLabel(size)
        size_lbl.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
        lay.addWidget(size_lbl, 0, Qt.AlignVCenter)

        eject = QPushButton(tr("logs.eject"))
        eject.setObjectName("danger")
        eject.clicked.connect(lambda checked=False, n=name: self._unload(n))
        lay.addWidget(eject, 0, Qt.AlignVCenter)

        return row

    def _model_row_text(self, name: str, metrics: dict | None) -> str:
        """Model name with a live tg / MTP-acceptance stats sub-line."""
        import html as _h
        title = _h.escape(name)
        if not metrics:
            return title
        bits = []
        tg = metrics.get("tg")
        if tg:
            bits.append(tr("logs.metric_tg").format(tg=f"{float(tg):.1f}"))
        acc = metrics.get("acceptance")
        if acc is not None:
            bits.append(tr("logs.metric_mtp").format(pct=f"{float(acc) * 100:.0f}"))
        if not bits:
            return title
        sub = " · ".join(bits)
        return (
            f"{title}<br>"
            f'<span style="font-size:11px;font-weight:500;color:{_source_color("timing")};">'
            f"⚡ {sub}</span>"
        )

    def _build_generic_endpoint_row(self) -> QFrame:
        """Endpoint list for the "server up, no model resident" state.

        These URLs do not depend on a loaded model — the first call loads it.
        Showing them here is the whole point: a client can be configured before
        anything is warm, exactly like Ollama.
        """
        base = self.api.base_url
        row = QFrame()
        row.setCursor(Qt.PointingHandCursor)
        row.setToolTip(tr("logs.click_to_copy"))
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 2, 10, 2)
        lay.setSpacing(10)

        for method, path in _CHAT_ENDPOINTS:
            m = QLabel(method)
            m.setFixedWidth(44)
            m.setStyleSheet(
                f"color: {c('accent')}; font-weight: 700; font-size: 11px;"
                "font-family: Consolas, monospace;"
            )
            lay.addWidget(m, 0, Qt.AlignVCenter)
            url = QLabel(f"{base}{path}")
            url.setStyleSheet(
                f"color: {c('muted')}; font-size: 11px; font-family: Consolas, monospace;"
            )
            lay.addWidget(url, 1, Qt.AlignVCenter)

        copy = QPushButton(tr("logs.copy"))
        copy.setFixedWidth(52)
        full = f"{base}/v1/chat/completions"
        copy.clicked.connect(lambda checked=False, b=full: self._copy_feedback(copy, b))
        lay.addWidget(copy, 0, Qt.AlignVCenter)
        row.mousePressEvent = lambda _ev=None: self._copy_feedback(copy, full)
        return row

    def _build_endpoint_row(self, item: dict) -> QFrame:
        # Same reason as the call URL above: these are addresses to paste into a
        # client, so they go through the proxy, not the engine's private port.
        base = self.api.base_url
        row = QFrame()
        row.setCursor(Qt.PointingHandCursor)
        row.setToolTip(tr("logs.click_to_copy"))
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 2, 10, 2)
        lay.setSpacing(10)

        for method, path in _endpoints_for(item):
            m = QLabel(method)
            m.setFixedWidth(44)
            m.setStyleSheet(
                f"color: {c('accent')}; font-weight: 700; font-size: 11px;"
                "font-family: Consolas, monospace;"
            )
            lay.addWidget(m, 0, Qt.AlignVCenter)
            url = QLabel(f"{base}{path}")
            url.setStyleSheet(
                f"color: {c('muted')}; font-size: 11px; font-family: Consolas, monospace;"
            )
            lay.addWidget(url, 1, Qt.AlignVCenter)

        copy = QPushButton(tr("logs.copy"))
        copy.setFixedWidth(52)
        full = f"{base}{_primary_path(item)}"
        copy.clicked.connect(lambda checked=False, b=full: self._copy_feedback(copy, b))
        lay.addWidget(copy, 0, Qt.AlignVCenter)

        def _row_copy(_ev=None):
            self._copy_feedback(copy, full)

        row.mousePressEvent = _row_copy
        return row

    def _unload(self, model_name: str):
        def do_unload():
            return self.api.unload_model(model_name)

        def on_result(_r):
            self._refresh_server()

        def on_error(err):
            self.count_label.setText(tr("logs.error_prefix").format(err=err))

        t = run_in_thread(do_unload, on_result, on_error)
        self._threads.append(t)
