"""输入区 — 提示词面板、预设模板、发送/停止按钮状态与思考开关。

从 pages/chat.py 拆出。这里的方法只操作页面控件与 ui_config，不直接摸
chat_db / ChatStreamWorker；真正发请求的 _do_send 留在 façade。
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QTextEdit,
    QVBoxLayout, QWidget,
)

from lmloader.gui.i18n import tr
from lmloader.gui.styles import c, canvas_ink, card_ink, tint
from lmloader.gui.ui_config import load_ui_setting, save_ui_setting


class ChatComposerMixin:
    def _on_thinking_toggled(self, checked: bool):
        self._thinking_on = checked
        self._update_thinking_btn()

    def _update_send_button_state(self):
        if not hasattr(self, "send_btn"):
            return
        current_is_deleting = (
            self.current_conv_id is not None
            and 0 <= self.current_conv_id < len(self.conversations)
            and id(self.conversations[self.current_conv_id]) in self._deleting_conversations
        )
        # Role swap by streaming state, mirroring the download page's task rows:
        # idle -> "send" (accent), streaming -> "stop" (danger). Disabled only
        # while a conversation is being deleted.
        if self._is_streaming:
            self.send_btn.setText(tr("chat.stop"))
            self.send_btn.setProperty("danger", "true")
            self.send_btn.setEnabled(True)
            self.send_btn.setToolTip(tr("chat.stop_tip"))
        else:
            self.send_btn.setText(tr("chat.send"))
            self.send_btn.setProperty("danger", "false")
            self.send_btn.setEnabled(not current_is_deleting)
            self.send_btn.setToolTip("")
        # Re-polish so the QSS property selector above takes effect.
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)

    def _on_send_or_stop(self):
        """The send button doubles as the stop button while streaming."""
        if self._is_streaming:
            self._stop_stream()
        else:
            self._send_message()

    def _stop_stream(self):
        """Cancel the in-flight generation at the user's request."""
        worker = self._stream_worker
        if worker is not None:
            worker.stop()
        self._on_stream_finished(truncated=True, stopped=True)

    def _update_thinking_btn(self):
        btn = self.thinking_btn
        btn.setText(tr("chat.thinking_on") if self._thinking_on else tr("chat.thinking_off"))
        if self._thinking_on:
            btn.setStyleSheet(
                f"QPushButton {{ color: {c('accent')}; background: {c('accent_soft')};"
                f" border: 1px solid {c('accent_border')}; border-radius: 12px;"
                " padding: 3px 14px; font-size: 12px; font-weight: 600; }"
            )
            btn.setToolTip(tr("chat.thinking_on_tip"))
        else:
            btn.setStyleSheet(
                f"QPushButton {{ color: {canvas_ink('muted')}; background: transparent;"
                f" border: 1px solid {c('border')}; border-radius: 12px;"
                " padding: 3px 14px; font-size: 12px; }"
            )
            btn.setToolTip(tr("chat.thinking_off_tip"))

    # ------------------------------------------------------------ system prompt

    @staticmethod
    def _heading_qss() -> str:
        # Both headings sit on a canvas container, i.e. straight on the picture.
        return f"font-size: 16px; font-weight: 700; color: {canvas_ink('title')};"

    @staticmethod
    def _section_label_qss(on: str) -> str:
        return f"color: {card_ink(on, 'accent')}; font-size: 12px; font-weight: 600;"

    @staticmethod
    def _primary_btn_qss(danger: bool = False) -> str:
        qss = (
            f"QPushButton#primary {{ background-color: {c('accent')};"
            f" border-color: {c('accent')}; color: {c('on_accent')}; font-weight: 600; }}"
            f" QPushButton#primary:hover {{ background-color: {c('accent_hover')}; }}"
        )
        if danger:
            # Streaming state: the same button becomes the stop control. Without
            # it a runaway generation can only be ended by closing the app.
            qss += (
                f" QPushButton#primary[danger='true'] {{ background-color: {c('red')};"
                f" border-color: {c('red')}; color: {c('on_accent')}; font-weight: 600; }}"
                f" QPushButton#primary[danger='true']:hover {{ border-color: {c('red')}; }}"
            )
        return qss

    @staticmethod
    def _prompt_chip_qss() -> str:
        return (
            f"QPushButton {{ color: {canvas_ink('muted')}; background: transparent;"
            f" border: 1px solid {c('chip_border')}; border-radius: 12px;"
            " padding: 3px 12px; font-size: 12px; }"
            f" QPushButton:hover {{ color: {c('accent')}; background: {c('accent_soft')};"
            f" border-color: {c('accent_border')}; }}"
            f" QPushButton:checked {{ color: {c('accent')}; background: {c('accent_soft')};"
            f" border-color: {c('accent_border')}; }}"
            f' QPushButton[has="true"] {{ color: {c("green")};'
            f" border-color: {tint('green', 0x66 / 255)}; }}"
        )

    def _prompt_templates(self) -> list[tuple[str, str]]:
        return [
            (tr("chat.prompt_tpl1_name"), tr("chat.prompt_tpl1_body")),
            (tr("chat.prompt_tpl2_name"), tr("chat.prompt_tpl2_body")),
            (tr("chat.prompt_tpl3_name"), tr("chat.prompt_tpl3_body")),
        ]

    def _build_prompt_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("chatPromptPanel")
        self._bind_style(
            panel,
            lambda: f"QFrame#chatPromptPanel {{ background: {c('bg')};"
                    f" border: 1px solid {c('accent_border')}; border-radius: 10px; }}"
                    " QFrame#chatPromptPanel QLabel { background: transparent; }",
        )
        box = QVBoxLayout(panel)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel(tr("chat.prompt_title"))
        self._bind_style(title, lambda: self._section_label_qss(c('bg')))
        head.addWidget(title)

        self.prompt_scope = QComboBox()
        self.prompt_scope.setCursor(Qt.PointingHandCursor)
        self.prompt_scope.setToolTip(tr("chat.prompt_scope_tip"))
        self.prompt_scope.addItem(tr("chat.prompt_scope_conv"), "conv")
        self.prompt_scope.addItem(tr("chat.prompt_scope_global"), "global")
        self.prompt_scope.currentIndexChanged.connect(self._on_prompt_scope_changed)
        head.addWidget(self.prompt_scope)

        self.prompt_tpl = QComboBox()
        self.prompt_tpl.setCursor(Qt.PointingHandCursor)
        self.prompt_tpl.setToolTip(tr("chat.prompt_tpl_tip"))
        self.prompt_tpl.addItem(tr("chat.prompt_template"), "")
        for name, body in self._prompt_templates():
            self.prompt_tpl.addItem(name, body)
        self.prompt_tpl.activated.connect(self._on_template_chosen)
        head.addWidget(self.prompt_tpl)

        head.addStretch()
        clear_btn = QPushButton(tr("chat.prompt_clear"))
        clear_btn.setCursor(Qt.PointingHandCursor)
        self._bind_style(clear_btn, lambda: self._mini_action_qss(c('bg')))
        clear_btn.clicked.connect(self._clear_prompt)
        head.addWidget(clear_btn)
        close_btn = QPushButton(tr("chat.prompt_collapse"))
        close_btn.setCursor(Qt.PointingHandCursor)
        self._bind_style(close_btn, lambda: self._mini_action_qss(c('bg')))
        close_btn.clicked.connect(lambda: self.prompt_btn.setChecked(False))
        head.addWidget(close_btn)
        box.addLayout(head)

        self.prompt_box = QTextEdit()
        self.prompt_box.setObjectName("chatPromptBox")
        self.prompt_box.setPlaceholderText(tr("chat.prompt_placeholder"))
        self.prompt_box.setMinimumHeight(76)
        self.prompt_box.setMaximumHeight(150)
        self._bind_style(
            self.prompt_box,
            lambda: f"QTextEdit#chatPromptBox {{ background: {c('surface')};"
                    f" border: 1px solid {c('border')}; border-radius: 8px;"
                    f" color: {card_ink(c('surface'), 'fg')}; font-size: 13px; padding: 6px 8px; }}"
                    f" QTextEdit#chatPromptBox:focus {{ border-color: {c('accent')}; }}",
        )
        self.prompt_box.textChanged.connect(self._on_prompt_text_changed)
        box.addWidget(self.prompt_box)

        foot = QHBoxLayout()
        foot.setSpacing(10)
        self.prompt_count = QLabel("")
        self._bind_style(self.prompt_count,
                        lambda: f"color: {card_ink(c('bg'), 'fg')}; font-size: 11px;")
        foot.addWidget(self.prompt_count)
        self.prompt_state = QLabel("")
        self.prompt_state.setStyleSheet(f"color: {card_ink(c('bg'), 'muted')}; font-size: 11px;")
        foot.addWidget(self.prompt_state)
        foot.addStretch()
        hint = QLabel(tr("chat.prompt_inject_hint"))
        self._bind_style(hint, lambda: f"color: {card_ink(c('bg'), 'dim')}; font-size: 11px;")
        foot.addWidget(hint)
        box.addLayout(foot)

        panel.setVisible(False)
        return panel

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count for the footer: CJK ≈ 1 token/char, ASCII ≈ 4 chars/token."""
        if not text:
            return 0
        cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
        other = len(text) - cjk
        return cjk + max(1, other // 4) if other else cjk

    def _open_prompt_panel(self):
        self.prompt_btn.setChecked(True)
        self.prompt_box.setFocus()

    def _on_prompt_panel_toggled(self, checked: bool):
        if not hasattr(self, "_prompt_panel"):
            return
        self._prompt_panel.setVisible(checked)
        if checked:
            self._apply_scope_from_conv()
        self._refresh_prompt_ui()

    def _on_template_chosen(self, index: int):
        body = self.prompt_tpl.itemData(index)
        if body is None:
            return
        self.prompt_box.setPlainText(body)
        self.prompt_tpl.setCurrentIndex(0)

    def _clear_prompt(self):
        self.prompt_box.clear()
        self.prompt_box.setFocus()

    def _on_prompt_text_changed(self):
        if self._prompt_syncing:
            return
        conv = self._current_conv()
        if conv is not None:
            conv["system_prompt"] = self.prompt_box.toPlainText()
        self._refresh_prompt_ui()
        self._prompt_save_timer.start()

    def _on_prompt_scope_changed(self, _index: int):
        if self._prompt_syncing:
            return
        text = self.prompt_box.toPlainText()
        mode = self.prompt_scope.currentData()
        try:
            if mode == "global":
                save_ui_setting("system_prompt", text)
            elif str(load_ui_setting("system_prompt", "") or "") == text:
                # Only un-set the global default when it is this same text, so
                # switching back never clobbers an unrelated default.
                save_ui_setting("system_prompt", "")
        except Exception as exc:
            self._prompt_state_error(str(exc))
            return
        self._refresh_prompt_ui()

    def _prompt_state_error(self, err: str):
        self.prompt_state.setText(tr("chat.prompt_save_fail").format(err=err))
        self.prompt_state.setStyleSheet(f"color: {card_ink(c('bg'), 'warn')}; font-size: 11px;")

    def _apply_scope_from_conv(self):
        conv = self._current_conv()
        text = (conv or {}).get("system_prompt", "") if conv else ""
        glob = str(load_ui_setting("system_prompt", "") or "")
        idx = 1 if (text and glob and text.strip() == glob.strip()) else 0
        self._prompt_syncing = True
        self.prompt_scope.setCurrentIndex(idx)
        self._prompt_syncing = False

    def _apply_prompt_to_ui(self):
        """Reflect the current conversation's prompt into the panel and bar."""
        if not hasattr(self, "prompt_box"):
            return
        conv = self._current_conv()
        text = (conv or {}).get("system_prompt", "") if conv else ""
        self._prompt_syncing = True
        self.prompt_box.setPlainText(text)
        self._prompt_syncing = False
        self._apply_scope_from_conv()
        self._refresh_prompt_ui()

    def _refresh_prompt_ui(self):
        conv = self._current_conv()
        text = (conv or {}).get("system_prompt", "") if conv else ""
        if not self._prompt_syncing:
            text = self.prompt_box.toPlainText()
        has = bool(text.strip())
        mode = self.prompt_scope.currentData() or "conv"

        self.prompt_btn.setText(
            f"{tr('chat.prompt')} · {tr('chat.prompt_scope_global') if mode == 'global' else tr('chat.prompt_scope_conv')}"
            if has else tr("chat.prompt")
        )
        self.prompt_btn.setProperty("has", has)
        self.prompt_btn.style().unpolish(self.prompt_btn)
        self.prompt_btn.style().polish(self.prompt_btn)

        chars = len(text)
        self.prompt_count.setText(
            tr("chat.prompt_count").format(chars=chars, tok=self._estimate_tokens(text))
        )
        if not has:
            self.prompt_state.setText(tr("chat.prompt_state_none"))
            self.prompt_state.setStyleSheet(f"color: {card_ink(c('bg'), 'muted')}; font-size: 11px;")
        elif mode == "global":
            self.prompt_state.setText(tr("chat.prompt_state_global"))
            self.prompt_state.setStyleSheet(f"color: {card_ink(c('bg'), 'green')}; font-size: 11px;")
        else:
            self.prompt_state.setText(tr("chat.prompt_state_conv"))
            self.prompt_state.setStyleSheet(f"color: {card_ink(c('bg'), 'muted')}; font-size: 11px;")

        self.prompt_bar.setVisible(has)
        if has:
            first = text.strip().splitlines()[0]
            avail = max(60, self.prompt_bar_preview.width() or self.prompt_bar.width() - 190)
            fm = self.prompt_bar_preview.fontMetrics()
            self.prompt_bar_preview.setText(
                fm.elidedText(first, Qt.TextElideMode.ElideRight, avail)
            )

    @staticmethod
    def _chip_btn_qss() -> str:
        return (
            f"QPushButton {{ color: {canvas_ink('muted')}; background: transparent;"
            f" border: 1px solid {c('chip_border')}; border-radius: 12px;"
            " padding: 3px 12px; font-size: 12px; }"
            f" QPushButton:hover {{ color: {c('accent')}; background: {c('accent_soft')};"
            f" border-color: {c('accent_border')}; }}"
        )

    @staticmethod
    def _model_combo_qss() -> str:
        return (
            f"QComboBox#chatModelCombo {{ color: {card_ink(c('surface'), 'fg')}; background: {c('surface')};"
            f" border: 1px solid {c('chip_border')}; border-radius: 12px;"
            " padding: 3px 10px; font-size: 12px; }"
            f" QComboBox#chatModelCombo:hover {{ border-color: {c('accent_border')}; }}"
            f" QComboBox#chatModelCombo::drop-down {{ border: none; width: 18px; }}"
            f" QComboBox#chatModelCombo QAbstractItemView {{"
            f" background: {c('surface')}; color: {c('fg')};"
            f" border: 1px solid {c('border')}; selection-background-color: {c('accent_soft')};"
            f" selection-color: {c('fg')}; }}"
        )

    @staticmethod
    def _icon_btn_qss() -> str:
        return (
            f"QPushButton {{ color: {canvas_ink('muted')}; background: transparent;"
            f" border: 1px solid {c('chip_border')}; border-radius: 8px;"
            " padding: 0; min-height: 0; font-size: 14px; font-weight: 700; }"
            f" QPushButton:hover {{ color: {c('accent')}; background: {c('accent_soft')};"
            f" border-color: {c('accent_border')}; }}"
        )

    @staticmethod
    def _mini_action_qss(on: str) -> str:
        return (
            f"QPushButton {{ color: {card_ink(on, 'muted')}; background: transparent;"
            " border: none; border-radius: 6px;"
            " padding: 2px 6px; min-height: 0; font-size: 11px; }"
            f" QPushButton:hover {{ color: {c('accent')}; background: {c('accent_soft')}; }}"
        )
