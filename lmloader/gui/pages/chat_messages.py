"""消息渲染 — 气泡、推理块、操作行、Markdown 与滚动钉底。

从 pages/chat.py 拆出：这一组方法只读会话数据并画控件，不碰发送线程和
chat_db。ChatPage 通过 ChatMessageViewMixin 继承它们；`self` 仍是同一个
页面对象，状态（_message_rows / _style_bindings）留在 ChatPage 里。
"""

import re
from pathlib import Path

from PySide6.QtCore import Qt, QSize, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics, QIcon
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox,
    QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from lmloader.gui.i18n import tr
from lmloader.gui.icons import copy_icon, download_icon
from lmloader.gui.styles import c, canvas_ink, card_ink


class ChatMessageViewMixin:
    _CODE_EXTENSIONS = {
        "python": ".py", "py": ".py", "py3": ".py",
        "javascript": ".js", "js": ".js", "jsx": ".jsx",
        "typescript": ".ts", "ts": ".ts", "tsx": ".tsx",
        "json": ".json", "jsonc": ".jsonc",
        "yaml": ".yml", "yml": ".yml", "toml": ".toml",
        "html": ".html", "css": ".css", "scss": ".scss",
        "sql": ".sql", "bash": ".sh", "shell": ".sh", "sh": ".sh",
        "zsh": ".sh", "powershell": ".ps1", "pwsh": ".ps1",
        "bat": ".bat", "cmd": ".bat",
        "c": ".c", "h": ".h", "cpp": ".cpp", "c++": ".cpp",
        "cxx": ".cpp", "cc": ".cpp", "hpp": ".hpp",
        "csharp": ".cs", "c#": ".cs", "cs": ".cs",
        "java": ".java", "go": ".go", "golang": ".go",
        "rust": ".rs", "ruby": ".rb", "php": ".php",
        "swift": ".swift", "kotlin": ".kt", "scala": ".scala",
        "lua": ".lua", "r": ".r", "perl": ".pl", "dart": ".dart",
        "vue": ".vue", "svelte": ".svelte", "xml": ".xml",
        "markdown": ".md", "md": ".md", "text": ".txt",
        "txt": ".txt", "plaintext": ".txt", "ini": ".ini",
        "cfg": ".cfg", "conf": ".conf", "makefile": ".mk",
        "cmake": ".cmake", "graphql": ".graphql", "proto": ".proto",
    }
    _CODE_LABELS = {
        "python": "Python", "javascript": "JavaScript", "typescript": "TypeScript",
        "json": "JSON", "yaml": "YAML", "html": "HTML", "css": "CSS",
        "sql": "SQL", "bash": "Shell", "shell": "Shell", "sh": "Shell",
        "powershell": "PowerShell", "pwsh": "PowerShell",
        "cpp": "C++", "c++": "C++", "csharp": "C#", "c#": "C#",
        "markdown": "Markdown", "md": "Markdown", "text": "Text",
    }
    _FENCED_CODE_RE = re.compile(
        r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\r\n`]*)\r?\n"
        r"(?P<code>.*?)(?:^[ \t]*(?P=fence)[ \t]*(?=\r?\n|$)|\Z)",
        re.MULTILINE | re.DOTALL,
    )

    # ------------------------------------------------------- copy / save text

    def _copy_text(self, text: str):
        QApplication.clipboard().setText(text)
        if hasattr(self, "_toast_label"):
            self._toast(tr("chat.copied"))

    @classmethod
    def _split_code_blocks(cls, text: str) -> list[tuple[str, str, str]]:
        text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        segments: list[tuple[str, str, str]] = []
        cursor = 0
        for match in cls._FENCED_CODE_RE.finditer(text):
            if match.start() > cursor:
                segments.append(("text", "", text[cursor:match.start()]))
            info = match.group("info").strip()
            language = info.split(None, 1)[0].lower() if info else ""
            segments.append(("code", language, match.group("code")))
            cursor = match.end()
        if cursor < len(text) or not segments:
            segments.append(("text", "", text[cursor:]))
        return segments

    @classmethod
    def _code_extension(cls, language: str) -> str:
        return cls._CODE_EXTENSIONS.get((language or "").lower(), ".txt")

    @classmethod
    def _code_label(cls, language: str) -> str:
        language = (language or "").lower()
        return cls._CODE_LABELS.get(language, language.upper() if language else tr("chat.code"))

    @classmethod
    def _markdown_to_plain(cls, text: str) -> str:
        parts: list[str] = []
        for kind, _language, content in cls._split_code_blocks(text):
            if kind == "code":
                parts.append(content.rstrip("\n"))
                continue
            content = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", content)
            content = re.sub(r"(?m)^[ \t]*[-*+][ \t]+", "", content)
            content = re.sub(r"(?m)^[ \t]*>[ \t]?", "", content)
            content = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", content)
            content = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", content)
            content = re.sub(r"\*\*(.+?)\*\*", r"\1", content)
            content = re.sub(r"__(.+?)__", r"\1", content)
            content = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", content)
            content = re.sub(r"`([^`\n]+)`", r"\1", content)
            parts.append(content.strip("\n"))
        return "\n\n".join(part for part in parts if part)

    @staticmethod
    def _with_default_extension(path: str, extension: str) -> str:
        return path if Path(path).suffix else path + extension

    def _save_text(self, text: str, default_name: str, language: str | None = None):
        if not text.strip():
            QMessageBox.information(self, tr("chat.save"), tr("chat.nothing_to_save"))
            return
        is_code = language is not None
        if is_code:
            extension = self._code_extension(language)
            label = self._code_label(language)
            file_filter = f"{label} (*{extension});;All files (*)"
        else:
            extension = Path(default_name).suffix.lower() or ".md"
            if extension == ".txt":
                file_filter = "Text (*.txt);;Markdown (*.md);;All files (*)"
            else:
                file_filter = "Markdown (*.md);;Text (*.txt);;All files (*)"
        path, selected_filter = QFileDialog.getSaveFileName(
            self, tr("chat.save_title"), default_name, file_filter,
        )
        if not path:
            return
        if not is_code and selected_filter.startswith("Text"):
            extension = ".txt"
        path = self._with_default_extension(path, extension)
        plain = not is_code and (
            selected_filter.startswith("Text") or Path(path).suffix.lower() == ".txt"
        )
        if plain:
            text = self._markdown_to_plain(text)
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        except Exception as exc:
            QMessageBox.warning(
                self, tr("chat.save"), tr("chat.save_failed").format(err=exc)
            )
            return
        self._toast(tr("chat.save_done").format(path=path))

    def _create_code_card(self, code: str, language: str, index: int) -> QFrame:
        card = QFrame()
        card.setObjectName("codeCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 5, 8, 5)
        header_layout.setSpacing(3)
        label = self._code_label(language)
        language_label = QLabel(label)
        language_label.setObjectName("codeLanguage")
        header_layout.addWidget(language_label)
        header_layout.addStretch()

        editor = QPlainTextEdit()
        editor.setObjectName("codeBlockText")
        editor.setReadOnly(True)
        editor.setUndoRedoEnabled(False)
        editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        editor.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        editor.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        editor.setTabChangesFocus(True)
        editor.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        )
        editor.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(10)
        editor.setFont(font)
        editor.setPlainText(code)
        self._resize_code_editor(editor)

        extension = self._code_extension(language)
        default_name = f"code-{index}{extension}"
        header_layout.addWidget(self._icon_action(
            copy_icon(canvas_ink("muted"), 15),
            tr("chat.copy_code").format(language=label),
            lambda: self._copy_text(editor.toPlainText()),
        ))
        header_layout.addWidget(self._icon_action(
            download_icon(canvas_ink("muted"), 15),
            tr("chat.save_code").format(language=label),
            lambda: self._save_text(editor.toPlainText(), default_name, language),
        ))
        card_layout.addWidget(header)
        card_layout.addWidget(editor)

        self._bind_style(
            card,
            lambda: f"QFrame#codeCard {{ background-color: {c('bg')};"
                    f" border: 1px solid {c('border')}; border-radius: 8px; }}",
        )
        self._bind_style(
            header,
            lambda: f"QWidget {{ background-color: {c('btn')};"
                    " border-top-left-radius: 7px; border-top-right-radius: 7px;"
                    f" border-bottom: 1px solid {c('border')}; }}",
        )
        self._bind_style(
            language_label,
            lambda: f"color: {card_ink(c('btn'), 'muted')};"
                    " font-size: 10px; font-weight: 600;",
        )
        self._bind_style(
            editor,
            lambda: f"QPlainTextEdit {{ background-color: {c('bg')};"
                    f" color: {card_ink(c('bg'), 'fg')}; border: none;"
                    " border-bottom-left-radius: 7px; border-bottom-right-radius: 7px;"
                    " padding: 8px 10px; }",
        )
        return card

    @staticmethod
    def _resize_code_editor(editor: QPlainTextEdit):
        line_height = editor.fontMetrics().height()
        height = max(1, editor.document().blockCount()) * line_height + 20
        editor.setFixedHeight(min(320, max(52, height)))

    def _render_message_content(self, container: QWidget, text: str, bg: str):
        segments = self._split_code_blocks(text)
        signature = tuple((kind, language) for kind, language, _ in segments)
        layout = container.layout()
        if getattr(container, "_content_signature", None) == signature:
            code_index = 0
            for pos, (kind, language, content) in enumerate(segments):
                widget = layout.itemAt(pos).widget()
                if widget is None:
                    continue
                if kind == "text":
                    body = widget.findChild(QLabel, "messageBody")
                    if body is not None:
                        body.setText(self._md_to_html(content))
                        body.setVisible(bool(content.strip()))
                        body.adjustSize()
                else:
                    code_index += 1
                    editor = widget.findChild(QPlainTextEdit, "codeBlockText")
                    if editor is not None and editor.toPlainText() != content:
                        editor.setPlainText(content)
                        self._resize_code_editor(editor)
                    widget.adjustSize()
            container.adjustSize()
            return

        binding_start = len(self._style_bindings)
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        container._content_signature = signature
        code_index = 0
        for kind, language, content in segments:
            if kind == "code":
                code_index += 1
                layout.addWidget(self._create_code_card(content, language, code_index))
                continue
            body = QLabel()
            body.setObjectName("messageBody")
            body.setTextFormat(Qt.RichText)
            body.setText(self._md_to_html(content))
            body.setWordWrap(True)
            body.setVisible(bool(content.strip()))
            body.setTextInteractionFlags(
                Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse
            )
            self._bind_style(
                body,
                lambda: f"QLabel {{ color: {card_ink(self._resolve_colour(bg), 'fg')};"
                        " background: transparent; border: none; font-size: 12px; }",
            )
            layout.addWidget(body)
        self._bubble_bindings.extend(self._style_bindings[binding_start:])
        del self._style_bindings[binding_start:]
        container.adjustSize()

    @staticmethod
    def _resolve_colour(value: str) -> str:
        if isinstance(value, str) and not value.startswith(("#", "rgba(")):
            return c(value)
        return value

    def _message_action_row(
        self, text: str, suggested_name: str, text_getter=None,
    ) -> QWidget:
        """Icon-only copy / download row, shown under assistant bubbles only.

        Text labels ("复制"/"保存") put a visible chrome row on every bubble;
        icons keep the bubble clean. The buttons stay always visible rather
        than hover-only, because a hover-only control cannot be reached by
        keyboard and disappears the moment the pointer moves away.
        """
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(2, 0, 0, 0)
        row_layout.setSpacing(2)
        row_layout.addWidget(self._icon_action(
            copy_icon(canvas_ink("muted"), 15), tr("chat.copy"),
            lambda: self._copy_text(text_getter() if text_getter else text)))
        row_layout.addWidget(self._icon_action(
            download_icon(canvas_ink("muted"), 15), tr("chat.save"),
            lambda: self._save_text(
                text_getter() if text_getter else text, suggested_name
            )))
        row_layout.addStretch()
        return row

    def _icon_action(self, icon: QIcon, tip: str, handler) -> QPushButton:
        """A square icon-only button; the tooltip carries the label."""
        btn = QPushButton()
        btn.setIcon(icon)
        btn.setIconSize(QSize(15, 15))
        btn.setFixedSize(24, 22)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(tip)
        # Transparent by default so the row reads as part of the bubble.
        btn.setStyleSheet(self._icon_action_qss())
        btn.clicked.connect(lambda checked=False: handler())
        return btn

    @staticmethod
    def _icon_action_qss() -> str:
        return (
            "QPushButton { background: transparent; border: none;"
            " border-radius: 6px; padding: 0px; }"
            f"QPushButton:hover {{ background: {c('accent_soft')}; }}"
            f"QPushButton:pressed {{ background: {c('accent_surface')}; }}"
        )

    @classmethod
    def _conversation_text(cls, conv: dict, plain: bool = False) -> str:
        title = str(conv.get("title") or tr("chat.new_chat_title"))
        lines = [title if plain else f"# {title}", ""]
        roles = {
            "user": tr("chat.you"),
            "assistant": tr("chat.assistant"),
            "system": tr("chat.system"),
        }
        for msg in conv.get("messages", []):
            content = cls._content_to_text(msg.get("content"))
            if not content.strip():
                continue
            if plain:
                content = cls._markdown_to_plain(content)
            who = roles.get(msg.get("role"), str(msg.get("role") or ""))
            lines.append(who if plain else f"## {who}")
            lines.append(content)
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def _save_conversation(self):
        conv = (
            self.conversations[self.current_conv_id]
            if self.current_conv_id is not None
            and 0 <= self.current_conv_id < len(self.conversations)
            else None
        )
        if conv is None or not conv["messages"]:
            QMessageBox.information(self, tr("chat.save"), tr("chat.nothing_to_save"))
            return
        default_name = re.sub(r'[\\/:*?"<>|]', "_", conv["title"])[:60] + ".md"
        path, selected_filter = QFileDialog.getSaveFileName(
            self, tr("chat.save_conv"), default_name,
            "Markdown (*.md);;Text (*.txt);;All files (*)",
        )
        if not path:
            return
        plain = selected_filter.startswith("Text")
        path = self._with_default_extension(path, ".txt" if plain else ".md")
        plain = plain or Path(path).suffix.lower() == ".txt"
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(self._conversation_text(conv, plain=plain))
        except Exception as exc:
            QMessageBox.warning(
                self, tr("chat.save"), tr("chat.save_failed").format(err=exc)
            )
            return
        self._toast(tr("chat.save_conv_done").format(path=path))

    def _toast(self, message: str):
        self._toast_label.setText(message)
        self._toast_label.setVisible(True)
        QTimer.singleShot(2600, lambda: self._toast_label.setVisible(False))

    @staticmethod
    def _content_to_text(content) -> str:
        """Flatten OpenAI-style list content into displayable text.

        A user turn that carried images is stored as
        [{type: text}, {type: image_url}, ...]. The transcript only shows
        the text plus a marker, so rendering must never assume a str.
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            images = 0
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    images += 1
            out = "\n".join(t for t in texts if t)
            if images:
                marker = tr("chat.attached_images").format(n=images)
                out = f"{marker}\n{out}" if out else marker
            return out
        return "" if content is None else str(content)

    @staticmethod
    def _renderable_indices(conv: dict) -> list[int]:
        """Transcript rows are only drawn for user/assistant turns; the index
        list is what keeps ``_message_rows`` position aligned with the message
        list when a role is skipped."""
        return [
            idx for idx, msg in enumerate(conv["messages"])
            if msg["role"] in ("user", "assistant")
        ]

    def _append_message_row_for(self, conv: dict, msg_idx: int):
        """Draw exactly one message, the same way ``_render_messages`` does."""
        msg = conv["messages"][msg_idx]
        content = self._content_to_text(msg["content"])
        last_idx = len(conv["messages"]) - 1
        if msg["role"] == "user":
            self._append_message_bubble(
                tr("chat.you"), content, c("accent_surface"), c("accent")
            )
        elif msg["role"] == "assistant":
            reasoning = msg.get("_reasoning")
            shown = content
            if not shown and reasoning:
                shown = tr("chat.thinking")
            is_open = msg.get("_reasoning_open", False) or (
                bool(reasoning) and self._is_streaming and msg_idx == last_idx
            )
            self._append_assistant_message(
                msg.get("_model") or conv.get("model_name") or tr("chat.assistant"),
                shown, reasoning, msg_idx, is_open,
                footer=msg.get("_stats", ""),
            )

    def _append_new_message_rows(self, conv: dict):
        """Draw only the messages that have no row yet.

        A full ``_render_messages()`` on send destroys every bubble, and the
        replacements only reach the screen on the next event-loop turn — which
        is the one-frame-blank transcript measured by
        ``_pydiag/send_flash_probe.py``. Appending keeps the existing pixels.
        Anything the append can't line up (different conversation on screen,
        messages removed) falls back to the full rebuild.
        """
        shown = (
            self.current_conv_id is not None
            and self.current_conv_id < len(self.conversations)
            and self.conversations[self.current_conv_id] is conv
        )
        indices = self._renderable_indices(conv)
        if not shown or self._rendered_conv is not conv or len(self._message_rows) > len(indices):
            self._render_messages()
            return
        for msg_idx in indices[len(self._message_rows):]:
            self._append_message_row_for(conv, msg_idx)
        self.chat_messages.adjustSize()
        self._scroll_to_bottom()

    def _insert_message_row(self, row: QWidget):
        """Rows go before the trailing stretch; ``addWidget`` would park them
        underneath it, where the scroll area never shows them."""
        layout = self.chat_messages_layout
        last = layout.itemAt(layout.count() - 1) if layout.count() else None
        if last is not None and last.spacerItem() is not None:
            layout.insertWidget(layout.count() - 1, row)
        else:
            layout.addWidget(row)

    def _render_messages(self, preserve_scroll: bool = False):
        scrollbar = self.chat_scroll.verticalScrollBar()
        scroll_position = scrollbar.value()
        self._clear_message_widgets()
        if self.current_conv_id is None or self.current_conv_id >= len(self.conversations):
            self._rendered_conv = None
            self.chat_messages_layout.addStretch(1)
            return
        conv = self.conversations[self.current_conv_id]
        for msg_idx in self._renderable_indices(conv):
            self._append_message_row_for(conv, msg_idx)
        self._rendered_conv = conv
        self.chat_messages_layout.addStretch(1)
        # Settle the child geometry here, as the stream-update path does: the
        # scroll range (and therefore the bottom pin below) must not depend on
        # the scroll area getting a later LayoutRequest.
        self.chat_messages.adjustSize()
        if preserve_scroll:
            self._pin_to_bottom = False
            self._bottom_pin_timer.stop()
            QTimer.singleShot(0, lambda: scrollbar.setValue(scroll_position))
        else:
            self._scroll_to_bottom()

    def _scroll_to_bottom(self):
        """Pin to the bottom until the rebuilt layout stops changing.

        Clearing the rows before building the new ones collapses the scroll
        range to 0..0 for a moment. Reading ``maximum()`` once can land in
        that gap and leave the view at the very top — which is what stuck
        after a finished stream, because the 100 ms repaint timer that used
        to correct it stops at that point.
        """
        self._pin_to_bottom = True
        self._bottom_pin_timer.start()
        bar = self.chat_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_chat_range_changed(self, _minimum: int, maximum: int):
        if not self._pin_to_bottom:
            return
        self._bottom_pin_timer.start()
        self.chat_scroll.verticalScrollBar().setValue(maximum)

    def _release_bottom_pin(self):
        self._pin_to_bottom = False

    def _clear_message_widgets(self):
        self._message_rows.clear()
        self._rendered_conv = None
        # Bubbles are about to be deleted; their style bindings must go with them.
        self._bubble_bindings = []
        while self.chat_messages_layout.count():
            item = self.chat_messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _render_stream_update(self):
        conv = getattr(self, "_stream_conv", None)
        if (
            not self._is_streaming
            or conv is None
            or not self._is_current_conversation(conv)
            or self._rendered_conv is not conv
            or len(self._message_rows) != len(conv["messages"])
        ):
            return

        message = conv["messages"][-1]
        row = self._message_rows[-1]
        content = message.get("content") or (
            tr("chat.thinking") if message.get("_reasoning") else ""
        )
        content_container = row.findChild(QWidget, "messageContent")
        if content_container is not None:
            self._render_message_content(content_container, content, "surface")
        else:
            body = row.findChild(QLabel, "messageBody")
            if body is not None:
                body.setText(self._md_to_html(content))
                body.adjustSize()

        reasoning = message.get("_reasoning", "")
        reasoning_card = row.findChild(QFrame, "reasoningCard")
        reasoning_button = row.findChild(QPushButton, "reasoningToggle")
        reasoning_text = row.findChild(QLabel, "reasoningText")
        if reasoning_card is not None:
            reasoning_card.setVisible(bool(reasoning))
        elif reasoning:
            self._render_messages()
            return
        if reasoning_button is not None:
            reasoning_button.setText(f"▾  {tr('chat.reasoning_title')}")
        if reasoning_text is not None and reasoning:
            reasoning_text.setText(self._md_to_html(reasoning))
            reasoning_text.setVisible(True)
            reasoning_text.adjustSize()

        stats = row.findChild(QLabel, "messageStats")
        if stats is not None:
            value = message.get("_stats", "")
            stats.setText(value)
            stats.setVisible(bool(value))
        row.adjustSize()
        self.chat_messages.adjustSize()
        self._scroll_to_bottom()

    def _update_message_stats(self, conv):
        """Refresh the stats footer in place; polling must not rebuild bubbles."""
        if not self._is_current_conversation(conv):
            return
        if len(self._message_rows) != len(conv["messages"]):
            return
        row = self._message_rows[-1]
        stats = row.findChild(QLabel, "messageStats")
        if stats is None:
            return
        value = conv["messages"][-1].get("_stats", "")
        stats.setText(value)
        stats.setVisible(bool(value))
        row.adjustSize()
        self.chat_messages.adjustSize()
        self._scroll_to_bottom()

    def _bubble_width(self) -> int:
        # 0.72 keeps long assistant answers inside a comfortable reading
        # measure instead of spanning the full column.
        return max(1, min(680, int(self.chat_scroll.viewport().width() * 0.72)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "chat_title"):
            QTimer.singleShot(0, self._update_chat_title)
        if hasattr(self, "prompt_bar"):
            QTimer.singleShot(0, self._refresh_prompt_ui)
        if hasattr(self, "_resize_render_timer"):
            self._resize_render_timer.start()

    def _on_anchor_clicked(self, url):
        # Links are rendered as "#r<msg_idx>"; QUrl mangles numeric custom
        # schemes (reason://1 -> 0.0.0.1), so the index rides in the fragment.
        frag = url.fragment()
        if not frag.startswith("r"):
            return
        try:
            msg_idx = int(frag[1:])
        except ValueError:
            return
        if self.current_conv_id is None:
            return
        conv = self.conversations[self.current_conv_id]
        if msg_idx < 0 or msg_idx >= len(conv["messages"]):
            return
        msg = conv["messages"][msg_idx]
        if not msg.get("_reasoning"):
            return
        msg["_reasoning_open"] = not msg.get("_reasoning_open", False)
        sb = self.chat_scroll.verticalScrollBar()
        pos = sb.value()
        self._render_messages()
        sb.setValue(pos)

    def _create_message_row(
        self, sender: str, is_user: bool, content_width: int | None = None
    ):
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(10)

        avatar_text = "你" if is_user else (sender[:1].upper() if sender else "AI")
        avatar = QLabel(avatar_text)
        avatar.setFixedSize(30, 30)
        avatar.setAlignment(Qt.AlignCenter)
        avatar_color = c("accent_surface") if is_user else c("accent")
        avatar_text = c("accent") if is_user else c("on_accent")
        avatar.setStyleSheet(
            f"QLabel {{ background-color: {avatar_color}; color: {avatar_text};"
            " border-radius: 10px; font-size: 11px; font-weight: 700; }"
        )

        content = QWidget()
        if content_width is not None:
            content.setFixedWidth(content_width)
        else:
            content.setMaximumWidth(720)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)
        sender_label = QLabel(sender)
        sender_label.setStyleSheet(
            f"color: {canvas_ink('muted')}; font-size: 11px; font-weight: 600;"
        )
        content_layout.addWidget(sender_label)

        if is_user:
            row_layout.addStretch(1)
            row_layout.addWidget(content, 0, Qt.AlignRight | Qt.AlignTop)
            row_layout.addWidget(avatar, 0, Qt.AlignTop)
            sender_label.setAlignment(Qt.AlignRight)
        else:
            row_layout.addWidget(avatar, 0, Qt.AlignTop)
            row_layout.addWidget(content, 0, Qt.AlignLeft | Qt.AlignTop)
            row_layout.addStretch(1)
        return row, content_layout

    def _create_message_bubble(
        self, text: str, bg: str, border: str, width: int | None = None,
        structured: bool = False,
    ):
        def resolve(value: str) -> str:
            """Token name → live colour; a hex/rgba literal passes through.

            Passing the token (instead of c(token)) is what lets the wallpaper
            preview re-colour an existing bubble without rebuilding messages.
            """
            if isinstance(value, str) and not value.startswith(("#", "rgba(")):
                return c(value)
            return value

        bubble = QFrame()
        bubble.setObjectName("messageBubble")
        bubble.setFixedWidth(width or self._bubble_width())
        self._bind_style(
            bubble,
            lambda: f"QFrame#messageBubble {{ background-color: {resolve(bg)};"
                    f" border: 1px solid {resolve(border)}; border-radius: 12px; }}",
        )
        self._bubble_bindings.append(self._style_bindings.pop())
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(13, 10, 13, 10)
        bubble_layout.setSpacing(6)
        if structured:
            container = QWidget()
            container.setObjectName("messageContent")
            container_layout = QVBoxLayout(container)
            container_layout.setContentsMargins(0, 0, 0, 0)
            container_layout.setSpacing(8)
            self._render_message_content(container, text, bg)
            bubble_layout.addWidget(container)
            return bubble
        body = QLabel()
        body.setObjectName("messageBody")
        body.setTextFormat(Qt.RichText)
        body.setText(self._md_to_html(text))
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self._bind_style(
            body,
            lambda: f"QLabel {{ color: {card_ink(resolve(bg), 'fg')};"
                    " background: transparent; border: none; font-size: 12px; }",
        )
        self._bubble_bindings.append(self._style_bindings.pop())
        bubble_layout.addWidget(body)
        return bubble

    def _append_message_bubble(
        self, sender: str, text: str, bg: str, border: str, footer: str = ""
    ):
        is_user = sender == tr("chat.you")
        bubble_width = (
            self._user_bubble_width(text) if is_user else self._bubble_width()
        )
        row, content_layout = self._create_message_row(
            sender, is_user, bubble_width
        )
        bubble = self._create_message_bubble(text, bg, border, bubble_width)
        content_layout.addWidget(
            bubble, 0, Qt.AlignRight if is_user else Qt.AlignLeft
        )
        if footer:
            stats = QLabel(footer)
            stats.setObjectName("messageStats")
            stats.setWordWrap(True)
            stats.setStyleSheet(f"color: {canvas_ink('muted')}; font-size: 10px;")
            content_layout.addWidget(stats)
        # No copy/download row on the user's own message: copying what you
        # just typed back out of the transcript is not an action anyone needs,
        # and it doubled the chrome on every bubble.
        self._insert_message_row(row)
        self._message_rows.append(row)

    @staticmethod
    def _suggest_filename(sender: str, text: str) -> str:
        head = " ".join((text or "").split())[:24] or sender
        return re.sub(r'[\\/:*?"<>|]', "_", head) + ".md"

    def _append_assistant_message(
        self, sender: str, text: str, reasoning: str | None, msg_idx: int,
        reasoning_open: bool, footer: str = "",
    ):
        bubble_width = self._bubble_width()
        row, content_layout = self._create_message_row(
            sender, False, bubble_width
        )
        if reasoning:
            reasoning_card = QFrame()
            reasoning_card.setObjectName("reasoningCard")
            reasoning_card.setStyleSheet(
                f"QFrame#reasoningCard {{ background-color: {c('surface')};"
                f" border: 1px solid {c('border')}; border-radius: 10px; }}"
            )
            reasoning_layout = QVBoxLayout(reasoning_card)
            reasoning_layout.setContentsMargins(10, 7, 10, 7)
            reasoning_layout.setSpacing(5)
            toggle = QPushButton(
                f"{'▾' if reasoning_open else '▸'}  {tr('chat.reasoning_title')}"
            )
            toggle.setObjectName("reasoningToggle")
            toggle.setFlat(True)
            toggle.setCursor(Qt.PointingHandCursor)
            toggle.setStyleSheet(
                f"QPushButton {{ color: {card_ink(c('surface'), 'muted')}; border: none; text-align: left;"
                " padding: 0; font-size: 11px; font-weight: 600; }"
            )
            toggle.clicked.connect(
                lambda checked=False, index=msg_idx: self._toggle_reasoning(index)
            )
            reasoning_layout.addWidget(toggle)
            if reasoning_open:
                reasoning_text = QLabel(self._md_to_html(reasoning))
                reasoning_text.setObjectName("reasoningText")
                reasoning_text.setTextFormat(Qt.RichText)
                reasoning_text.setWordWrap(True)
                reasoning_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
                reasoning_text.setStyleSheet(
                    f"color: {card_ink(c('surface'), 'muted')}; font-size: 11px; background: transparent;"
                    " border: none;"
                )
                reasoning_layout.addWidget(reasoning_text)
            content_layout.addWidget(reasoning_card, 0, Qt.AlignLeft)

        bubble = self._create_message_bubble(
            text, "surface", "border", structured=True
        )
        content_layout.addWidget(bubble, 0, Qt.AlignLeft)
        # Always exists (hidden while empty) so the stats poller can update it
        # in place; creating it lazily forced a full transcript rebuild.
        stats = QLabel(footer)
        stats.setObjectName("messageStats")
        stats.setWordWrap(True)
        stats.setStyleSheet(f"color: {canvas_ink('muted')}; font-size: 10px;")
        stats.setVisible(bool(footer))
        content_layout.addWidget(stats)
        content_layout.addWidget(
            self._message_action_row(
                text, self._suggest_filename(sender, text),
                lambda idx=msg_idx: self._content_to_text(
                    self.conversations[self.current_conv_id]["messages"][idx]["content"]
                ),
            ),
            0, Qt.AlignLeft,
        )
        self._insert_message_row(row)
        self._message_rows.append(row)

    def _user_bubble_width(self, text: str) -> int:
        import re
        plain = re.sub(r"<[^>]+>", "", text)
        plain = plain.replace("**", "").replace("`", "")
        metrics = QFontMetrics(QFont("Microsoft YaHei UI", 12))
        longest_line = max(
            (metrics.horizontalAdvance(line) for line in plain.splitlines()),
            default=0,
        )
        return min(self._bubble_width(), max(180, longest_line + 34))

    def _toggle_reasoning(self, msg_idx: int):
        if self.current_conv_id is None or self.current_conv_id >= len(self.conversations):
            return
        conv = self.conversations[self.current_conv_id]
        if msg_idx < 0 or msg_idx >= len(conv["messages"]):
            return
        msg = conv["messages"][msg_idx]
        msg["_reasoning_open"] = not msg.get("_reasoning_open", False)
        self._render_messages(preserve_scroll=True)

    def _md_to_html(self, text: str) -> str:
        import re
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        code_blocks = []
        def save_code_block(m):
            code_blocks.append(m.group(2))
            return f"\x00CODE{len(code_blocks)-1}\x00"
        text = re.sub(r'```(\w*)\n(.*?)```', save_code_block, text, flags=re.DOTALL)
        text = re.sub(
            r'`([^`]+)`',
            f'<code style="background:{c("btn")};padding:2px 4px;border-radius:3px;">\\1</code>',
            text,
        )
        text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
        text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
        text = re.sub(r'^### (.+)$', f'<h4 style="color:{c("accent")};">\\1</h4>', text, flags=re.MULTILINE)
        text = re.sub(r'^## (.+)$', f'<h3 style="color:{c("accent")};">\\1</h3>', text, flags=re.MULTILINE)
        text = re.sub(r'^# (.+)$', f'<h2 style="color:{c("accent")};">\\1</h2>', text, flags=re.MULTILINE)
        text = re.sub(r'^- (.+)$', r'&bull; \1', text, flags=re.MULTILINE)
        text = re.sub(r"\n{2,}", "<br><br>", text)
        text = text.replace("\n", "<br>")
        for i, code in enumerate(code_blocks):
            code_escaped = code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            replacement = (
                f'<pre style="background:{c("surface")};padding:10px;border-radius:6px;'
                f'border:1px solid {c("border")};overflow-x:auto;">'
                f'<code>{code_escaped}</code></pre>'
            )
            text = text.replace(f"\x00CODE{i}\x00", replacement)
        return text
