"""附件 — 选取、缩略图/文本卡片、消息内容拼装。

从 pages/chat.py 拆出。IMAGE_EXTS / TEXT_EXTS 随这一组走，façade 仍
re-export，测试从 pages.chat 取这两个常量的旧写法不变。
"""

import base64
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
)

from lmloader.gui.i18n import tr
from lmloader.gui.styles import c, card_ink

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tga"}
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".yaml", ".yml", ".py", ".js",
    ".ts", ".html", ".css", ".csv", ".log", ".ini", ".toml", ".xml",
}


class ChatAttachmentsMixin:
    # ------------------------------------------------------------ attachments

    def _pick_attachment(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("chat.attach"), "",
            "Images (*.png *.jpg *.jpeg *.gif *.bmp *.webp);;"
            "Text files (*.txt *.md *.markdown *.json *.yaml *.yml *.py *.js "
            "*.ts *.html *.css *.csv *.log *.ini *.toml *.xml);;"
            "All files (*)",
        )
        for path in paths:
            self._add_attachment(path)

    # A 200 KB ceiling was arbitrary and blocked any real document — and every
    # image, since even a thumbnail exceeds it. Text is now read whole and the
    # model's own context window is the real bound; this cap only guards
    # against pasting a multi-hundred-megabyte log into the prompt.
    # Measured in CHARACTERS, not bytes: UTF-8 CJK costs 3 bytes per char, so
    # a byte limit would silently cut Chinese text to a third of its length.
    TEXT_PREVIEW_LIMIT = 400_000  # characters

    def _add_attachment(self, path: str):
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        if any(a["path"] == path for a in self._attachments):
            return

        if ext in IMAGE_EXTS:
            entry = self._make_image_attachment(path, name)
            if entry is None:
                return
        else:
            entry = self._make_text_attachment(path, name, ext)
            if entry is None:
                return

        self._attachments.append(entry)
        self._render_attachments()

    def _make_image_attachment(self, path: str, name: str):
        """Read an image and encode it as a data URI for the vision path."""
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except Exception as exc:
            QMessageBox.warning(
                self, tr("chat.attach"),
                tr("chat.attach_read_error").format(err=exc),
            )
            return None
        if not raw:
            return None
        mime = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".gif": "image/gif", ".bmp": "image/bmp", ".webp": "image/webp",
            ".tga": "image/x-tga",
        }.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
        b64 = base64.b64encode(raw).decode("ascii")
        return {
            "name": name,
            "path": path,
            "kind": "image",
            "text": "",
            "data_uri": f"data:{mime};base64,{b64}",
            "size": len(raw),
        }

    def _make_text_attachment(self, path: str, name: str, ext: str):
        """Read a text file. Oversized files are truncated with a marker."""
        try:
            size = os.path.getsize(path)
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read(self.TEXT_PREVIEW_LIMIT + 1)
        except Exception as exc:
            QMessageBox.warning(
                self, tr("chat.attach"),
                tr("chat.attach_read_error").format(err=exc),
            )
            return None
        truncated = False
        if len(text) > self.TEXT_PREVIEW_LIMIT:
            text = text[: self.TEXT_PREVIEW_LIMIT]
            truncated = True
        entry = {
            "name": name,
            "path": path,
            "kind": "text",
            "text": text,
            "data_uri": "",
            "size": size,
        }
        if truncated:
            entry["note"] = tr("chat.attach_truncated").format(
                shown=len(text), total=size)
        elif ext and ext not in TEXT_EXTS:
            # Binary file read as text: say so rather than pretending the
            # garbage is meaningful.
            entry["note"] = tr("chat.attach_binary")
        return entry

    def _remove_attachment(self, attachment: dict):
        self._attachments = [a for a in self._attachments if a is not attachment]
        self._render_attachments()

    def _render_attachments(self):
        # Drop every chip (and the trailing stretch) then rebuild.
        while self.attach_layout.count():
            item = self.attach_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        for attachment in self._attachments:
            chip = QFrame()
            chip.setObjectName("attachChip")
            chip_fill = c('chip_bg')
            chip.setStyleSheet(
                f"QFrame#attachChip {{ background: {chip_fill};"
                f" border: 1px solid {c('chip_border')}; border-radius: 10px; }}"
            )
            chip_layout = QHBoxLayout(chip)
            chip_layout.setContentsMargins(8, 3, 4, 3)
            chip_layout.setSpacing(6)
            label = QLabel(attachment["name"])
            label.setStyleSheet(
                f"color: {card_ink(chip_fill, 'fg')}; font-size: 11px; border: none;"
            )
            kind = attachment.get("kind", "text")
            size_mb = attachment.get("size", 0) / (1024 * 1024)
            tip = attachment["path"]
            if kind == "image":
                tip = f"{tr('chat.attach_image')}\n{tip}"
            elif attachment.get("note"):
                tip = f"{attachment['note']}\n{tip}"
            if size_mb >= 0.01:
                tip += f"\n{size_mb:.2f} MB"
            label.setToolTip(tip)
            label.setMaximumWidth(160)
            chip_layout.addWidget(label)
            remove = QPushButton("×")
            remove.setFixedSize(18, 18)
            remove.setCursor(Qt.PointingHandCursor)
            remove.setToolTip(tr("chat.delete"))
            remove.setStyleSheet(self._mini_action_qss(c('chip_bg')))
            remove.clicked.connect(
                lambda checked=False, a=attachment: self._remove_attachment(a)
            )
            chip_layout.addWidget(remove)
            self.attach_layout.addWidget(chip)
        self.attach_layout.addStretch()
        self.attach_bar.setVisible(bool(self._attachments))

    def _attachment_payload(self) -> str:
        """Render text attachments as fenced blocks appended to the outgoing text.

        Images are NOT included here — they travel as OpenAI ``image_url``
        content parts so the vision encoder actually receives the pixels
        (see _build_user_content).
        """
        parts = []
        for attachment in self._attachments:
            if attachment.get("kind") == "image":
                continue
            note = attachment.get("note", "")
            head = f"**[{tr('chat.attachment')}] {attachment['name']}**"
            if note:
                head += f"\n_{note}_"
            parts.append(f"{head}\n```\n{attachment.get('text', '')}\n```")
        if not parts:
            return ""
        return "\n\n" + "\n\n".join(parts)

    def _image_attachments(self) -> list[dict]:
        return [a for a in self._attachments if a.get("kind") == "image"]

    def _build_user_content(self, text: str) -> object:
        """Build the outgoing user message content.

        Text-only turns stay a plain string (what the engine and the stored
        transcript expect). When images are attached the content becomes the
        OpenAI list form: [text?, image_url parts...]. The backend proxies the
        request body to llama-server verbatim, so no server change is needed.
        """
        images = self._image_attachments()
        if not images:
            return text
        parts: list[dict] = []
        if text:
            parts.append({"type": "text", "text": text})
        for img in images:
            parts.append({
                "type": "image_url",
                "image_url": {"url": img.get("data_uri", "")},
            })
        return parts
