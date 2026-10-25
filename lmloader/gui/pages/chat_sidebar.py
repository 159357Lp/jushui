"""会话列表 — 新建/切换/删除/重命名与右键菜单。

从 pages/chat.py 拆出。列表只负责本地控件与 ui_config；读写数据库的
_load_conversations / _delete_conversation 留在 façade（测试 patch 的是
那一模块的 chat_db）。
"""

import time

from PySide6.QtCore import Qt, QEvent, QSize
from PySide6.QtGui import QAction, QFontMetrics
from PySide6.QtWidgets import QListWidgetItem, QMenu

from lmloader.gui.pages.chat_widgets import ConversationRow
from lmloader.gui.i18n import tr
from lmloader.gui.ui_config import load_ui_setting


class ChatSidebarMixin:
    def eventFilter(self, obj, event):
        if obj is self.input_box and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key_Return and not event.modifiers():
                self._send_message()
                return True
        return super().eventFilter(obj, event)

    def _new_conversation(self):
        conv = {
            "id": int(time.time() * 1000),
            "db_id": None,
            "model_name": "",
            "title": tr("chat.new_chat_title"),
            "messages": [],
            "system_prompt": str(load_ui_setting("system_prompt", "") or ""),
        }
        self.conversations.append(conv)
        row = len(self.conversations) - 1
        self._add_conversation_row(row)
        self.conv_list.setCurrentRow(row)

    def _add_conversation_row(self, index: int):
        conv = self.conversations[index]
        item = QListWidgetItem()
        row_widget = ConversationRow(
            conv["title"],
            on_select=lambda item=conv: self._select_conversation(item),
            on_delete=lambda checked=False, item=conv: self._delete_conversation_item(item),
        )
        item.setSizeHint(QSize(0, 40))
        self.conv_list.addItem(item)
        self.conv_list.setItemWidget(item, row_widget)
        row_widget.set_active(index == self.current_conv_id)

    def _select_conversation(self, conv: dict):
        index = next(
            (row for row, item in enumerate(self.conversations) if item is conv),
            None,
        )
        if index is not None:
            self.conv_list.setCurrentRow(index)

    def _delete_conversation_item(self, conv: dict):
        index = next(
            (row for row, item in enumerate(self.conversations) if item is conv),
            None,
        )
        if index is not None:
            self._delete_conversation(index)

    def _switch_conversation(self, index):
        if index < 0 or index >= len(self.conversations):
            return
        self.current_conv_id = index
        self._set_chat_title(self.conversations[index]["title"])
        self._update_send_button_state()
        for row in range(self.conv_list.count()):
            widget = self.conv_list.itemWidget(self.conv_list.item(row))
            if isinstance(widget, ConversationRow):
                widget.set_active(row == index)
        self._render_messages()
        self._apply_prompt_to_ui()

    def _show_conv_menu(self, pos):
        item = self.conv_list.itemAt(pos)
        if item is None:
            return
        row = self.conv_list.row(item)
        menu = QMenu(self)
        act_delete = QAction(tr("chat.delete"), self)
        menu.addAction(act_delete)
        chosen = menu.exec(self.conv_list.viewport().mapToGlobal(pos))
        if chosen is act_delete:
            self._delete_conversation(row)

    def _remove_conversation_at(self, row: int):
        current_conv = (
            self.conversations[self.current_conv_id]
            if self.current_conv_id is not None
            and 0 <= self.current_conv_id < len(self.conversations)
            else None
        )
        removed_conv = self.conversations[row]
        self.conv_list.blockSignals(True)
        self.conv_list.takeItem(row)
        self.conversations.pop(row)
        self.conv_list.setCurrentRow(-1)
        self.current_conv_id = None
        self.conv_list.blockSignals(False)

        if not self.conversations:
            self._clear_message_widgets()
            self._set_chat_title(tr("chat.new_chat_title"))
            return

        if current_conv is not None and current_conv is not removed_conv:
            new_row = self.conversations.index(current_conv)
        else:
            new_row = min(row, len(self.conversations) - 1)
        self.conv_list.setCurrentRow(new_row)
        self._switch_conversation(new_row)

    def _set_chat_title(self, title: str):
        self._chat_title_full = title
        self.chat_title.setToolTip(title)
        self._update_chat_title()

    def _update_chat_title(self):
        width = self.chat_title.width()
        if width > 0:
            metrics = QFontMetrics(self.chat_title.font())
            self.chat_title.setText(
                metrics.elidedText(self._chat_title_full, Qt.ElideRight, width)
            )
