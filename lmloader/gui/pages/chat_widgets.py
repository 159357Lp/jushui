"""ConversationRow — 侧栏里的一行会话。

从 pages/chat.py 拆出：悬停/激活/重命名的样式与事件流自成一体，页面只负责
在列表里摆它。façade（pages/chat.py）原样 re-export，旧 import 路径不变。
"""

from PySide6.QtCore import Qt, QEvent, QTimer
from PySide6.QtGui import QCursor, QFontMetrics
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect, QHBoxLayout, QLabel, QPushButton, QWidget,
)

from lmloader.gui.i18n import tr
from lmloader.gui.styles import c, card_ink


class ConversationRow(QWidget):
    def __init__(self, title: str, on_select, on_delete, parent=None):
        super().__init__(parent)
        self._on_select = on_select
        self._title = title
        self._hovered = False
        self.setMinimumHeight(40)
        self.setCursor(Qt.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.setSpacing(8)

        self.title_label = QLabel(title)
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.title_label.setMinimumWidth(0)
        self.title_label.setToolTip(title)
        layout.addWidget(self.title_label, 1)

        self.delete_button = QPushButton("×")
        self.delete_button.setObjectName("conversationDelete")
        self.delete_button.setFixedSize(26, 26)
        self.delete_button.setCursor(Qt.PointingHandCursor)
        self.delete_button.setToolTip(tr("chat.delete"))
        self.delete_button.setAccessibleName(f"{tr('chat.delete')}: {title}")
        self._delete_opacity = QGraphicsOpacityEffect(self.delete_button)
        self._delete_opacity.setOpacity(0)
        self.delete_button.setGraphicsEffect(self._delete_opacity)
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(on_delete)
        layout.addWidget(self.delete_button)

        # One source of truth for the row's colours, so a theme switch only has
        # to re-run _apply_style().
        self._apply_style()
        self._watched_widgets = [self, self.delete_button]
        for widget in self._watched_widgets:
            widget.installEventFilter(self)

    def retheme(self):
        self._apply_style()

    def set_title(self, title: str):
        self._title = title
        self.title_label.setToolTip(title)
        self.delete_button.setAccessibleName(f"{tr('chat.delete')}: {title}")
        self._update_title()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._update_title)

    def _update_title(self):
        available_width = self.title_label.width()
        if available_width > 0:
            metrics = QFontMetrics(self.title_label.font())
            self.title_label.setText(
                metrics.elidedText(self._title, Qt.ElideRight, available_width)
            )

    def set_active(self, active: bool):
        self._active = active
        self._apply_style()

    def _set_hovered(self, hovered: bool):
        if self._hovered == hovered:
            return
        self._hovered = hovered
        self._delete_opacity.setOpacity(1 if hovered else 0)
        self.delete_button.setEnabled(hovered)
        self._apply_style()

    def _apply_style(self):
        background = (
            c("accent_surface") if getattr(self, "_active", False)
            else c("surface_hover") if self._hovered else "transparent"
        )
        title_color = (card_ink(background, "accent") if getattr(self, "_active", False)
                       else card_ink(background, "muted"))
        title_weight = "600" if getattr(self, "_active", False) else "400"
        self.setStyleSheet(f"""
            ConversationRow {{
                background-color: {background};
                border-radius: 10px;
            }}
            QLabel {{
                color: {title_color};
                background: transparent;
                font-weight: {title_weight};
            }}
            QPushButton#conversationDelete {{
                padding: 0;
                min-height: 0;
                color: {card_ink(background, 'muted')};
                background: transparent;
                border: none;
                border-radius: 8px;
                font-size: 18px;
            }}
            QPushButton#conversationDelete:hover {{
                color: {c('red')};
                background: {c('red_bg')};
            }}
        """)

    def eventFilter(self, watched, event):
        if watched in self._watched_widgets:
            if event.type() == QEvent.Enter:
                self._set_hovered(True)
            elif event.type() == QEvent.Leave:
                QTimer.singleShot(0, self._update_hover_from_cursor)
        return super().eventFilter(watched, event)

    def _update_hover_from_cursor(self):
        self._set_hovered(self.rect().contains(self.mapFromGlobal(QCursor.pos())))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_select()
        super().mousePressEvent(event)
