"""Chat workbench page — conversations with streaming.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``pages/chat_widgets.py``       侧栏的一行会话 ConversationRow
  * ``pages/chat_messages.py``      消息渲染、气泡、复制/保存
  * ``pages/chat_composer.py``      输入区、预设面板、发送/停止按钮状态
  * ``pages/chat_attachments.py``   附件选取与消息内容拼装
  * ``pages/chat_sidebar.py``       会话列表的增删切换
  * ``pages/chat_model_picker.py``  模型下拉与切换
留在本模块的是会话初始化、建界面，以及直接摸 chat_db / ChatStreamWorker /
QThread 的收发流：测试 monkeypatch 的是本模块的这三个全局，被 patch 的名字
必须和调用者同模块，搬走会让 patch 静默失效。`_persist_prompt` /
`_load_conversations` / `_delete_conversation` 同理，虽然按职责属于输入区和
侧栏，也只能留在这里。
"""

import asyncio
import threading
import time

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QListWidget, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from lmloader.gui.api_client import (
    DEFAULT_MAX_TOKENS,
    ChatStreamWorker,
    LMLoaderAPI,
    run_in_thread,
)
from lmloader.gui.i18n import tr
from lmloader.gui.pages.chat_attachments import (  # noqa: F401
    IMAGE_EXTS,
    TEXT_EXTS,
    ChatAttachmentsMixin,
)
from lmloader.gui.pages.chat_composer import ChatComposerMixin
from lmloader.gui.pages.chat_messages import ChatMessageViewMixin
from lmloader.gui.pages.chat_model_picker import ChatModelPickerMixin
from lmloader.gui.pages.chat_sidebar import ChatSidebarMixin
from lmloader.gui.pages.chat_widgets import ConversationRow  # noqa: F401
from lmloader.gui.repetition import detect_repetition_loop
from lmloader.gui.styles import c, canvas, canvas_ink, card_ink
from lmloader.infra.chat_db import chat_db


def _run_async_in_thread(async_fn):
    """Run an async function in a background thread."""
    def _wrapper():
        asyncio.run(async_fn())
    threading.Thread(target=_wrapper, daemon=True).start()


class ChatPage(
    ChatMessageViewMixin,
    ChatComposerMixin,
    ChatAttachmentsMixin,
    ChatSidebarMixin,
    ChatModelPickerMixin,
    QWidget,
):
    def __init__(self, api: LMLoaderAPI):
        super().__init__()
        self.api = api
        self.conversations: list[dict] = []
        self.current_conv_id: int | None = None
        self._stream_thread: QThread | None = None
        self._stream_worker: ChatStreamWorker | None = None
        self._retired_stream_threads: set[QThread] = set()
        # Repetition-loop guard state, reset on every send (see
        # _check_repetition_guard). _repetition_tripped latches so the guard
        # fires at most once per turn.
        self._repetition_tripped = False
        self._repetition_info: dict | None = None
        self._is_streaming = False
        self._stream_model_name: str | None = None
        self._stream_started_at = 0.0
        self._stream_generation = 0
        self._stats_refreshing = False
        self._stats_final_pending = False
        self._stats_final_retries = 0
        self._db_ready = False
        self._deleting_conversations: set[int] = set()
        # Loaded models whose engine is a Decision 3.0 package: they answer
        # /v1/systemone questions, not chat completions.
        self._decision_models: set[str] = set()
        # Model dropdown state: name -> loaded, plus guards so programmatic
        # repopulation never retriggers an auto-load.
        self._model_loaded_map: dict[str, bool] = {}
        self._programmatic_change = False
        self._model_switching = False
        self._message_rows: list[QWidget] = []
        self._rendered_conv: dict | None = None
        self._attachments: list[dict] = []   # {"name", "path", "text"}
        # System prompt panel state. _prompt_syncing guards the programmatic
        # setText() path (switching conversations) from re-triggering a save.
        self._prompt_syncing = False
        # (widget, qss-or-callable) for every inline style that must follow the
        # palette; retheme() re-applies them. See _bind_style.
        self._style_bindings: list[tuple] = []
        # Bubbles are recreated on every _render_messages; their bindings live in
        # their own list so a rebuild can drop the dead entries instead of
        # calling setStyleSheet on deleted C++ objects.
        self._bubble_bindings: list[tuple] = []
        # A rebuild detaches every row before the new layout exists, so the
        # scroll range briefly collapses to 0..0; stay pinned to the bottom
        # until rangeChanged has been quiet for a beat (see _scroll_to_bottom).
        self._pin_to_bottom = False
        self._bottom_pin_timer = QTimer(self)
        self._bottom_pin_timer.setSingleShot(True)
        self._bottom_pin_timer.setInterval(250)
        self._bottom_pin_timer.timeout.connect(self._release_bottom_pin)
        self._init_ui()
        self._stream_render_timer = QTimer(self)
        self._stream_render_timer.setInterval(100)
        self._stream_render_timer.timeout.connect(self._render_stream_update)
        self._resize_render_timer = QTimer(self)
        self._resize_render_timer.setSingleShot(True)
        self._resize_render_timer.setInterval(120)
        self._resize_render_timer.timeout.connect(
            lambda: self._render_messages(preserve_scroll=True)
        )
        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(750)
        self._stats_timer.timeout.connect(self._poll_generation_stats)
        self._prompt_save_timer = QTimer(self)
        self._prompt_save_timer.setSingleShot(True)
        self._prompt_save_timer.setInterval(600)
        self._prompt_save_timer.timeout.connect(self._persist_prompt)
        self._load_models()
        self._init_chat_db()

    def _init_chat_db(self):
        from lmloader.gui.api_client import TaskWorker
        from PySide6.QtCore import QThread

        def _init_db():
            async def _do_init():
                await chat_db.init()
                return True
            return asyncio.run(_do_init())

        worker = TaskWorker(_init_db)
        self._db_thread = QThread()
        worker.moveToThread(self._db_thread)
        self._db_thread.started.connect(worker.run)
        # Bound-method callbacks run in the main thread via queued connections.
        worker.finished.connect(self._on_db_ready)
        worker.error.connect(self._on_db_error)
        worker.finished.connect(self._db_thread.quit)
        worker.error.connect(self._db_thread.quit)
        self._db_thread.finished.connect(self._db_thread.deleteLater)
        self._db_thread._worker = worker
        self._db_thread.start()

    def _on_db_ready(self, result):  # main thread
        self._db_ready = True
        asyncio.run(self._load_conversations())

    def _on_db_error(self, err):  # main thread
        self._db_ready = False

    def _init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(1)

        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_chat_area())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 800])

        main_layout.addWidget(splitter)

    # ------------------------------------------------------------------ theming

    def _bind_style(self, widget, qss):
        """Apply an inline stylesheet and remember it for the next theme switch.

        `qss` is a string or a zero-arg callable. Pass the callable when the
        style also depends on widget state, so retheme() reads what the state
        is now rather than what it was when the widget got built.
        """
        self._style_bindings.append((widget, qss))
        widget.setStyleSheet(qss() if callable(qss) else qss)

    def retheme(self):
        """Re-resolve every colour this page baked into inline QSS.

        apply_theme() only repaints the app-wide stylesheet. This page also
        styles individual widgets from c() — those keep the old palette until
        they are re-applied, and the message bubbles until they are rebuilt.
        """
        for widget, qss in self._style_bindings:
            widget.setStyleSheet(qss() if callable(qss) else qss)
        for index in range(self.conv_list.count()):
            row = self.conv_list.itemWidget(self.conv_list.item(index))
            if isinstance(row, ConversationRow):
                row.retheme()
        self._update_thinking_btn()
        self._render_attachments()
        self._render_messages(preserve_scroll=True)
        self._refresh_prompt_ui()

    def retheme_preview(self):
        """Cheap pass for the wallpaper sliders: re-colour, never rebuild.

        `retheme()` re-renders every message, which is far too expensive to run
        on each slider notch. The live preview only needs the recorded inline
        styles re-resolved — the page backdrop (canvas('bg') → transparent),
        the composer, the prompt box and the existing bubbles.
        """
        for widget, qss in list(self._style_bindings):
            try:
                widget.setStyleSheet(qss() if callable(qss) else qss)
            except RuntimeError:  # underlying C++ object already deleted
                continue
        alive = []
        for widget, qss in self._bubble_bindings:
            try:
                widget.setStyleSheet(qss())
                alive.append((widget, qss))
            except RuntimeError:
                continue
        self._bubble_bindings = alive

    def _build_sidebar(self) -> QWidget:
        # NOTE: objectName must NOT be "sidebar" — the main window's dark rail
        # owns that id and the global #sidebar rule would paint this panel dark.
        sidebar = QWidget()
        sidebar.setObjectName("chatSidebar")
        sidebar.setMaximumWidth(320)
        sidebar.setMinimumWidth(210)
        self._bind_style(
            sidebar,
            lambda: f"QWidget#chatSidebar {{ background-color: {canvas('surface')};"
                    f" border-right: 1px solid {c('border')}; }}",
        )
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 14, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        heading = QLabel(tr("chat.history"))
        self._bind_style(heading, self._heading_qss)
        header.addWidget(heading, 1)
        self.export_btn = QPushButton("⤓")
        self.export_btn.setFixedSize(30, 30)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setToolTip(tr("chat.save_conv"))
        self.export_btn.clicked.connect(self._save_conversation)
        self._bind_style(self.export_btn, self._icon_btn_qss)
        header.addWidget(self.export_btn)
        layout.addLayout(header)

        new_btn = QPushButton(tr("chat.new_chat"))
        new_btn.setObjectName("primary")
        new_btn.clicked.connect(self._new_conversation)
        new_btn.setCursor(Qt.PointingHandCursor)
        new_btn.setMinimumHeight(38)
        self._bind_style(new_btn, self._primary_btn_qss)
        layout.addWidget(new_btn)

        self.conv_list = QListWidget()
        # No theme colour in here at all, so nothing to bind.
        self.conv_list.setStyleSheet("""
            QListWidget {
                background-color: transparent;
                border: none;
                outline: none;
            }
            QListWidget::item {
                padding: 0;
                border: none;
                background: transparent;
            }
        """)
        self.conv_list.setSpacing(2)
        self.conv_list.currentRowChanged.connect(self._switch_conversation)
        self.conv_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.conv_list.customContextMenuRequested.connect(self._show_conv_menu)
        layout.addWidget(self.conv_list, 1)

        return sidebar

    def _build_chat_area(self) -> QWidget:
        area = QWidget()
        area.setObjectName("chatArea")
        layout = QVBoxLayout(area)
        layout.setContentsMargins(20, 12, 20, 14)
        layout.setSpacing(10)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 8)
        self.chat_title = QLabel(tr("chat.new_chat_title"))
        self.chat_title.setMaximumWidth(360)
        self._bind_style(self.chat_title, self._heading_qss)
        self._chat_title_full = ""
        self._set_chat_title(tr("chat.new_chat_title"))
        top_bar.addWidget(self.chat_title)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        # 系统提示词摘要条：面板收起时也始终看得见模型被交代了什么。
        self.prompt_bar = QFrame()
        self.prompt_bar.setObjectName("chatPromptBar")
        self._bind_style(
            self.prompt_bar,
            lambda: f"QFrame#chatPromptBar {{ background: {c('accent_soft')};"
                    f" border: 1px solid {c('accent_border')}; border-radius: 8px; }}"
                    " QFrame#chatPromptBar QLabel { background: transparent; }",
        )
        bar_layout = QHBoxLayout(self.prompt_bar)
        bar_layout.setContentsMargins(10, 5, 8, 5)
        bar_layout.setSpacing(8)
        bar_title = QLabel(tr("chat.prompt_title"))
        self._bind_style(bar_title, lambda: self._section_label_qss(c('accent_soft')))
        bar_layout.addWidget(bar_title)
        self.prompt_bar_preview = QLabel("")
        self._bind_style(
            self.prompt_bar_preview,
            lambda: f"color: {card_ink(c('accent_soft'), 'muted')}; font-size: 12px;",
        )
        bar_layout.addWidget(self.prompt_bar_preview, 1)
        bar_edit = QPushButton(tr("chat.prompt_edit"))
        bar_edit.setCursor(Qt.PointingHandCursor)
        self._bind_style(bar_edit, lambda: self._mini_action_qss(c('accent_soft')))
        bar_edit.clicked.connect(self._open_prompt_panel)
        bar_layout.addWidget(bar_edit)
        self.prompt_bar.setVisible(False)
        layout.addWidget(self.prompt_bar)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setObjectName("chatDisplay")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.NoFrame)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._bind_style(
            self.chat_scroll,
            lambda: f"QScrollArea#chatDisplay {{ background-color: {canvas('bg')}; border: none; }}"
                    f" QScrollArea#chatDisplay QWidget#chatMessages {{ background-color: {canvas('bg')}; }}",
        )
        self.chat_messages = QWidget()
        self.chat_messages.setObjectName("chatMessages")
        self.chat_messages_layout = QVBoxLayout(self.chat_messages)
        self.chat_messages_layout.setContentsMargins(0, 12, 0, 16)
        self.chat_messages_layout.setSpacing(14)
        self.chat_scroll.setWidget(self.chat_messages)
        self.chat_scroll.verticalScrollBar().rangeChanged.connect(
            self._on_chat_range_changed
        )
        layout.addWidget(self.chat_scroll, 1)

        composer = QWidget()
        composer.setObjectName("chatComposer")
        self._bind_style(
            composer,
            lambda: f"QWidget#chatComposer {{ background-color: {canvas('surface')};"
                    f" border: 1px solid {c('border')}; border-radius: 12px; }}",
        )
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(10, 8, 10, 9)
        composer_layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(8)
        self._thinking_on = True

        # Model switcher sits right above the input so you can change model
        # mid-chat. It lists every model; picking an unloaded one loads it.
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("chatModelCombo")
        self.model_combo.setMinimumWidth(200)
        self.model_combo.setMaximumWidth(340)
        self.model_combo.setCursor(Qt.PointingHandCursor)
        self.model_combo.setToolTip(tr("chat.model_tip"))
        self._bind_style(self.model_combo, self._model_combo_qss)
        self.model_combo.currentIndexChanged.connect(self._on_model_selected)
        toolbar.addWidget(self.model_combo)

        refresh_btn = QPushButton("⟳")
        refresh_btn.setObjectName("chatModelRefresh")
        refresh_btn.setCursor(Qt.PointingHandCursor)
        refresh_btn.setToolTip(tr("chat.refresh"))
        refresh_btn.clicked.connect(self._load_models)
        self._bind_style(refresh_btn, self._chip_btn_qss)
        toolbar.addWidget(refresh_btn)

        self.attach_btn = QPushButton(tr("chat.attach"))
        self.attach_btn.setCursor(Qt.PointingHandCursor)
        self.attach_btn.setToolTip(tr("chat.attach_tip"))
        self.attach_btn.clicked.connect(self._pick_attachment)
        self._bind_style(self.attach_btn, self._chip_btn_qss)
        toolbar.addWidget(self.attach_btn)

        self.thinking_btn = QPushButton(tr("chat.thinking"))
        self.thinking_btn.setCheckable(True)
        self.thinking_btn.setChecked(True)
        self.thinking_btn.setCursor(Qt.PointingHandCursor)
        self.thinking_btn.toggled.connect(self._on_thinking_toggled)
        toolbar.addWidget(self.thinking_btn)

        self.prompt_btn = QPushButton(tr("chat.prompt"))
        self.prompt_btn.setCheckable(True)
        self.prompt_btn.setCursor(Qt.PointingHandCursor)
        self.prompt_btn.setToolTip(tr("chat.prompt_tip"))
        self._bind_style(self.prompt_btn, self._prompt_chip_qss)
        self.prompt_btn.toggled.connect(self._on_prompt_panel_toggled)
        toolbar.addWidget(self.prompt_btn)
        toolbar.addStretch()
        input_hint = QLabel(tr("chat.input_hint"))
        self._bind_style(
            input_hint, lambda: f"color: {canvas_ink('muted')}; font-size: 11px;"
        )
        toolbar.addWidget(input_hint)
        composer_layout.addLayout(toolbar)

        # Attached-file chips (hidden until something is attached).
        self.attach_bar = QWidget()
        self.attach_bar.setObjectName("chatAttachBar")
        self.attach_layout = QHBoxLayout(self.attach_bar)
        self.attach_layout.setContentsMargins(0, 2, 0, 0)
        self.attach_layout.setSpacing(6)
        self.attach_layout.addStretch()
        self.attach_bar.setVisible(False)
        composer_layout.addWidget(self.attach_bar)
        self._update_thinking_btn()

        self._prompt_panel = self._build_prompt_panel()
        composer_layout.addWidget(self._prompt_panel)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.setSpacing(10)

        self.input_box = QTextEdit()
        self.input_box.setObjectName("chat_input")
        self.input_box.setPlaceholderText(tr("chat.input_placeholder"))
        self.input_box.setMaximumHeight(72)
        self.input_box.setMinimumHeight(44)
        self._bind_style(
            self.input_box,
            lambda: f"QTextEdit#chat_input {{ background-color: transparent; border: none;"
                    f" border-radius: 0; padding: 7px; color: {canvas_ink('fg')}; }}",
        )
        self.input_box.installEventFilter(self)
        bottom.addWidget(self.input_box, 1)

        send_btn = QPushButton(tr("chat.send"))
        send_btn.setObjectName("primary")
        send_btn.setMinimumSize(78, 36)
        send_btn.setCursor(Qt.PointingHandCursor)
        self._bind_style(send_btn, lambda: self._primary_btn_qss(danger=True))
        send_btn.clicked.connect(self._on_send_or_stop)
        self.send_btn = send_btn
        bottom.addWidget(send_btn)

        composer_layout.addLayout(bottom)
        layout.addWidget(composer)

        self._toast_label = QLabel("")
        self._toast_label.setObjectName("chatToast")
        self._toast_label.setAlignment(Qt.AlignCenter)
        self._toast_label.setWordWrap(True)
        self._toast_label.setVisible(False)
        self._bind_style(
            self._toast_label,
            lambda: f"QLabel#chatToast {{ background: {c('green_bg')}; color: {c('green')};"
                    f" border: 1px solid {c('green')}; border-radius: 10px;"
                    " padding: 6px 10px; font-size: 11px; }}",
        )
        layout.addWidget(self._toast_label)
        return area

    def _current_conv(self) -> dict | None:
        if self.current_conv_id is None:
            return None
        if not (0 <= self.current_conv_id < len(self.conversations)):
            return None
        return self.conversations[self.current_conv_id]

    def _persist_prompt(self):
        conv = self._current_conv()
        if conv is None:
            return
        db_id = conv.get("db_id")
        if db_id is None or not self._db_ready:
            return  # stored by create_conversation on the first send
        text = conv.get("system_prompt", "")
        _run_async_in_thread(lambda: chat_db.update_system_prompt(db_id, text))

    async def _load_conversations(self):
        if not self._db_ready:
            return
        convs = await chat_db.list_conversations()
        for c in convs:
            messages = await chat_db.get_messages(c["id"])
            conv = {
                "id": c["id"],
                "db_id": c["id"],
                "model_name": c.get("model_name", ""),
                "title": c["title"],
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                "system_prompt": c.get("system_prompt", ""),
            }
            self.conversations.append(conv)
            self._add_conversation_row(len(self.conversations) - 1)
        if self.conversations:
            self.conv_list.setCurrentRow(0)
            if self.current_conv_id is None:
                self._switch_conversation(0)

    def _delete_conversation(self, row: int | None = None):
        if row is None:
            row = self.conv_list.currentRow()
        if row is None or row < 0 or row >= len(self.conversations):
            return
        conv = self.conversations[row]
        if id(conv) in self._deleting_conversations:
            return
        if self._is_streaming and getattr(self, "_stream_conv", None) is conv:
            QMessageBox.information(
                self, tr("chat.delete"),
                tr("chat.delete_streaming"),
            )
            return
        reply = QMessageBox.question(
            self, tr("chat.delete"),
            tr("chat.delete_confirm").format(title=conv["title"]),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        db_id = conv.get("db_id")
        if db_id is not None:
            if not self._db_ready:
                QMessageBox.warning(self, tr("chat.delete"), tr("chat.delete_error").format(err="database is not ready"))
                return
            widget = self.conv_list.itemWidget(self.conv_list.item(row))
            if isinstance(widget, ConversationRow):
                widget.delete_button.setEnabled(False)
            self._deleting_conversations.add(id(conv))
            self._update_send_button_state()

            def on_deleted(_result):
                self._deleting_conversations.discard(id(conv))
                current_row = next(
                    (idx for idx, item in enumerate(self.conversations) if item is conv),
                    None,
                )
                if current_row is not None:
                    self._remove_conversation_at(current_row)
                self._update_send_button_state()

            def on_delete_error(err):
                self._deleting_conversations.discard(id(conv))
                current_row = next(
                    (idx for idx, item in enumerate(self.conversations) if item is conv),
                    None,
                )
                if current_row is not None:
                    widget = self.conv_list.itemWidget(self.conv_list.item(current_row))
                    if isinstance(widget, ConversationRow):
                        widget.delete_button.setEnabled(True)
                self._update_send_button_state()
                QMessageBox.warning(
                    self, tr("chat.delete"),
                    tr("chat.delete_error").format(err=err),
                )

            run_in_thread(
                lambda cid=db_id: asyncio.run(chat_db.delete_conversation(cid)),
                on_deleted,
                on_delete_error,
            )
            return

        self._remove_conversation_at(row)

    def _send_message(self):
        if self._is_streaming:
            return

        text = self.input_box.toPlainText().strip()
        payload = self._attachment_payload()
        if not text and not payload:
            return
        text = (text + payload).strip()

        model_name = self.model_combo.currentData()
        if not model_name:
            self._append_message_bubble(tr("chat.system"), tr("chat.no_model_loaded"), c("red_bg"), c("red_border"))
            return

        if model_name in self._decision_models:
            self._append_message_bubble(
                tr("chat.system"),
                tr("chat.decision_model_hint").format(name=model_name),
                c("red_bg"), c("red_border"),
            )
            return

        if self.current_conv_id is None:
            self._new_conversation()

        conv = self.conversations[self.current_conv_id]
        if id(conv) in self._deleting_conversations:
            QMessageBox.information(self, tr("chat.delete"), tr("chat.deleting"))
            return

        if conv.get("db_id") is None and self._db_ready:
            self._persist_and_send(conv, model_name, text)  # FIXED: G6
            return

        self._do_send(conv, text, model_name)

    def _persist_and_send(self, conv: dict, model_name: str, text: str):  # FIXED: G6
        """Create the DB conversation in a worker thread, then send on the main thread."""
        self._is_streaming = True
        self._stream_conv = conv
        self._update_send_button_state()

        def _create():
            async def _do_create():
                try:
                    return await chat_db.create_conversation(
                        conv["title"], model_name, conv.get("system_prompt", "")
                    )
                except Exception:
                    return None
            return asyncio.run(_do_create())

        def on_created(db_id):  # main thread
            self._is_streaming = False
            self._update_send_button_state()
            conv["db_id"] = db_id
            self._do_send(conv, text, model_name)

        def on_error(err):  # main thread
            self._is_streaming = False
            self._update_send_button_state()
            self._do_send(conv, text, model_name)

        from lmloader.gui.api_client import run_in_thread
        run_in_thread(_create, on_created, on_error)

    def _do_send(self, conv: dict, text: str, model_name: str):  # FIXED: G6
        conv["model_name"] = model_name
        # Images ride along as image_url parts; the transcript keeps the plain
        # text so reloading a conversation never re-uploads megabytes of base64.
        has_images = bool(self._image_attachments())
        conv["messages"].append({"role": "user", "content": text})
        if has_images:
            conv["messages"][-1]["content"] = self._build_user_content(text)
        # Attachments are consumed by this message — drop the chips.
        if self._attachments:
            self._attachments = []
            self._render_attachments()
        if len(conv["messages"]) == 1 or (len(conv["messages"]) == 2 and conv["messages"][0]["role"] != "user"):
            conv["title"] = text[:30] + ("..." if len(text) > 30 else "")
            row = self.conv_list.itemWidget(self.conv_list.item(self.current_conv_id))
            if isinstance(row, ConversationRow):
                row.set_title(conv["title"])
                self._set_chat_title(conv["title"])
            if conv.get("db_id") is not None and self._db_ready:
                _run_async_in_thread(lambda: chat_db.update_conversation_title(conv["db_id"], conv["title"]))

        self.input_box.clear()

        if conv.get("db_id") is not None and self._db_ready:
            _run_async_in_thread(lambda: chat_db.add_message(conv["db_id"], "user", text))

        self._is_streaming = True
        self._repetition_tripped = False
        self._repetition_info = None
        # Flips the button into its stop role; no setText("...") here, that
        # would overwrite the label _update_send_button_state just set.
        self._update_send_button_state()

        messages = list(conv["messages"])
        # The prompt lives on the conversation, not in the transcript, so the
        # DB rows stay clean and editing it never rewrites history.
        prompt = conv.get("system_prompt", "").strip()
        if prompt:
            messages.insert(0, {"role": "system", "content": prompt})

        self._stream_worker = ChatStreamWorker(
            self.api, model_name, messages, 0.7, self._thinking_on,
            max_tokens=DEFAULT_MAX_TOKENS,
        )
        self._stream_thread = QThread()
        self._stream_worker.moveToThread(self._stream_thread)

        self._stream_conv = conv
        self._stream_full_response = ""
        self._stream_reasoning = ""
        self._stream_model_name = model_name
        self._stream_started_at = time.time()
        self._stream_generation += 1
        self._stats_final_pending = False
        self._stats_final_retries = 0

        conv["messages"].append({"role": "assistant", "content": "", "_model": model_name})
        self._stream_render_timer.start()
        self._stats_timer.start()
        # Append-only: a full rebuild here destroyed every earlier bubble and
        # the replacements only painted a turn later — the blank frame.
        self._append_new_message_rows(conv)

        # Bound-method callbacks: queued to the main thread (AutoConnection).
        self._stream_worker.token_received.connect(self._on_stream_token)
        # Keep completion bound to this QObject so Qt queues it to the GUI thread.
        self._stream_worker.finished.connect(self._on_stream_completed)
        self._stream_worker.error.connect(self._on_stream_error)

        self._stream_thread.started.connect(self._stream_worker.run)
        self._stream_worker.finished.connect(self._stream_thread.quit)
        self._stream_worker.error.connect(self._stream_thread.quit)
        self._stream_thread._worker = self._stream_worker
        self._stream_thread.start()

    def _on_stream_token(self, kind: str, token: str):  # main thread
        if self._stream_conv is None:
            return
        msg = self._stream_conv["messages"][-1]
        if kind == "reasoning":
            self._stream_reasoning += token
            msg["_reasoning"] = self._stream_reasoning
        else:
            self._stream_full_response += token
            msg["content"] = self._stream_full_response
        self._check_repetition_guard()

    def _check_repetition_guard(self) -> bool:
        """Trip the repetition guard if the model has fallen into a loop.

        Runs on every token, so it only inspects the tail of the accumulated
        text (see ``lmloader.gui.repetition``). The answer so far is preserved —
        we cut the stream, we do not discard the user's tokens — and a notice is
        appended so the truncated output is never mistaken for a complete one.
        """
        if self._repetition_tripped:
            return True
        # Judge reasoning + content together: the degenerate loop in practice
        # shows up in the chain-of-thought block, and a model stuck there never
        # reaches content at all.
        probe = self._stream_reasoning + self._stream_full_response
        hit = detect_repetition_loop(probe)
        if hit is None:
            return False

        self._repetition_tripped = True
        self._repetition_info = hit
        worker = self._stream_worker
        if worker is not None:
            worker.stop()
        # Finish the turn on the GUI thread: the worker deliberately stays quiet
        # after stop() so this is the single place that resets streaming state.
        self._on_stream_finished(truncated=True, stopped=False)
        return True

    def _on_stream_finished(self, truncated: bool = False, stopped: bool = False):  # main thread
        conv = self._stream_conv or {}
        self._is_streaming = False
        self._stream_render_timer.stop()
        self._stats_timer.stop()
        self._update_send_button_state()
        response = self._stream_full_response
        msg = conv.get("messages", [{}])[-1]
        # Keep the reasoning text (collapsed) so it can be expanded on demand;
        # only the final answer is persisted to the chat DB.
        msg["_reasoning_open"] = False
        notice = ""
        if stopped:
            notice = tr("chat.stopped_notice")
        elif self._repetition_tripped:
            notice = tr("chat.repetition_notice")
        if not response:
            msg["content"] = notice or tr("chat.empty_response")
        elif notice:
            msg["content"] = response + "\n\n" + notice
        self._render_messages()
        self._poll_generation_stats(final=True)
        if response and conv.get("db_id") is not None and self._db_ready:
            _run_async_in_thread(
                lambda r=response, cid=conv.get("db_id"): chat_db.add_message(cid, "assistant", r)
            )
        self._cleanup_stream_thread()
        self._repetition_tripped = False
        self._repetition_info = None

    def _on_stream_completed(self):
        self._on_stream_finished()

    def _on_stream_error(self, err: str):  # main thread
        conv = self._stream_conv or {}
        self._is_streaming = False
        self._stream_render_timer.stop()
        self._stats_timer.stop()
        self._update_send_button_state()
        self.send_btn.setText(tr("chat.send"))
        conv["messages"][-1]["content"] = tr("chat.error_prefix").format(err=err)
        self._render_messages()
        self._cleanup_stream_thread()

    def _poll_generation_stats(self, final: bool = False):
        if self._stats_refreshing:
            self._stats_final_pending = self._stats_final_pending or final
            return
        if not self._is_streaming and not final:
            return
        conv = self._stream_conv
        model_name = self._stream_model_name
        started_at = self._stream_started_at
        generation = self._stream_generation
        if conv is None or not model_name or not started_at:
            return

        self._stats_refreshing = True

        def fetch():
            return self.api.get_loaded_models()

        def on_result(loaded):
            self._stats_refreshing = False
            if generation != self._stream_generation:
                return
            elapsed = max(0.0, time.time() - started_at)
            item = next(
                (entry for entry in loaded
                 if entry.get("model", {}).get("name") == model_name),
                None,
            )
            metrics = (item or {}).get("metrics") or {}
            if metrics.get("ts", 0) < started_at:
                metrics = {}
            msg = conv["messages"][-1]
            if final and not any(
                key in metrics for key in ("prompt_tokens", "gen_tokens", "tg_final")
            ):
                # 引擎那条收尾行偶尔比 SSE 的 [DONE] 晚几毫秒才被 stderr 读者
                # 线程解析到。当场清掉就是"这个模型没有速度"，所以先重试几次。
                if self._stats_final_retries < 3:
                    self._stats_final_retries += 1
                    QTimer.singleShot(
                        300, lambda: self._poll_generation_stats(final=True)
                    )
                    return
                msg.pop("_stats", None)
            else:
                msg["_stats"] = self._format_generation_stats(
                    metrics, elapsed, final, (item or {}).get("ctx_size")
                )
            self._update_message_stats(conv)
            if self._stats_final_pending:
                self._stats_final_pending = False
                QTimer.singleShot(0, lambda: self._poll_generation_stats(final=True))

        def on_error(_err):
            self._stats_refreshing = False
            if generation != self._stream_generation:
                return
            if self._stats_final_pending:
                self._stats_final_pending = False
                QTimer.singleShot(0, lambda: self._poll_generation_stats(final=True))

        run_in_thread(fetch, on_result, on_error)

    def _format_generation_stats(
        self, metrics: dict, elapsed: float, final: bool, context_limit
    ) -> str:
        if not metrics:
            return tr("chat.stats_elapsed").format(elapsed=f"{elapsed:.1f}")
        # 实时快照（NInfer 从 /stats 计数器算出来的）只有速率，没有 prompt 数
        # 和累计 token —— 硬塞进完整模板会得到一串 "-"，所以单独一句话。
        if (
            not final
            and metrics.get("live")
            and metrics.get("prompt_tokens") is None
            and metrics.get("n_gen") is None
        ):
            live_speed = metrics.get("tg_3s") or metrics.get("tg")
            if live_speed is None:
                return tr("chat.stats_elapsed").format(elapsed=f"{elapsed:.1f}")
            return tr("chat.stats_live").format(
                elapsed=f"{elapsed:.1f}", speed=f"{live_speed:.1f}"
            )
        prompt_count = metrics.get("prompt_tokens")
        generated_count = metrics.get("gen_tokens" if final else "n_gen")
        speed = (
            metrics.get("tg_final") or metrics.get("tg")
            if final else metrics.get("tg_3s") or metrics.get("tg")
        )
        prompt_speed = metrics.get("prompt_tps")
        context_used = (
            prompt_count + generated_count
            if prompt_count is not None and generated_count is not None
            else None
        )
        return tr("chat.stats").format(
            elapsed=f"{elapsed:.1f}",
            prompt=f"{prompt_count:,}" if prompt_count is not None else "-",
            prompt_speed=f"{prompt_speed:.1f}" if prompt_speed is not None else "-",
            generated=f"{generated_count:,}" if generated_count is not None else "-",
            speed=f"{speed:.1f}" if speed is not None else "-",
            context_used=f"{context_used:,}" if context_used is not None else "-",
            context_limit=f"{int(context_limit):,}" if context_limit else "-",
        )

    def _is_current_conversation(self, conv: dict) -> bool:
        return (
            self.current_conv_id is not None
            and 0 <= self.current_conv_id < len(self.conversations)
            and self.conversations[self.current_conv_id] is conv
        )

    def _cleanup_stream_thread(self):
        """Retire the stream QThread without ever destroying a running one.

        ``_on_stream_finished`` is called from the main thread on the stop and
        repetition-guard paths, and on those paths the worker deliberately does
        NOT emit ``finished()`` (see ``ChatStreamWorker.run``) — so
        ``worker.finished -> thread.quit`` never fires and the thread's event
        loop is still sitting in ``exec()``.

        Calling ``deleteLater()`` on a QThread that is still running makes Qt
        destroy the C++ object while the OS thread is alive, which terminates
        the process with 0xC0000409 (the exact failure mode
        ``run_in_thread`` documents in this very module). So: ask the loop to
        quit, and defer the deletion until the thread actually reports finished.

        ``wait()`` is deliberately not used here — the thread can be parked in
        a blocking socket read, and blocking the GUI thread on it would freeze
        the window for as long as the read takes.
        """
        thread = self._stream_thread
        if thread is None:
            self._stream_worker = None
            self._stream_conv = None
            return
        self._stream_thread = None

        if thread.isRunning():
            # Keep a Python reference too: dropping the page's last reference
            # to a running QThread destroys its C++ object and aborts the app.
            self._retired_stream_threads.add(thread)
            thread.finished.connect(self._on_stream_thread_finished)
            thread.quit()
            if thread.isFinished():
                self._release_stream_thread(thread)
        else:
            thread.deleteLater()

        self._stream_worker = None
        self._stream_conv = None

    def _on_stream_thread_finished(self):
        thread = self.sender()
        if isinstance(thread, QThread):
            self._release_stream_thread(thread)

    def _release_stream_thread(self, thread: QThread):
        if thread not in self._retired_stream_threads:
            return
        self._retired_stream_threads.remove(thread)
        thread.deleteLater()

    def on_navigate(self):
        self._load_models()
