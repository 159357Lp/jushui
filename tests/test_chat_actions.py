"""Tests for the chat bubble actions and the attachment pipeline.

Three user-reported problems are pinned here:
  * copy/save buttons showed text labels on every bubble — wanted icons
  * the user's own message carried copy/save — not wanted
  * attachments were capped at 200 KB, which blocked every image
"""

import base64
import inspect
import struct
import zlib
from pathlib import Path

import pytest

from lmloader.gui.i18n import tr
from lmloader.gui.pages.chat import ChatPage, IMAGE_EXTS, TEXT_EXTS


# --- a real 2x2 PNG, built without external deps ---------------------------

def _png_bytes() -> bytes:
    def chunk(typ, data):
        c = typ + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 2 for _ in range(2))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class _FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}

    def get_loaded_models(self):
        return []

    def list_conversations(self):
        return []


@pytest.fixture
def page(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(ChatPage, "_init_chat_db", lambda self: None)
    p = ChatPage(_FakeApi())
    p._tmp = tmp_path
    yield p
    p.deleteLater()


# --- icon-only actions -----------------------------------------------------

def test_user_bubble_has_no_action_row():
    """Regression: the user's own message used to carry copy/save too."""
    src = inspect.getsource(ChatPage._append_message_bubble)
    assert "_message_action_row" not in src, (
        "user bubble must not render a copy/save row"
    )


def test_assistant_bubble_still_has_the_action_row():
    src = inspect.getsource(ChatPage._append_assistant_message)
    assert "_message_action_row" in src


def test_action_buttons_are_icon_only(qapp):
    row = ChatPage._message_action_row(ChatPage.__new__(ChatPage), "文本", "a.md")
    from PySide6.QtWidgets import QPushButton
    btns = row.findChildren(QPushButton)
    assert len(btns) == 2
    for b in btns:
        assert b.text() == "", "buttons must show an icon, not a text label"
        assert not b.icon().isNull()
        assert b.toolTip(), "the tooltip must carry the label"
        assert b.width() <= 32 and b.height() <= 28


def test_icons_module_exposes_the_needed_glyphs():
    from lmloader.gui import icons
    for fn in ("copy_icon", "download_icon"):
        assert hasattr(icons, fn), f"icons.{fn} missing"


def test_download_icon_renders_a_non_empty_pixmap(qapp):
    from lmloader.gui.icons import download_icon
    icon = download_icon("#888888", 15)
    assert not icon.isNull()
    assert not icon.pixmap(15, 15).isNull()


@pytest.fixture
def code_page(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(ChatPage, "_init_chat_db", lambda self: None)
    page = ChatPage(_FakeApi())
    page.resize(1000, 760)
    conv = {
        "title": "代码块验证", "model_name": "probe-model", "system_prompt": "",
        "messages": [
            {"role": "user", "content": "给我一段 Python"},
            {"role": "assistant", "content": "先看说明：\n\n```python\nprint('ok')\n```\n\n这段可以直接运行。",
             "_model": "probe-model"},
        ],
    }
    page.conversations = [conv]
    page.current_conv_id = 0
    page._render_messages()
    page._stream_render_timer.stop()
    page._stats_timer.stop()
    yield page, conv
    page.deleteLater()


# --- separate code blocks -------------------------------------------------

def test_fenced_code_is_split_from_prose():
    text = "前文\n\n```python\nprint(1)\n```\n\n后文"
    assert ChatPage._split_code_blocks(text) == [
        ("text", "", "前文\n\n"),
        ("code", "python", "print(1)\n"),
        ("text", "", "\n\n后文"),
    ]


def test_unclosed_fence_becomes_a_live_code_block():
    assert ChatPage._split_code_blocks("```js\nconst x = 1;") == [
        ("code", "js", "const x = 1;"),
    ]


def test_inline_triple_backticks_are_not_a_fenced_block():
    text = "行内 ```python 不是围栏代码"
    assert ChatPage._split_code_blocks(text) == [("text", "", text)]


@pytest.mark.parametrize("language, extension", [
    ("python", ".py"), ("js", ".js"), ("typescript", ".ts"),
    ("json", ".json"), ("yaml", ".yml"), ("bash", ".sh"),
    ("cpp", ".cpp"), ("c++", ".cpp"), ("csharp", ".cs"),
    ("powershell", ".ps1"), ("markdown", ".md"), ("unknown", ".txt"),
])
def test_code_save_uses_a_language_extension(language, extension):
    assert ChatPage._code_extension(language) == extension


def test_assistant_code_card_is_not_inside_the_prose_label(code_page):
    page, _ = code_page
    from PySide6.QtWidgets import QFrame, QLabel, QPlainTextEdit
    row = page._message_rows[-1]
    cards = row.findChildren(QFrame, "codeCard")
    assert len(cards) == 1
    editor = cards[0].findChild(QPlainTextEdit, "codeBlockText")
    assert editor is not None and editor.toPlainText() == "print('ok')\n"
    assert cards[0].findChild(QLabel, "codeLanguage").text() == "Python"
    prose = "\n".join(
        label.text() for label in row.findChildren(QLabel, "messageBody")
    )
    assert "先看说明" in prose and "这段可以直接运行" in prose
    assert "print('ok')" not in prose and "<pre" not in prose


def test_each_code_card_has_its_own_copy_and_save_actions(code_page, monkeypatch):
    page, _ = code_page
    from PySide6.QtWidgets import QFrame, QPushButton
    copied, saved = [], []
    monkeypatch.setattr(page, "_copy_text", copied.append)
    monkeypatch.setattr(page, "_save_text", lambda *args: saved.append(args))
    buttons = page._message_rows[-1].findChild(QFrame, "codeCard").findChildren(QPushButton)
    assert len(buttons) == 2
    buttons[0].click()
    buttons[1].click()
    assert copied == ["print('ok')\n"]
    assert saved == [("print('ok')\n", "code-1.py", "python")]
    assert all(not button.text() and not button.icon().isNull() for button in buttons)


def test_stream_update_updates_the_code_card_without_rebuilding_rows(code_page, monkeypatch):
    page, conv = code_page
    from PySide6.QtWidgets import QFrame, QPlainTextEdit
    row = page._message_rows[-1]
    editor = row.findChild(QPlainTextEdit, "codeBlockText")
    page._is_streaming = True
    page._stream_conv = conv
    monkeypatch.setattr(page, "_render_messages", lambda: pytest.fail("不应整页重建"))
    conv["messages"][-1]["content"] = (
        "先看说明：\n\n```python\nprint('ok')\nprint('new')\n```\n\n这段可以直接运行。"
    )
    page._render_stream_update()
    assert page._message_rows[-1] is row
    assert row.findChild(QPlainTextEdit, "codeBlockText") is editor
    assert editor.toPlainText() == "print('ok')\nprint('new')\n"


def test_code_card_theme_bindings_follow_retheme(code_page, qapp):
    from PySide6.QtWidgets import QFrame
    from lmloader.gui import styles

    page, _ = code_page
    before = styles.current_theme
    try:
        styles.apply_theme(qapp, "dark")
        page.retheme()
        card = page._message_rows[-1].findChild(QFrame, "codeCard")
        old = card.styleSheet()
        styles.apply_theme(qapp, "dark", {"bg": "#010203", "border": "#040506"})
        page.retheme()
        card = page._message_rows[-1].findChild(QFrame, "codeCard")
        assert card.styleSheet() != old
        assert "#010203" in card.styleSheet() and "#040506" in card.styleSheet()
    finally:
        styles.apply_theme(qapp, before)


# --- save formats ----------------------------------------------------------

def test_code_save_writes_raw_source_with_extension(code_page, tmp_path, monkeypatch):
    page, _ = code_page
    from lmloader.gui.pages import chat_messages
    calls = []

    def choose(*args):
        calls.append(args)
        return str(tmp_path / "snippet"), "Python (*.py)"

    monkeypatch.setattr(chat_messages.QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(page, "_toast", lambda message: None)
    page._save_text("print('raw')\n", "code-1.py", "python")
    assert (tmp_path / "snippet.py").read_bytes() == b"print('raw')\n"
    assert "(*.py)" in calls[0][3]


def test_text_message_save_really_removes_markdown(code_page, tmp_path, monkeypatch):
    page, _ = code_page
    from lmloader.gui.pages import chat_messages

    monkeypatch.setattr(
        chat_messages.QFileDialog, "getSaveFileName",
        lambda *args: (str(tmp_path / "answer"), "Text (*.txt)"),
    )
    monkeypatch.setattr(page, "_toast", lambda message: None)
    page._save_text("**结论**\n\n```python\nprint('raw')\n```", "answer.md")
    saved = (tmp_path / "answer.txt").read_text(encoding="utf-8")
    assert saved == "结论\n\nprint('raw')"


def test_conversation_markdown_preserves_fences_and_flattens_multimodal_content():
    conv = {
        "title": "保存验证",
        "messages": [
            {"role": "system", "content": "只回答结论"},
            {"role": "user", "content": [
                {"type": "text", "text": "看看代码"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ]},
            {"role": "assistant", "content": "```json\n{\"ok\": true}\n```"},
        ],
    }
    saved = ChatPage._conversation_text(conv)
    assert saved.startswith("# 保存验证\n")
    assert "## 系统" in saved and "## 你" in saved and "## 助手" in saved
    assert "[已附加 1 张图片]" in saved
    assert "```json\n{\"ok\": true}\n```" in saved


def test_plain_conversation_keeps_code_but_drops_markdown_markers():
    conv = {"title": "TXT", "messages": [
        {"role": "assistant", "content": "## 结论\n\n**可用**\n\n```js\nconst x = 1;\n```"},
    ]}
    saved = ChatPage._conversation_text(conv, plain=True)
    assert saved == "TXT\n\n助手\n结论\n\n可用\n\nconst x = 1;\n"


# --- attachment size limits -----------------------------------------------

def test_the_200kb_ceiling_is_gone():
    src = inspect.getsource(ChatPage._add_attachment)
    assert "200 * 1024" not in src
    assert "attach_too_large" not in src


def _page_source() -> str:
    """ChatPage 的方法按职责搬进了 pages/chat_*.py，正文要按 MRO 拼起来读。"""
    parts = [inspect.getsource(ChatPage)]
    parts += [
        inspect.getsource(cls) for cls in ChatPage.__mro__[1:]
        if getattr(cls, "__module__", "").startswith("lmloader.gui.pages")
    ]
    return "".join(parts)


def test_text_cap_is_measured_in_characters_not_bytes():
    """UTF-8 CJK costs 3 bytes/char; a byte cap would cut Chinese to 1/3."""
    assert "TEXT_PREVIEW_LIMIT = 400_000" in _page_source()


def test_a_file_over_the_old_200kb_limit_is_accepted(page):
    big = page._tmp / "big.txt"
    big.write_text("line\n" * 100_000, encoding="utf-8")   # ~500 KB
    assert big.stat().st_size > 200 * 1024
    page._add_attachment(str(big))
    assert len(page._attachments) == 1
    assert page._attachments[0]["kind"] == "text"
    assert page._attachments[0]["text"]


def test_chinese_file_is_not_truncated_by_a_byte_cap(page):
    cn = page._tmp / "cn.txt"
    # 7 chars per line x 40_000 lines ~= 280k characters (1.2 MB on disk).
    # Under the 400k CHARACTER cap, well over the old 200 KB BYTE cap —
    # exactly the case a byte-based limit would wrongly truncate.
    cn.write_text("中文字符测试\n" * 40_000, encoding="utf-8")
    page._add_attachment(str(cn))
    entry = page._attachments[0]
    assert cn.stat().st_size > 200 * 1024, "must exceed the old byte ceiling"
    assert not entry.get("note"), (
        f"CJK text must not be wrongly truncated (got note={entry.get('note')!r})"
    )
    assert entry["text"], "content must be intact"


def test_an_oversized_file_is_truncated_with_a_visible_note(page):
    big = page._tmp / "huge.txt"
    big.write_text("x" * 500_000, encoding="utf-8")
    page._add_attachment(str(big))
    entry = page._attachments[0]
    assert entry.get("note"), "a truncated file must say so"
    assert len(entry["text"]) == ChatPage.TEXT_PREVIEW_LIMIT


# --- image attachments -----------------------------------------------------

def test_image_extensions_cover_the_common_formats():
    for ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
        assert ext in IMAGE_EXTS


def test_image_becomes_a_data_uri(page):
    img = page._tmp / "x.png"
    png = _png_bytes()
    img.write_bytes(png)
    page._add_attachment(str(img))
    entry = page._attachments[0]
    assert entry["kind"] == "image"
    assert entry["data_uri"].startswith("data:image/png;base64,")
    assert base64.b64decode(entry["data_uri"].split(",", 1)[1]) == png


def test_image_jpeg_mime_is_correct(page):
    img = page._tmp / "x.jpg"
    img.write_bytes(_png_bytes())        # content is really PNG, name says jpg
    page._add_attachment(str(img))
    assert page._attachments[0]["data_uri"].startswith("data:image/jpeg;base64,")


def test_image_never_goes_into_the_text_prompt(page):
    """An image pasted as text is useless and would blow the context."""
    img = page._tmp / "y.png"
    img.write_bytes(_png_bytes())
    page._add_attachment(str(img))
    assert page._attachment_payload() == ""


def test_image_content_uses_openai_multimodal_shape(page):
    img = page._tmp / "z.png"
    img.write_bytes(_png_bytes())
    page._add_attachment(str(img))
    content = page._build_user_content("这是什么颜色")
    assert isinstance(content, list)
    assert [p["type"] for p in content] == ["text", "image_url"]
    assert content[1]["image_url"]["url"].startswith("data:image/")


def test_image_only_message_has_no_empty_text_part(page):
    img = page._tmp / "w.png"
    img.write_bytes(_png_bytes())
    page._add_attachment(str(img))
    content = page._build_user_content("")
    assert [p["type"] for p in content] == ["image_url"]


def test_text_only_content_stays_a_plain_string(page):
    """Regression guard: the engine and the DB both expect a string here."""
    txt = page._tmp / "a.txt"
    txt.write_text("hello", encoding="utf-8")
    page._add_attachment(str(txt))
    assert isinstance(page._build_user_content("问题"), str)


def test_text_and_image_together(page):
    txt = page._tmp / "b.md"
    txt.write_text("# doc", encoding="utf-8")
    img = page._tmp / "c.png"
    img.write_bytes(_png_bytes())
    page._add_attachment(str(txt))
    page._add_attachment(str(img))
    content = page._build_user_content("总结")
    assert isinstance(content, list)
    assert [p["type"] for p in content] == ["text", "image_url"]
    assert "```" in page._attachment_payload(), "text still rides in the prompt"


# --- rendering list content -----------------------------------------------

def test_content_to_text_handles_plain_string():
    assert ChatPage._content_to_text("hello") == "hello"


def test_content_to_text_flattens_multimodal_parts():
    """Rendering must not assume str: an image turn is stored as a list."""
    content = [
        {"type": "text", "text": "问题"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]
    out = ChatPage._content_to_text(content)
    assert "问题" in out
    assert "1" in out


def test_content_to_text_handles_none_and_empty_list():
    assert ChatPage._content_to_text(None) == ""
    assert ChatPage._content_to_text([]) == ""


def test_content_to_text_ignores_unknown_part_types():
    content = [{"type": "text", "text": "hi"}, {"type": "weird", "x": 1}]
    assert "hi" in ChatPage._content_to_text(content)


# --- i18n ------------------------------------------------------------------

def test_new_attachment_keys_exist_in_both_languages():
    from lmloader.gui.i18n import TRANSLATIONS
    for key in ("chat.attach_truncated", "chat.attach_binary",
                "chat.attach_image", "chat.attached_images"):
        assert key in TRANSLATIONS["zh"], f"zh missing {key}"
        assert key in TRANSLATIONS["en"], f"en missing {key}"


def test_text_extension_table_is_not_empty():
    assert ".md" in TEXT_EXTS
    assert ".json" in TEXT_EXTS


def test_translations_stay_aligned():
    from lmloader.gui.i18n import TRANSLATIONS
    zh, en = TRANSLATIONS["zh"], TRANSLATIONS["en"]
    assert set(zh) == set(en), "zh/en key sets diverged"