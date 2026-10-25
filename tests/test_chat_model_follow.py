"""对话页模型下拉框必须跟着“实际已加载”的模型走。

用户报的现象：明明加载的是 coder 模型，对话却用了下拉框里那个历史会话的
Qwen3.6（未加载）。发送时后端 JIT 把这个历史模型拉起来，于是报
"image input is not supported"；已加载的模型一次都没用上。

原因有两个：切会话/重绘会把下拉框改回 ``conv["model_name"]``；模型列表
刷新时又只认“上次选中项”，哪怕它已经卸载。

这里钉住四条行为：
  * 没有历史选择时，填充落在已加载模型上
  * 上次选择已卸载 → 跟随已加载模型
  * 上次选择仍已加载 → 保留（手动切换不被抢）
  * 切会话不得动下拉框；回答气泡保留各自的模型名
"""

import pytest
from PySide6.QtWidgets import QApplication, QLabel


class _FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}

    def get_loaded_models(self):
        return []

    def list_conversations(self):
        return []


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def page(qapp, monkeypatch):
    from lmloader.gui.pages import chat as chat_mod

    monkeypatch.setattr(chat_mod.ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(chat_mod.ChatPage, "_init_chat_db", lambda self: None)
    p = chat_mod.ChatPage(_FakeApi())
    yield p
    p.deleteLater()


def _all_models(*names):
    return [{"name": name} for name in names]


def _loaded(*names):
    return [
        {"model": {"name": name}, "port": 8100, "engine_kind": "gguf"}
        for name in names
    ]


def _conv(model_name, messages):
    return {
        "title": "t",
        "model_name": model_name,
        "system_prompt": "",
        "messages": messages,
    }


# ------------------------------------------------------------ auto follow

def test_first_fill_selects_a_loaded_model(page):
    """没有任何历史选择时，落点必须是已加载模型（列表也按已加载优先）。"""
    page._populate_model_combo(_all_models("a.gguf", "b.gguf"), _loaded("b.gguf"))
    assert page.model_combo.currentData() == "b.gguf"


def test_unloaded_previous_selection_follows_the_loaded_model(page):
    """上次选中的模型被卸载后，刷新必须改跟已加载的那个。"""
    page._populate_model_combo(_all_models("a.gguf", "b.gguf"), _loaded("a.gguf"))
    assert page.model_combo.currentData() == "a.gguf"

    page._populate_model_combo(_all_models("a.gguf", "b.gguf"), _loaded("b.gguf"))
    assert page.model_combo.currentData() == "b.gguf", \
        "下拉框仍指着未加载的模型，发送会把它 JIT 拉起"


def test_loaded_manual_choice_is_kept(page):
    """多个模型同时加载时，用户手动选的那个不能被刷新抢走。"""
    page._populate_model_combo(_all_models("a.gguf", "b.gguf"),
                               _loaded("a.gguf", "b.gguf"))
    page.model_combo.setCurrentIndex(page.model_combo.findData("b.gguf"))
    assert page.model_combo.currentData() == "b.gguf"

    page._populate_model_combo(_all_models("a.gguf", "b.gguf"),
                               _loaded("a.gguf", "b.gguf"))
    assert page.model_combo.currentData() == "b.gguf"


def test_switching_selection_survives_a_mid_load_refresh(page):
    """刚点下的模型还在加载时，一次刷新不能把选择打回别的已加载模型。"""
    page._populate_model_combo(_all_models("a.gguf", "c.gguf"), _loaded("a.gguf"))
    page.model_combo.setCurrentIndex(page.model_combo.findData("c.gguf"))
    page._model_switching = True
    try:
        page._populate_model_combo(_all_models("a.gguf", "c.gguf"), _loaded("a.gguf"))
    finally:
        page._model_switching = False
    assert page.model_combo.currentData() == "c.gguf"


def test_no_loaded_models_keeps_the_previous_choice(page):
    """一个都没加载时没有可跟随的目标，保持原选择即可。"""
    page._populate_model_combo(_all_models("a.gguf", "b.gguf"), [])
    page.model_combo.setCurrentIndex(page.model_combo.findData("b.gguf"))
    page._populate_model_combo(_all_models("a.gguf", "b.gguf"), [])
    assert page.model_combo.currentData() == "b.gguf"


# ------------------------------------------------- switching conversations

def test_switching_a_conversation_does_not_override_the_combo(page):
    """回归：切到旧会话时下拉框曾被改回该会话的历史模型（截图那条）。"""
    page._populate_model_combo(_all_models("old.gguf", "coder.gguf"),
                               _loaded("coder.gguf"))
    page.conversations = [
        _conv("old.gguf", [
            {"role": "user", "content": "分析下"},
            {"role": "assistant", "content": "上一轮回答"},
        ])
    ]
    page.current_conv_id = 0

    page._render_messages()

    assert page.model_combo.currentData() == "coder.gguf"


def test_assistant_bubbles_keep_the_model_that_answered(page):
    """换模型后重绘，旧回答的气泡不能被统一改名。"""
    page._populate_model_combo(_all_models("alpha.gguf", "beta.gguf"),
                               _loaded("beta.gguf"))
    page.conversations = [
        _conv("beta.gguf", [
            {"role": "user", "content": "问"},
            {"role": "assistant", "content": "答", "_model": "alpha.gguf"},
        ])
    ]
    page.current_conv_id = 0

    page._render_messages()

    labels = [lab.text() for lab in page._message_rows[-1].findChildren(QLabel)]
    assert "alpha.gguf" in labels
    assert "beta.gguf" not in labels
