"""「常驻」标记：存得住、传得进、界面勾得上，且只豁免自动路径。

路由模型没有 decision_type 这个 GGUF 键，身份不能押在文件格式上。这个标记
是运行配置里的一等键：DB 存它、API 收它、齿轮对话框勾它，加载时与决策模型
合成同一条钉选判据。每条判据配反向对照：没勾的不能被顺手豁免，显式卸载和
退出清理照常卸。
"""
from __future__ import annotations

import asyncio
import importlib
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

db_mod = importlib.import_module("lmloader.infra.database")
from lmloader.api.routes import models as m  # noqa: E402


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db_mod.db, "db_path", tmp_path / "lmloader.db")
    asyncio.run(db_mod.db.init())
    return db_mod.db


def test_resident_survives_a_save_and_read(fresh_db):
    asyncio.run(fresh_db.save_run_config("router.gguf",
                                         {"ctx_size": 4096, "resident": True}))
    got = asyncio.run(fresh_db.get_run_config("router.gguf"))
    assert got["resident"] is True, got
    assert got["ctx_size"] == 4096

def test_resident_defaults_to_false_and_can_be_turned_off(fresh_db):
    asyncio.run(fresh_db.save_run_config("chat.gguf", {"ctx_size": 4096}))
    assert asyncio.run(fresh_db.get_run_config("chat.gguf"))["resident"] is False
    asyncio.run(fresh_db.save_run_config("chat.gguf",
                                         {"ctx_size": 4096, "resident": True}))
    asyncio.run(fresh_db.save_run_config("chat.gguf",
                                         {"ctx_size": 4096, "resident": False}))
    assert asyncio.run(fresh_db.get_run_config("chat.gguf"))["resident"] is False

def test_resident_names_query_lists_only_the_ticked_ones(fresh_db):
    asyncio.run(fresh_db.save_run_config("router.gguf", {"resident": True}))
    asyncio.run(fresh_db.save_run_config("chat.gguf", {"resident": False}))
    assert asyncio.run(fresh_db.list_run_config_resident_names()) == {"router.gguf"}

def test_old_database_gains_the_column_without_losing_rows(fresh_db):
    """迁移判据：旧库没有这一列，init 必须补上且不动已有行。"""
    asyncio.run(fresh_db.save_run_config("router.gguf",
                                         {"ctx_size": 8192, "resident": True}))
    import aiosqlite

    async def drop():
        async with aiosqlite.connect(fresh_db.db_path) as conn:
            await conn.execute("ALTER TABLE model_run_configs DROP COLUMN resident")
            await conn.commit()

    asyncio.run(drop())
    asyncio.run(fresh_db.init())
    got = asyncio.run(fresh_db.get_run_config("router.gguf"))
    assert got["ctx_size"] == 8192, "补列不能把已有配置抹掉"
    assert got["resident"] is False, "旧行没有这个标记，默认必须是没勾"


# ---------- API：收得进、回显得出 ----------

@pytest.fixture
def api_stub(monkeypatch):
    store = {"saved": None, "written": None}
    model = SimpleNamespace(name="t.gguf", metadata={}, quantization="Q8_0",
                            to_dict=lambda: {"name": "t.gguf"})

    async def get_model_by_name(_name):
        return model

    async def get_run_config(_name):
        return store["saved"]

    async def save_run_config(_name, cfg):
        store["written"] = dict(cfg)
        store["saved"] = dict(cfg)
        return cfg

    monkeypatch.setattr(m.db, "get_model_by_name", get_model_by_name)
    monkeypatch.setattr(m.db, "get_run_config", get_run_config)
    monkeypatch.setattr(m.db, "save_run_config", save_run_config)
    return store

def test_post_config_accepts_resident_and_get_echoes_it(api_stub):
    body = m.RunConfigBody(resident=True)
    out = asyncio.run(m.save_model_run_config("t.gguf", body))
    assert out["config"]["resident"] is True, out
    echoed = asyncio.run(m.get_model_run_config("t.gguf"))
    assert echoed["config"]["resident"] is True

def test_post_without_resident_keeps_the_saved_flag(api_stub):
    """反向对照：只改上下文的保存不能把常驻勾顺手抹掉。"""
    api_stub["saved"] = {"ctx_size": 4096, "resident": True}
    asyncio.run(m.save_model_run_config("t.gguf", m.RunConfigBody(ctx_size=8192)))
    assert api_stub["written"]["resident"] is True, api_stub["written"]
    assert api_stub["written"]["ctx_size"] == 8192

def test_unsaved_model_reports_resident_false(api_stub):
    out = asyncio.run(m.get_model_run_config("t.gguf"))
    assert out["config"]["resident"] is False


# ---------- 齿轮对话框：勾得上、存得进 ----------

@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app

def _dialog(qt_app, resident):
    from lmloader.gui.pages.models_config_dialog import ModelConfigDialog
    cfg = {"saved": True, "config": {"ctx_size": 4096, "resident": resident},
           "model": {"metadata": {}, "architecture": "qwen2"}}
    dlg = ModelConfigDialog(api=object(), model_name="router.gguf", config=cfg)
    dlg.setAttribute(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.WA_DontShowOnScreen)
    return dlg

def test_dialog_shows_and_saves_the_resident_flag(qt_app):
    dlg = _dialog(qt_app, True)
    assert dlg.resident_chk.isChecked() is True
    assert dlg._values()["resident"] is True
    dlg.resident_chk.setChecked(False)
    assert dlg._values()["resident"] is False
    dlg.deleteLater()

def test_dialog_without_the_flag_starts_unticked(qt_app):
    dlg = _dialog(qt_app, False)
    assert dlg.resident_chk.isChecked() is False
    assert dlg._values()["resident"] is False
    dlg.deleteLater()

def test_resident_strings_exist_in_both_languages():
    from lmloader.gui.i18n import TRANSLATIONS
    for key in ("models.cfg_resident", "models.cfg_resident_text",
                "models.cfg_resident_tip", "models.resident_badge"):
        for lang in ("zh", "en"):
            assert key in TRANSLATIONS[lang], f"{key} missing in {lang}"