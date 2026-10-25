"""下载配置保存：只有真变化才进 ConfigGuardian，且必须能落盘。"""

import asyncio
from types import SimpleNamespace

import pytest
import yaml
from fastapi import HTTPException


@pytest.fixture
def cfg_file(tmp_path, monkeypatch):
    # Load the settings singleton BEFORE chdir: it reads config.yaml relative to
    # cwd, and the throwaway fixture config is not a full app config.
    import lmloader.config  # noqa: F401

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text("ollama_dir: E:/models\n", encoding="utf-8")
    return path


def _body(**kwargs):
    from lmloader.api.routes.ollama import DownloadConfigBody

    return DownloadConfigBody(**kwargs)


def _guardian_calls(monkeypatch, approved=True):
    from lmloader.api.routes import ollama

    seen = {"submit": [], "waited": 0}

    async def fake_submit(**kwargs):
        seen["submit"].append(kwargs)
        return object()

    async def fake_wait(_req, timeout=300):
        seen["waited"] += 1
        assert timeout == 300, "guardian window changed; revisit the client timeout"
        return approved

    monkeypatch.setattr(ollama.config_guardian, "submit", fake_submit)
    monkeypatch.setattr(ollama.config_guardian, "wait_for_approval", fake_wait)
    return ollama, seen


def test_theme_only_save_does_not_ask_for_approval(cfg_file, monkeypatch):
    """The settings page always posts both keys; an unchanged value must not
    turn every theme save into a consent dialog."""
    ollama, seen = _guardian_calls(monkeypatch)

    result = asyncio.run(
        ollama.set_download_config(_body(proxy="", ollama_dir="E:/models"))
    )

    assert result == {
        "status": "ok",
        "changed": [],
        "proxy": "",
        "ollama_dir": "E:/models",
    }
    assert seen["submit"] == [], "guardian was asked to approve a no-op"
    assert seen["waited"] == 0


def test_real_change_still_goes_through_guardian_and_writes(
        cfg_file, monkeypatch):
    import lmloader.config as config_mod

    dummy = SimpleNamespace(
        _config=SimpleNamespace(proxy="", ollama_dir="")
    )
    monkeypatch.setattr(config_mod, "settings", dummy)
    ollama, seen = _guardian_calls(monkeypatch)

    result = asyncio.run(
        ollama.set_download_config(
            _body(proxy="http://127.0.0.1:7890", ollama_dir="E:/models")
        )
    )

    assert result["changed"] == ["proxy"]
    assert seen["submit"][0]["parameters"] == {"proxy": "http://127.0.0.1:7890"}
    assert seen["waited"] == 1
    stored = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    assert stored["proxy"] == "http://127.0.0.1:7890"
    assert dummy._config.proxy == "http://127.0.0.1:7890"


def test_rejected_change_is_not_written(cfg_file, monkeypatch):
    ollama, _seen = _guardian_calls(monkeypatch, approved=False)

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            ollama.set_download_config(
                _body(proxy="http://127.0.0.1:7890", ollama_dir="E:/models")
            )
        )

    assert excinfo.value.status_code == 403
    stored = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    assert (stored.get("proxy") or "") == ""
