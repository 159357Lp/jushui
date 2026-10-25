"""Route-level contract: 掬水 behaves like Ollama's /api/generate|chat|ps."""

import math
import time
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lmloader.api.routes import ollama as ollama_routes
from lmloader.engine.lifecycle import lifecycle


class FakeInstance:
    def __init__(self, name="qwen-test"):
        self.model = types.SimpleNamespace(name=name)
        self.base_url = "http://127.0.0.1:8100"
        self.keep_alive_seconds = "unset"
        self.last_active_at = time.time()

    def apply_keep_alive(self, seconds):
        self.keep_alive_seconds = seconds
        self.touch_activity()

    def touch_activity(self):
        self.last_active_at = time.time()


@pytest.fixture()
def client(monkeypatch):
    app = FastAPI()
    app.include_router(ollama_routes.router)

    inst = FakeInstance()
    proxy_calls = []

    async def fake_find(name):
        return inst

    async def fake_proxy(name, method, path, json_data=None):
        proxy_calls.append((name, path))
        return types.SimpleNamespace(status_code=200, json=lambda: {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"completion_tokens": 1},
        })

    unloaded = []

    async def fake_unload(name):
        unloaded.append(name)
        return True

    monkeypatch.setattr(ollama_routes, "_find_and_load_model", fake_find)
    monkeypatch.setattr(lifecycle, "proxy_request", fake_proxy)
    monkeypatch.setattr(lifecycle, "unload_model", fake_unload)
    return TestClient(app), inst, unloaded, proxy_calls


def test_keep_alive_zero_unloads_after_response(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/generate", json={
        "model": "qwen-test", "prompt": "hi", "stream": False, "keep_alive": 0,
    })
    assert resp.status_code == 200
    assert resp.json()["done_reason"] == "unload"
    assert unloaded == ["qwen-test"]
    assert inst.keep_alive_seconds == 0.0


def test_keep_alive_duration_is_attached_not_unloaded(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/chat", json={
        "model": "qwen-test", "messages": [{"role": "user", "content": "hi"}],
        "stream": False, "keep_alive": "5m",
    })
    assert resp.status_code == 200
    assert unloaded == []
    assert inst.keep_alive_seconds == 300.0
    assert "done_reason" not in resp.json()


def test_negative_keep_alive_pins_without_unloading(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/generate", json={
        "model": "qwen-test", "prompt": "hi", "stream": False, "keep_alive": -1,
    })
    assert resp.status_code == 200
    assert unloaded == []
    assert math.isinf(inst.keep_alive_seconds)


def test_invalid_keep_alive_is_400(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/generate", json={
        "model": "qwen-test", "prompt": "hi", "stream": False, "keep_alive": "5x",
    })
    assert resp.status_code == 400
    assert unloaded == []


def test_ps_reports_expires_at_and_null_when_pinned(client, monkeypatch):
    http, inst, _, _ = client
    now = time.time()

    async def fake_loaded():
        return [
            {"model": {"name": "a", "size": 10}, "keep_alive_seconds": 300,
             "last_active_at": now},
            {"model": {"name": "b", "size": 10}, "keep_alive_seconds": math.inf,
             "last_active_at": now},
        ]

    monkeypatch.setattr(lifecycle, "get_loaded_models", fake_loaded)
    data = http.get("/api/ps").json()["models"]
    assert data[0]["expires_at"] is not None          # 5 分钟后过期
    assert data[1]["expires_at"] is None              # 负 keep_alive 不过期


def test_unload_without_prompt_never_calls_the_engine(client):
    """`ollama stop` form: {"model": x, "keep_alive": 0} with no prompt."""
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/generate", json={"model": "qwen-test", "keep_alive": 0})
    assert resp.status_code == 200
    assert resp.json()["done_reason"] == "unload"
    assert unloaded == ["qwen-test"]
    assert proxy_calls == []


def test_preload_without_prompt_keeps_model_pinned(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/generate", json={"model": "qwen-test", "keep_alive": -1})
    assert resp.status_code == 200
    assert unloaded == []
    assert math.isinf(inst.keep_alive_seconds)
    assert proxy_calls == []


def test_chat_with_empty_messages_unloads(client):
    http, inst, unloaded, proxy_calls = client
    resp = http.post("/api/chat", json={"model": "qwen-test", "messages": [], "keep_alive": 0})
    assert resp.status_code == 200
    assert unloaded == ["qwen-test"]
    assert proxy_calls == []
