"""架构钉引擎（``arch_engines``）：认不出架构的 GGUF 走新构建，其余一动不动。

Flint 这只 MoE 的 ``architecture=flint`` 是上游 2026-10-21 的 PR #30928 才进的
（tag 恰好就是 b11803）。本机 engines/ 里最高的构建是 b11582，于是无论 ctx、
``--n-gpu-layers`` 还是 ``--n-cpu-moe`` 怎么调，引擎都在加载第一行就回
``unknown model architecture: 'flint'``。把 primary 整体换成新构建会让其它模型
离开实测最快的二进制，所以这里只按架构名把这一类模型单独钉到注册的引擎上。

钉住四件事：

* 命中 ``arch_engines`` 的架构走被钉的引擎名，且 kind 仍是 llama（沿用 llama 参数装配）；
* 没命中的架构（qwen35）照旧回 primary —— 钩子不许顺手接管所有 GGUF；
* 名字注册了但二进制没了 → 回退 primary 并落一条事件，不许静默用错引擎；
* 名字是真的从 ``custom_engines`` 里查出来的，不是测试自己造的字典。
"""

import importlib

import pytest

from lmloader.config import settings
from lmloader.engine import discovery
from lmloader.infra.database import ModelRecord

# lmloader.engine 把 EngineRouter *实例* 也叫 router，所以模块对象得走 importlib 拿，
# 否则 monkeypatch 会打在单例上，而不是路由代码真正读的那个模块全局。
router_mod = importlib.import_module("lmloader.engine.router")


def _record(arch: str, quant: str = "NVFP4") -> ModelRecord:
    return ModelRecord(
        id=1, name=f"{arch}-test.gguf", path=f"F:/models/{arch}-test.gguf",
        size=1, architecture=arch, quantization=quant, parameters="40B",
        metadata={"context_length": 8192, "block_count": 49},
    )


@pytest.fixture()
def pinned(monkeypatch):
    """把 arch_engines 设成 flint → flint-b11910，并让查找命中。"""
    monkeypatch.setattr(settings._config, "arch_engines", {"flint": "flint-b11910"})
    monkeypatch.setattr(
        router_mod, "find_engine_by_name",
        lambda name, discovered=None: {"name": name, "kind": "llama"} if name == "flint-b11910" else None,
    )


def test_pinned_architecture_uses_the_new_engine(pinned):
    slot, kind = router_mod.EngineRouter().resolve_engine(_record("flint"))
    assert (slot, kind) == ("flint-b11910", "llama"), "flint 没有被钉到新引擎，仍会撞 unknown arch"


def test_unpinned_architecture_still_routes_by_quant(pinned):
    # 反向对照：钩子只能命中表里的架构。若它开始吞掉所有 GGUF，这条先红。
    slot, kind = router_mod.EngineRouter().resolve_engine(_record("qwen35"))
    assert (slot, kind) == ("primary", "llama")


def test_pin_to_missing_engine_falls_back_and_says_so(monkeypatch, pinned):
    # 表里写了名字但 engines/ 下没有它（回退/删目录之后最常见的状态）。
    monkeypatch.setattr(router_mod, "find_engine_by_name", lambda name, discovered=None: None)
    warns = []
    monkeypatch.setattr(router_mod.event_log, "warning",
                        lambda *a, **k: warns.append((a, k)))
    slot, kind = router_mod.EngineRouter().resolve_engine(_record("flint"))
    assert (slot, kind) == ("primary", "llama")
    assert len(warns) == 1, f"回退却没落事件（{len(warns)} 条）：用错引擎无人知道"
    assert "flint-b11910" in warns[0][0][1]


def test_name_lookup_finds_a_real_custom_engine(tmp_path, monkeypatch):
    """find_engine_by_name 真能从 custom_engines 配置里按名字捞到二进制。"""
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")  # 只要存在即可，发现层不执行它
    monkeypatch.setattr(discovery, "_custom_engines", lambda: [
        {"name": "flint-b11910", "kind": "llama", "binary_path": str(exe)}
    ])
    eng = discovery.find_engine_by_name("flint-b11910", discovered=discovery.discover_engines())
    assert eng is not None and eng["binary_path"] == str(exe)
    assert discovery.find_engine_by_name("nope", discovered=discovery.discover_engines()) is None
