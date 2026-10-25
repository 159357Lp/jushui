"""Ollama-compatible keep_alive parsing + idle-watchdog semantics."""

import asyncio
import math
import time
import types

import pytest

from lmloader.infra.keep_alive import PINNED, parse_keep_alive


@pytest.mark.parametrize("raw,expected", [
    (None, None),          # absent -> server default
    (0, 0.0),              # unload after this response
    ("0", 0.0),
    ("0s", 0.0),
    (60, 60.0),
    (60.5, 60.5),
    ("300", 300.0),
    ("30s", 30.0),
    ("5m", 300.0),
    ("1h", 3600.0),
    ("1h30m", 5400.0),
    ("1.5m", 90.0),
    (-1, PINNED),
    ("-1", PINNED),
    ("-1m", PINNED),
])
def test_parse_keep_alive_accepts_ollama_shapes(raw, expected):
    result = parse_keep_alive(raw)
    if expected is None:
        assert result is None
    elif expected == PINNED:
        assert math.isinf(result) and result > 0
    else:
        assert result == expected


@pytest.mark.parametrize("raw", ["", "abc", "5x", "m5", "1h 30m", True])
def test_parse_keep_alive_rejects_garbage(raw):
    with pytest.raises(ValueError):
        parse_keep_alive(raw)


# --------------------------------------------------------------- idle sweep
def _fake_instance(name, idle_minutes, keep_alive=None, pinned=False):
    """Real ModelInstance, minimal collaborators — exercises the real methods."""
    from lmloader.engine.lifecycle import ModelInstance
    from lmloader.engine.router import LaunchConfig

    model = types.SimpleNamespace(name=name, to_dict=lambda: {"name": name})
    process = types.SimpleNamespace(returncode=None)
    launch = LaunchConfig(model_path="x.gguf", port=8100, args=[], engine_slot="primary")
    inst = ModelInstance(model, process, launch, pinned=pinned)
    inst.last_active_at = time.time() - idle_minutes * 60
    inst.keep_alive_seconds = keep_alive
    return inst


def _manager_with(instances):
    from lmloader.engine.lifecycle import LifecycleManager

    mgr = LifecycleManager()
    mgr.instances = {inst.model.name: inst for inst in instances}
    unloaded = []

    async def fake_unload(name):
        unloaded.append(name)
        return True

    mgr._unload_model_locked = fake_unload
    return mgr, unloaded


def test_default_limit_unloads_idle_model():
    mgr, unloaded = _manager_with([_fake_instance("a", idle_minutes=6)])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == ["a"]


def test_keep_alive_longer_than_default_survives():
    inst = _fake_instance("a", idle_minutes=6, keep_alive=600)  # 10 min
    mgr, unloaded = _manager_with([inst])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == []


def test_keep_alive_zero_unloads_immediately():
    inst = _fake_instance("a", idle_minutes=0.0, keep_alive=0)
    mgr, unloaded = _manager_with([inst])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == ["a"]


def test_negative_keep_alive_never_times_out():
    inst = _fake_instance("a", idle_minutes=999, keep_alive=PINNED)
    mgr, unloaded = _manager_with([inst])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == []


def test_pinned_decision_model_survives_even_without_keep_alive():
    inst = _fake_instance("a", idle_minutes=999, pinned=True)
    mgr, unloaded = _manager_with([inst])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == []


def test_keep_alive_is_anchored_to_last_request():
    inst = _fake_instance("a", idle_minutes=2, keep_alive=60)  # 1 min
    mgr, unloaded = _manager_with([inst])
    asyncio.run(mgr._idle_sweep_once(5))
    assert unloaded == ["a"]  # 2 min idle > its own 1 min keep_alive
