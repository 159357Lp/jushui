"""The GUI must keep 127.0.0.1:8900 answering for the whole session."""

import threading
import time
import types

from lmloader.gui import main as gui_main


def _supervisor(monkeypatch, healthy, spawned):
    monkeypatch.setattr(gui_main._BackendSupervisor, "_healthy",
                        staticmethod(lambda: healthy()))
    monkeypatch.setattr(gui_main, "_spawn_backend",
                        lambda: spawned.append(time.time()) or types.SimpleNamespace(poll=lambda: None))
    stop = threading.Event()
    sup = gui_main._BackendSupervisor(types.SimpleNamespace(poll=lambda: 1), stop)
    sup.PROBE_INTERVAL = 0.01
    sup.FAILURES_BEFORE_RESTART = 2
    return sup, stop


def test_healthy_backend_is_left_alone(monkeypatch):
    spawned = []
    sup, stop = _supervisor(monkeypatch, lambda: True, spawned)
    sup.start()
    time.sleep(0.1)
    stop.set()
    sup.join(1)
    assert spawned == []


def test_dead_backend_is_respawned(monkeypatch):
    spawned = []
    sup, stop = _supervisor(monkeypatch, lambda: False, spawned)
    sup.start()
    time.sleep(0.15)
    stop.set()
    sup.join(1)
    assert len(spawned) >= 1


def test_supervisor_stops_cleanly(monkeypatch):
    spawned = []
    sup, stop = _supervisor(monkeypatch, lambda: True, spawned)
    sup.start()
    stop.set()
    sup.join(1)
    assert not sup.is_alive()
