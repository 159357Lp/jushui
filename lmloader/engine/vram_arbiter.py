"""VRAM arbitration between 掬水's engines and ComfyUI.

Why this module exists (facts verified 2026-10-23 against Ollama docs + the
ComfyUI server that actually runs on this box):

* Neither Ollama nor llama-server watches other processes. ComfyUI loading a
  model does **not** evict an LLM by itself: unloads are only explicit
  (``keep_alive: 0`` / ``ollama stop``) or Ollama's own scheduler evicting
  *its own* resident models when a second model is requested. So the
  "ComfyUI 加载 → Ollama 自动卸载" behaviour people expect is not built in —
  something has to arbitrate. That is this module.
* Every Ollama-compatible server loads a model **on demand**, so after an
  explicit unload the next request re-loads it (cold start). But nothing
  restores *the exact model you unloaded* unless something asks for it, so a
  proactive re-warm is also this module's job.
* ComfyUI keeps executed models cached in VRAM — it only frees them on
  ``POST /free {unload_models, free_memory}`` or when it needs room. Re-warming
  the LLM immediately after a job without freeing first can OOM.

State machine (one tick per ``poll_interval``):

    IDLE ──ComfyUI queue non-empty──▶ DRAINING (unload idle LLMs, remember them)
      ▲                                      │
      │                                queue empty for ``idle_settle_seconds``
      │                                      ▼
      └──RESTORED◀──re-warm recorded models── FREE_COMFY (POST /free, optional)

Every transition is logged; failures never kill the loop.
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional

import httpx

from lmloader.infra.events import event_log
from lmloader.logger import logger

# State labels surfaced to the API/GUI.
IDLE = "idle"
BUSY = "comfy_busy"
DRAINING = "draining"
RESTORING = "restoring"
UNREACHABLE = "comfy_unreachable"


# --------------------------------------------------------------------- backends
class SelfBackend:
    """掬水's own engines (llama-server instances managed by ``lifecycle``).

    This is the backend that matters here: 掬水 speaks the Ollama API on its own
    port, so "ollama" in the user's mental model *is* this process.
    """

    name = "self"

    async def list_loaded(self) -> list[tuple[str, Optional[float]]]:
        from lmloader.engine.lifecycle import lifecycle

        out: list[tuple[str, Optional[float]]] = []
        for model_name, inst in list(lifecycle.instances.items()):
            if not inst.is_alive():
                continue
            try:
                idle = inst.idle_minutes() * 60.0
            except Exception:  # noqa: BLE001 - idle is advisory, never fatal
                idle = None
            out.append((model_name, idle))
        return out

    async def unload(self, model_name: str) -> bool:
        from lmloader.engine.lifecycle import lifecycle

        return await lifecycle.unload_model(model_name)

    async def restore(self, model_name: str) -> tuple[bool, str]:
        from lmloader.engine.lifecycle import lifecycle
        from lmloader.infra.database import db

        record = await db.get_model_by_name(model_name)
        if record is None:
            return False, "找不到该模型的记录，无法自动拉起"
        try:
            await lifecycle.load_model(record)
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, str(e)


class OllamaHTTPBackend:
    """A real ``ollama serve`` on another port (mode=ollama)."""

    name = "ollama"

    def __init__(self, base_url: str, restore_keep_alive: str = "5m"):
        self.base_url = base_url.rstrip("/")
        self.restore_keep_alive = restore_keep_alive
        self._client: Optional[httpx.AsyncClient] = None

    def _http(self) -> httpx.AsyncClient:
        """One pooled client: a fresh handshake per tick costs ~0.5s on Windows
        loopback, which is exactly the latency that loses the race against
        ComfyUI loading a model."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(15.0))
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def list_loaded(self) -> list[tuple[str, Optional[float]]]:
        resp = await self._http().get(f"{self.base_url}/api/ps")
        resp.raise_for_status()
        data = resp.json()
        # Ollama reports expires_at, not last-activity; idle stays unknown so the
        # min-idle guard does not silently skip everything on this backend.
        return [(m.get("name") or m.get("model") or "", None)
                for m in data.get("models", []) if (m.get("name") or m.get("model"))]

    async def unload(self, model_name: str) -> bool:
        body = {"model": model_name, "keep_alive": 0, "stream": False}
        resp = await self._http().post(f"{self.base_url}/api/generate", json=body)
        resp.raise_for_status()
        data = resp.json()
        return data.get("done_reason") in (None, "unload") or bool(data.get("done"))

    async def restore(self, model_name: str) -> tuple[bool, str]:
        # An empty prompt with keep_alive is the documented way to (re)load a
        # model without generating: the request itself performs the load.
        body = {"model": model_name, "prompt": "", "stream": False,
                "keep_alive": self.restore_keep_alive}
        try:
            resp = await self._http().post(f"{self.base_url}/api/generate", json=body)
            resp.raise_for_status()
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, str(e)


class ComfyUIClient:
    """Just enough of the ComfyUI HTTP API: queue state and /free."""

    def __init__(self, base_url: str, timeout: float = 3.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def busy(self) -> Optional[bool]:
        """True/False = queue state, None = ComfyUI not reachable."""
        try:
            resp = await self._http().get(f"{self.base_url}/queue")
            resp.raise_for_status()
            data = resp.json()
        except Exception:  # noqa: BLE001
            return None
        return bool(data.get("queue_running") or data.get("queue_pending"))

    async def free(self) -> bool:
        """Ask ComfyUI to drop cached models and release VRAM."""
        try:
            resp = await self._http().post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
            )
            resp.raise_for_status()
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[vram-arbiter] ComfyUI /free 失败：{e}")
            return False


# -------------------------------------------------------------------- arbiter
class VramArbiter:
    def __init__(self, cfg=None, backend=None, comfy: Optional[ComfyUIClient] = None):
        self.cfg = cfg
        self._backend = backend
        self._comfy = comfy
        self._task: Optional[asyncio.Task] = None
        self._state = IDLE
        self._unloaded: list[str] = []
        self._idle_since: Optional[float] = None
        self._last_event = ""
        self._last_error = ""
        self.unload_count = 0
        self.restore_count = 0
        self.free_count = 0
        self.ticks = 0

    # -- wiring ------------------------------------------------------------
    def _read_cfg(self):
        if self.cfg is not None:
            return self.cfg
        from lmloader.config import settings

        return settings.config.vram_arbiter

    def _ensure_backend(self):
        cfg = self._read_cfg()
        if self._backend is None:
            if (cfg.backend or "self").lower() == "ollama":
                self._backend = OllamaHTTPBackend(cfg.ollama_url, cfg.restore_keep_alive)
            else:
                self._backend = SelfBackend()
        if self._comfy is None:
            self._comfy = ComfyUIClient(cfg.comfyui_url)
        return self._backend

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        cfg = self._read_cfg()
        if not cfg.enabled:
            logger.info("[vram-arbiter] 未启用（config.yaml: vram_arbiter.enabled=false）")
            return
        if self._task and not self._task.done():
            return
        self._ensure_backend()
        self._task = asyncio.create_task(self._loop(), name="vram-arbiter")
        event_log.info("arbiter", f"VRAM 仲裁已启动（backend={self._backend.name}, "
                                  f"comfyui={cfg.comfyui_url}）")

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        for obj in (self._backend, self._comfy):
            closer = getattr(obj, "aclose", None)
            if closer is None:
                continue
            try:
                await closer()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass

    async def _loop(self) -> None:
        cfg = self._read_cfg()
        interval = max(0.2, float(cfg.poll_interval))
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the loop must survive
                self._last_error = str(e)
                logger.warning(f"[vram-arbiter] tick 失败：{e}")
            await asyncio.sleep(interval)

    # -- one tick ----------------------------------------------------------
    async def _tick(self) -> None:
        self.ticks += 1
        cfg = self._read_cfg()
        backend = self._ensure_backend()
        busy = await self._comfy.busy()

        if busy is None:
            if self._state != UNREACHABLE:
                self._set_state(UNREACHABLE, "ComfyUI 不可达，仲裁待机")
            return

        if busy:
            self._idle_since = None
            if self._state != BUSY:
                self._set_state(BUSY, "ComfyUI 队列非空")
            if cfg.unload_on_busy:
                await self._drain(backend, cfg)
            return

        # ComfyUI is idle. Only act on a busy→idle edge, then wait for settle.
        if self._state in (BUSY, DRAINING, RESTORING) and self._unloaded:
            now = time.monotonic()
            if self._idle_since is None:
                self._idle_since = now
                return
            if now - self._idle_since < max(0.0, float(cfg.idle_settle_seconds)):
                return
            if cfg.restore_after_job:
                await self._restore(backend, cfg)
            self._set_state(IDLE, "ComfyUI 空闲，仲裁完成")
            return

        if self._state != IDLE:
            self._set_state(IDLE, "ComfyUI 空闲，无需仲裁")

    async def _drain(self, backend, cfg) -> None:
        if self._state != DRAINING:
            self._set_state(DRAINING, "正在为 ComfyUI 腾显存")
        try:
            loaded = await backend.list_loaded()
        except Exception as e:  # noqa: BLE001
            self._last_error = str(e)
            logger.warning(f"[vram-arbiter] 读取已加载模型失败：{e}")
            return

        min_idle = max(0.0, float(cfg.min_idle_seconds))
        for model_name, idle in loaded:
            if model_name in self._unloaded:
                continue
            if idle is not None and idle < min_idle:
                logger.info(f"[vram-arbiter] 跳过 {model_name}：最近 {idle:.0f}s 内有活动，"
                            f"避免打断正在进行的请求")
                continue
            try:
                ok = await backend.unload(model_name)
            except Exception as e:  # noqa: BLE001
                ok = False
                self._last_error = str(e)
            if ok:
                self._unloaded.append(model_name)
                self.unload_count += 1
                event_log.info("arbiter", f"为 ComfyUI 腾显存，已卸载：{model_name}",
                               model=model_name)
            else:
                logger.warning(f"[vram-arbiter] 卸载 {model_name} 未成功")

    async def _restore(self, backend, cfg) -> None:
        names = list(self._unloaded)
        self._set_state(RESTORING, f"ComfyUI 任务结束，准备拉起 {len(names)} 个模型")

        if cfg.free_comfyui_before_restore:
            if await self._comfy.free():
                self.free_count += 1
            await asyncio.sleep(max(0.0, float(cfg.free_settle_seconds)))

        for model_name in names:
            try:
                ok, err = await backend.restore(model_name)
            except Exception as e:  # noqa: BLE001
                ok, err = False, str(e)
            if ok:
                self.restore_count += 1
                event_log.info("arbiter", f"ComfyUI 任务结束，已重新拉起：{model_name}",
                               model=model_name)
            else:
                self._last_error = err
                logger.warning(f"[vram-arbiter] 重新拉起 {model_name} 失败：{err}")
            # Unload list shrinks per model so a partial failure is retried on
            # the next edge instead of being forgotten forever.
            self._unloaded = [n for n in self._unloaded if n != model_name]

    # -- introspection -----------------------------------------------------
    async def run_once(self) -> dict:
        """Run exactly one arbitration tick (manual nudge / probe endpoint)."""
        self._ensure_backend()
        await self._tick()
        return self.status()

    def _set_state(self, state: str, message: str) -> None:
        if state != self._state or message != self._last_event:
            logger.info(f"[vram-arbiter] {self._state} -> {state}：{message}")
        self._state = state
        self._last_event = message

    def status(self) -> dict:
        cfg = self._read_cfg()
        return {
            "enabled": bool(cfg.enabled),
            "running": bool(self._task and not self._task.done()),
            "backend": getattr(self._backend, "name", cfg.backend),
            "comfyui_url": cfg.comfyui_url,
            "state": self._state,
            "unloaded": list(self._unloaded),
            "counts": {
                "unload": self.unload_count,
                "restore": self.restore_count,
                "free": self.free_count,
                "ticks": self.ticks,
            },
            "last_event": self._last_event,
            "last_error": self._last_error,
        }


arbiter = VramArbiter()
