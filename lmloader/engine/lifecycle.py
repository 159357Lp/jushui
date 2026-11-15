"""Model lifecycle — spawn and manage llama-server processes.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``lifecycle_instance.py``  ModelInstance、is_decision_model、is_resident_model
  * ``proc_launch.py``         ProcessLaunchMixin：端口/环境/健康检查/d3 契约
留在本模块的是进程管理本身（load/unload/watchdog/reap/proxy）与
``_get_run_config_sync`` / ``_host_free_snapshot``。测试 monkeypatch 的
``kill_process_tree``、``router``、``db``、``_get_run_config_sync`` 都从本模块
查名字，调用者必须同模块，搬走会让 patch 静默失效。
"""

import asyncio
import math
import sys
import time
from pathlib import Path
from typing import Optional

import httpx

from lmloader.config import settings
from lmloader.engine.lifecycle_instance import (  # noqa: F401
    ModelInstance,
    is_decision_model,
    is_resident_model,
)
from lmloader.engine.proc_launch import ProcessLaunchMixin
from lmloader.engine.registry import engine_registry
from lmloader.engine.router import router
from lmloader.infra.database import ModelRecord, db
from lmloader.infra.http_pool import get_client
from lmloader.engine import run_stats
from lmloader.infra.events import event_log
from lmloader.infra.proc_util import (
    assign_process_to_job,
    find_engine_orphans,
    kill_process_tree,
    last_job_error,
    no_window_kwargs,
)
from lmloader.logger import logger


# Upper bound on the dead-engine sweep behind GET /api/models/loaded. The GUI
# polls that endpoint with a 10s timeout and treats an empty list as "nothing is
# loaded", so a sweep that outlives the client would clear every badge. Kept
# well under the client timeout so the failure mode stays "no answer" rather
# than "wrong answer".
REAP_TIMEOUT = 5.0

# 加载前的机器空闲量只是给"为什么这次崩"留的一条判别数据，不值得让加载多等。
# 超过这个时间就当没测到（表里写"没报"），由 _host_free_snapshot 的 wait_for 执行。
_HOST_PROBE_TIMEOUT = 3.0


async def _get_run_config_sync(model_name: str) -> Optional[dict]:
    """Load the saved per-model run config (None if not saved)."""
    try:
        return await db.get_run_config(model_name)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed to load run config for {model_name}: {e}")
        return None


async def _host_free_snapshot() -> Optional[dict]:
    """加载前机器上还剩多少内存/显存（MiB）；探测不可用就返回 None。

    nvidia-smi 自带 10s 超时，但加载不该为一条观测数据等那么久 —— 卡住就当作没测到，
    宁可表里写"没报"，也不让这一列把一次加载拖住。
    """
    from lmloader.engine import offload_planner

    def probe():
        return {"free_ram_mb": offload_planner.free_ram_mb(),
                "free_vram_mb": offload_planner.free_vram_mb()}

    try:
        return await asyncio.wait_for(asyncio.to_thread(probe),
                                      timeout=_HOST_PROBE_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"加载前空闲量探测失败: {e}")
        return None


class LifecycleManager(ProcessLaunchMixin):
    def __init__(self):
        self.instances: dict[str, ModelInstance] = {}
        self._used_ports: set[int] = set()
        self._lock = asyncio.Lock()
        self._idle_task: Optional[asyncio.Task] = None
        # 共存账本的三枚内部状态：busy 防止让位重载递归回到本账本；
        # tier 是一次性的 --n-cpu-moe 额度（按联合解给新加载的模型），
        # 只活在内存里——写进 DB 会让一次加载的副作用留在用户配置上；
        # authored 记下"这一档是账本代笔写回的"，下次联合解才能把它当自动档
        # 重新压（否则让步只能做一次，第二次就把手填顶穿却报可行）。
        self._coexistence_busy = False
        self._coexistence_tier: dict[str, int] = {}
        self._coexistence_authored: dict[str, tuple[str, int]] = {}

    async def start_watchdog(self):
        """Start the idle-unload watchdog and reap leftover engine processes.

        Called once from the FastAPI lifespan startup. Idempotent.
        """
        # _reap_orphans does blocking work (psutil full-process scan + taskkill,
        # up to 15s each). Run it off the event loop so startup health checks
        # stay responsive. Safe to touch self.instances in the thread here:
        # startup runs before any request can mutate it.
        await asyncio.to_thread(self._reap_orphans)
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_watchdog())

    def _reap_orphans(self):
        """Kill llama-server processes left behind by a previous crashed run.

        On a hard exit (taskkill of the GUI, power loss, backend crash) the job
        object usually reaps the engine, but a backend that was killed with its
        own job disabled — or an engine started before this fix — can survive.
        Scanning our port range and killing matches prevents silent VRAM leaks.
        """
        start = settings.port_range.start
        end = settings.port_range.end
        try:
            orphans = find_engine_orphans(start, end)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"orphan scan failed: {e}")
            return
        for o in orphans:
            pid, port = o.get("pid"), o.get("port")
            # Don't touch instances we currently own.
            if any(inst.process.pid == pid for inst in self.instances.values()):
                continue
            logger.warning(f"Reaping orphaned engine PID={pid} on port {port}")
            event_log.warning(
                "lifecycle",
                f"发现上次残留的模型进程（PID {pid}，端口 {port}），正在回收",
                port=port, pid=pid,
            )
            kill_process_tree(pid)

    async def _idle_watchdog(self):
        """Periodically unload models idle longer than router.idle_unload_minutes.

        Also reaps instances whose engine process has died, which is a separate
        concern from idleness and must run even when auto-unload is disabled
        (idle_unload_minutes == 0 returns immediately below).
        """
        interval = 15.0  # Ollama unloads on a seconds-precision timer; 15s keeps
        # the 5-minute default close to its behaviour without a busy loop.
        while True:
            try:
                await asyncio.sleep(interval)
                # Liveness first: a dead engine must never be reported as
                # loaded, regardless of the idle policy.
                await self._reap_dead_instances()
                limit = getattr(settings.router, "idle_unload_minutes", 0) or 0
                if limit <= 0:
                    continue
                await self._idle_sweep_once(limit)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.debug(f"idle watchdog error: {e}")

    async def _idle_sweep_once(self, limit: int) -> None:
        """Unload instances idle past ``limit`` minutes; pinned ones survive.

        A decision model sits idle between /v1/systemone calls by design —
        evicting it would punish exactly the workloads that keep it resident
        for snappy decisions (d3 cold start runs Python + triton compile).
        Anything the operator marked 常驻 (resident) is in the same class:
        a router answers in milliseconds and is needed by every turn, so a
        30-minute idle window must not cost a reload.
        """
        async with self._lock:
            names = list(self.instances.keys())
            for name in names:
                inst = self.instances.get(name)
                if not inst or inst.pinned:
                    continue
                # Per-request keep_alive wins over the server default; PINNED
                # (negative keep_alive) means "no idle timeout at all".
                per_instance = inst.idle_limit_minutes(limit)
                if math.isinf(per_instance):
                    continue
                if inst.idle_minutes() >= per_instance:
                    mins = int(inst.idle_minutes())
                    logger.info(
                        f"Auto-unloading idle model {name} "
                        f"(idle {mins}m >= {per_instance:g}m)"
                    )
                    event_log.info(
                        "lifecycle",
                        f"模型 {name} 已空闲 {mins} 分钟，自动卸载释放显存",
                        model=name, idle_minutes=mins,
                    )
                    try:
                        await self._unload_model_locked(name)
                    except Exception as e:  # noqa: BLE001
                        logger.error(f"idle unload failed for {name}: {e}")

    async def _measured_vram_mb(self, name: str) -> Optional[float]:
        """Engine-self-reported on-card MiB, or None until it has printed any."""
        instance = self.instances.get(name)
        if not instance:
            return None
        breakdown = instance.memory_breakdown() or {}
        return (breakdown.get("total_mib") or {}).get("vram") or None

    def _vision_mb(self, path: Optional[str]) -> float:
        """Mounted vision encoder's on-card MiB — the engine never reports it.

        llama.cpp prints a worst-case estimate (892MiB for a 644MiB d3 file) but
        only after the engine is up; the file size is the number available while
        still deciding, and the CUDA context allowance covers the gap.
        """
        if not path:
            return 0.0
        try:
            return Path(path).stat().st_size / 1048576.0
        except OSError:
            return 0.0

    async def _make_room_for(self, model: ModelRecord) -> Optional[bool]:
        """Settle every resident engine under the card's non-paging ceiling.

        nvidia-smi's *free* only stops the next load from overflowing; it never
        pushes the incumbent down, so a pair can sit jointly inside WDDM paging
        where all engines decay together. This runs the joint ledger and
        reloads whichever incumbent must yield. Pinned decision models and
        non-MoE models are rigid — only a MoE has an elastic tier to give up.

        Returns the ledger's verdict on coexistence, which ``load_model`` needs
        to decide whether a switch must evict anything at all: True = 这只和在场
        的都能同时常驻，False = 账本判不可行，None = 没有账本（没跑成、planner
        量不到几何、或正被上一次解算占着）。None 一律退回旧语义。

        Deliberately outside self._lock: yielding reloads take the same lock,
        and the one-shot tier it records is read back by the load below.
        """
        if self._coexistence_busy or not self.instances:
            return None
        if model.name in self.instances:
            return None
        self._coexistence_busy = True
        try:
            from lmloader.engine import offload_planner

            entries = []
            for name, instance in list(self.instances.items()):
                cfg = await _get_run_config_sync(name) or {}
                key, value = self._coexistence_authored.get(name, (None, None))
                hand = cfg.get(key) if key is not None else None
                if key is not None and hand is not None and int(hand) == value:
                    # 这一档是本账本上一次代笔写回的，不是他手填的：按自动档
                    # 重新联合解算，否则让步只能做一次，第二次就被自己钉死。
                    cfg = {**cfg, key: -1}
                entries.append({
                    "model": instance.model,
                    "cfg": cfg,
                    "pinned": bool(instance.pinned),
                    "resident_mb": await self._measured_vram_mb(name),
                    "vision_mb": self._vision_mb(instance.launch_config.mmproj_path),
                })
            new_cfg = await _get_run_config_sync(model.name) or {}
            entries.append({
                "model": model,
                "cfg": new_cfg,
                # 新来的这只若是决策模型或勾了常驻要算 rigid；d3 包一定是 dense，
                # 所以 GGUF 那一路只看 decision_type 就够（不必先探测引擎）。
                "pinned": is_resident_model(model, "", new_cfg),
                "resident_mb": None,
                # 按"会挂视觉"预扣：真挂了才准，纯文本请求则多留了一小块，
                # 方向是保守的——宁可少塞一点都不让整卡进分页区。
                "vision_mb": self._vision_mb(router.find_mmproj(model)),
            })
            probe = await asyncio.to_thread(
                offload_planner.plan_coexistence_for_models, entries)
            if probe is None:
                return None
            if not probe.feasible:
                # 只报账不拦门：拒绝加载会让"看看能不能塞下"变成一次失败，
                # 而越界真正付出的代价是掉速，不是崩。
                event_log.warning("coexist", probe.reason, model=model.name)
                return False
            event_log.info("coexist", probe.reason, model=model.name)

            newcomer = probe.plans.get(model.name)
            if newcomer and newcomer.cpu_moe_layers:
                self._coexistence_tier[model.name] = newcomer.cpu_moe_layers

            for name in probe.reload_names:
                instance = self.instances.get(name)
                plan = probe.plans.get(name)
                if not instance or not plan:
                    continue
                resident = await self._measured_vram_mb(name)
                target = probe.footprints.get(name) or plan.predicted_vram_mb
                saved = await _get_run_config_sync(name) or {}
                if plan.cpu_moe_layers:
                    saved["cpu_moe_layers"] = plan.cpu_moe_layers
                    move = f"--n-cpu-moe {plan.cpu_moe_layers}"
                    self._coexistence_authored[name] = ("cpu_moe_layers",
                                                        plan.cpu_moe_layers)
                else:
                    saved["n_gpu_layers"] = plan.n_gpu_layers
                    move = f"-ngl {plan.n_gpu_layers}"
                    self._coexistence_authored[name] = ("n_gpu_layers",
                                                        plan.n_gpu_layers)
                await db.save_run_config(name, saved)
                event_log.info(
                    "coexist",
                    f"为 {model.name} 让位：{name} 常驻 {resident:.0f}MB → 约 "
                    f"{target:.0f}MB（改为 {move}），正在重载，期间该模型的请求会中断",
                    model=name,
                )
                if not await self.unload_model(name):
                    event_log.warning(
                        "coexist", f"{name} 卸载失败，让位中止，本次按现状共存",
                        model=name)
                    continue
                if not await self.load_model(instance.model, keep_previous=True):
                    event_log.error(
                        "coexist", f"{name} 让位后重载失败，请手动检查", model=name)
            return True
        except Exception as e:  # noqa: BLE001
            # 共存账本失灵绝不能拖垮一次加载：退回原有语义，只留一行日志。
            logger.warning(f"coexistence planning failed for {model.name}: {e}")
            return None
        finally:
            self._coexistence_busy = False

    async def load_model(
        self,
        model: ModelRecord,
        keep_previous: bool = False,
        vision_enabled: Optional[bool] = None,
    ) -> bool:
        """Load a model instance.

        vision_enabled:
          None -> auto-detect an mmproj in the model's directory (default);
          True -> force mounting a vision encoder (if found);
          False -> load WITHOUT a vision encoder (text-only).
        """
        fits = await self._make_room_for(model)
        async with self._lock:
            if model.name in self.instances:
                logger.warning(f"Model already loaded: {model.name}")
                return True

            if router.is_vision_encoder(model):
                logger.error(
                    f"{model.name} is a vision encoder (CLIP): cannot be loaded standalone, "
                    f"mount it via a text model instead"
                )
                event_log.warning(
                    "lifecycle",
                    f"视觉模型 {model.name} 不能单独加载，请通过主模型的眼睛按钮挂载",
                    model=model.name,
                )
                return False

            if not keep_previous and settings.router.auto_unload_on_switch:
                # 账本说装得下，就连坐一个都不卸：判据是显存事实，不是模型身份。
                # 只有账本判不可行、或压根没解算出来时，才退回"切换即清场"。
                if fits is not True:
                    await self._unload_all_locked(keep_pinned=True)
                else:
                    event_log.info(
                        "lifecycle",
                        f"共存账本判定 {model.name} 与在场模型装得下，"
                        f"本次加载不卸载任何模型",
                        model=model.name,
                    )

            # Fail fast with a clear message when the weights file is gone
            # (e.g. Ollama was uninstalled, taking its blob store with it).
            model_file = Path(model.path)
            if not model_file.exists():
                msg = (
                    f"模型文件不存在：{model.path}。"
                    f"该记录可能指向已被移动或删除的文件"
                    + ("（Ollama 的 blob 会随 Ollama 卸载被删除，请改用导入到 models 目录的副本）"
                       if (model.backend or "") == "ollama" else "（请重新扫描或删除该记录）")
                )
                logger.error(f"[{model.name}] {msg}")
                event_log.error("lifecycle", msg, model=model.name)
                raise FileNotFoundError(msg)

            # Detect engines if not done yet
            engines = await engine_registry.detect_all()
            if not engines:
                logger.error("No engine available")
                event_log.error("engine", "没有可用的引擎，请在设置中检查引擎路径")
                return False

            # Select engine by format/quantization; non-GGUF formats match
            # discovered engines automatically.
            engine_slot, engine_kind = router.resolve_engine(model)
            if not engine_slot:
                fmt = model.path.rsplit(".", 1)[-1] if "." in model.path else "?"
                event_log.error(
                    "engine",
                    f"没有支持 .{fmt} 格式的引擎。请在设置中添加引擎搜索目录或自定义引擎后重试",
                    model=model.name,
                )
                return False

            binary_path = engine_registry.get_binary_path(engine_slot)

            if not binary_path:
                logger.error(f"Engine '{engine_slot}' not available for model {model.name}")
                event_log.error(
                    "engine",
                    f"引擎槽 {engine_slot} 不可用，无法加载 {model.name}",
                    model=model.name, engine_slot=engine_slot,
                )
                return False

            port = self._allocate_port()
            if port is None:
                logger.error("No available ports")
                event_log.error("lifecycle", "没有可用端口（端口范围已占满）")
                return False

            # vision_enabled=False -> force text-only (no --mmproj);
            # None -> auto-detect inside build_launch_config.
            mmproj_path = "" if vision_enabled is False else None
            try:
                run_config = await _get_run_config_sync(model.name)
                # 共存账本给这只模型定过档：一次性覆盖，绝不写回它的配置。
                joint_tier = self._coexistence_tier.pop(model.name, None)
                if joint_tier is not None:
                    run_config = {**(run_config or {}), "cpu_moe_layers": joint_tier}
                    event_log.info(
                        "coexist",
                        f"{model.name} 按共存账本加载：--n-cpu-moe {joint_tier}"
                        f"（一次性，不改你的运行配置）",
                        model=model.name,
                    )
                launch_config = router.build_launch_config(
                    model, port, mmproj_path=mmproj_path, run_config=run_config,
                )
            except ValueError as e:
                logger.error(f"Launch config error: {e}")
                event_log.error("lifecycle", str(e), model=model.name)
                return False
            cmd = launch_config.to_command(binary_path)

            # Auto-tier asked for a page-cache prewarm: CPU-side layers are
            # mmap-resident, so touching every page now trades a few seconds
            # of load time for no disk faults during the first inferences.
            # Off the event loop; failure only costs speed, never correctness.
            if launch_config.prewarm:
                from lmloader.engine.offload_planner import prewarm_page_cache
                size_mb = (model.size or 0) / (1024 * 1024)
                event_log.info(
                    "lifecycle",
                    f"正在预热模型 {model.name} 的页缓存（约 {size_mb / 1024:.1f} GB，"
                    f"首 token 前不再磁盘缺页）…",
                    model=model.name,
                )
                pw_start = time.time()
                ok = await asyncio.to_thread(prewarm_page_cache, model.path)
                event_log.info(
                    "lifecycle",
                    f"页缓存预热{'完成' if ok else '失败'}"
                    f"（{time.time() - pw_start:.1f}s{'，不影响加载' if not ok else ''}）",
                    model=model.name,
                )

            logger.info(f"Starting {engine_kind or 'engine'} ({engine_slot}): port={port}, model={model.name}")
            logger.debug(f"Command: {' '.join(cmd)}")
            event_log.info(
                "lifecycle",
                f"正在加载模型 {model.name}（引擎 {engine_slot}，端口 {port}）…",
                model=model.name, engine_slot=engine_slot, port=port,
            )
            load_start = time.time()
            # 机器在"这一次加载之前"还剩多少：bad allocation / 加载期塌陷这两类失败
            # 只有显存数字判不出来（权重全量上卡时主机侧还要一份工作集），
            # 所以必须在 spawn 之前取，取晚了就是把引擎自己刚吃掉的量当成"当时的空闲"。
            host_free = await _host_free_snapshot()

            try:
                env = self._build_env(launch_config)
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    **no_window_kwargs(),
                )
            except Exception as e:
                logger.error(f"Failed to start engine: {e}")
                event_log.error("lifecycle", f"启动引擎失败：{e}", model=model.name)
                self._used_ports.discard(port)
                return False

            instance = ModelInstance(
                model, process, launch_config,
                pinned=is_resident_model(model, engine_kind, run_config),
            )
            # Snapshot the launch environment before self.instances gains this
            # entry: co_resident must be "who else was on the card", not myself.
            instance.run_env = run_stats.startup_context(
                env=env, co_resident=list(self.instances), host=host_free,
            )
            instance.start_stderr_reader()

            # Bind the engine to the kill-on-close job object BEFORE the health
            # check: the wait below can take minutes, and if this backend dies
            # during it the engine would otherwise be orphaned holding VRAM.
            if not assign_process_to_job(process.pid):
                logger.warning(
                    f"Engine PID {process.pid} not in job object "
                    f"({last_job_error()}); crash cleanup will be unavailable"
                )
                event_log.warning(
                    "lifecycle",
                    f"模型 {model.name} 未纳入进程组保护，若后端异常退出该进程可能残留",
                    model=model.name, port=port,
                )

            healthy = await self._wait_for_health(instance)
            if not healthy:
                logger.error(f"llama-server failed to start for {model.name}")
                # Surface why: a flag the engine build rejects makes it exit
                # within a second, and without this the only clue is a bare
                # "failed to start" that sends you hunting the wrong bug.
                if process.returncode is not None:
                    tail = instance.take_stderr_tail()
                    logger.error(
                        f"Engine exited immediately (rc={process.returncode}). "
                        f"argv={' '.join(cmd)}\n--- engine stderr tail ---\n{tail}"
                    )
                pinned_names = [n for n, i in self.instances.items() if i.pinned]
                hint = (
                    f"。注意：钉选的常驻模型 {'、'.join(pinned_names)} 正占用显存且不会自动卸载，"
                    f"如需空间请手动卸载后重试"
                    if pinned_names and (model.size or 0) / (1024 ** 3) > 8 else ""
                )
                event_log.error(
                    "lifecycle",
                    f"模型 {model.name} 启动失败（健康检查超时或进程退出，端口 {port}）{hint}",
                    model=model.name, port=port,
                )
                await self._kill_process(process)
                self._used_ports.discard(port)
                return False

            # 加载完成后再测一次：只有"加载前"的数字说不出这次加载吃掉了多少主机内存，
            # 而"加载完只剩 0.9G"正是第一次请求 bad allocation 的直接原因。
            instance.run_env["host"] = run_stats.host_with_after(
                instance.run_env.get("host"), await _host_free_snapshot())

            self.instances[model.name] = instance
            self._used_ports.add(port)
            await self._safe_status_update(model.id, "loaded")
            elapsed = time.time() - load_start
            if launch_config.kind == "d3":
                await self._read_d3_contract(instance)
            vision_part = (
                f"，视觉已挂载：{Path(launch_config.mmproj_path).name}"
                if launch_config.mmproj_path else "，纯文本模式"
            )
            if launch_config.kind == "d3":
                modalities = "/".join((instance.system_one or {}).get("modalities") or [])
                vision_part = f"，决策模型（模态：{modalities or 'text'}，走 /v1/systemone）"
            if launch_config.kind == "strata":
                # Context, quantisation and vision live in the model's Strata
                # run config; blaming "纯文本模式" here would be a false claim.
                vision_part = "，参数与视觉由 Strata 运行配置决定"
            if instance.pinned:
                vision_part += "，已钉选：模型切换与闲置均不自动卸载"
            # 加载这一笔到底吃掉了多少机器资源，当场写在日志里：下一次 bad allocation
            # 不用再开任务管理器猜。没测到时 format_host 会给"该引擎不传"占位文本。
            host_txt = run_stats.format_host(instance.run_env.get("host"))
            if host_txt != run_stats.NOT_PASSED:
                vision_part += f"，机器空闲 {host_txt}"
            logger.info(
                f"Loaded {model.name} on port {port} (PID={process.pid}, engine={engine_slot})"
            )
            event_log.info(
                "lifecycle",
                f"模型已加载：{model.name}（端口 {port}，PID {process.pid}，"
                f"耗时 {elapsed:.1f}s{vision_part}）",
                model=model.name, port=port, pid=process.pid,
                engine_slot=engine_slot, duration=round(elapsed, 1),
                mmproj=launch_config.mmproj_path or "",
            )
            return True

    async def unload_model(self, model_name: str) -> bool:
        async with self._lock:
            return await self._unload_model_locked(model_name)

    async def _unload_model_locked(self, model_name: str) -> bool:
        instance = self.instances.get(model_name)
        if not instance:
            logger.warning(f"Model not loaded: {model_name}")
            return False

        logger.info(f"Stopping llama-server for {model_name} (PID={instance.process.pid})")

        # Try graceful shutdown first
        await self._graceful_shutdown(instance)

        self._used_ports.discard(instance.launch_config.port)
        del self.instances[model_name]

        # Bookkeeping must never abort the unload loop: a DB write failure here
        # (e.g. SQLite lock contention with GUI polling) previously propagated
        # out of _unload_all_locked and left every remaining model resident.
        await self._safe_status_update_by_name(model_name, "unloaded")

        logger.info(f"Unloaded {model_name}")
        event_log.info(
            "lifecycle",
            f"模型已卸载：{model_name}（端口 {instance.launch_config.port} 已释放）",
            model=model_name, port=instance.launch_config.port,
        )
        return True

    async def _safe_status_update(self, model_id: int, status: str) -> None:
        """Write model status; swallow errors so cleanup never breaks."""
        try:
            await db.update_model_status(model_id, status)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to persist status '{status}' for model id={model_id}: {e}")

    async def _safe_status_update_by_name(self, model_name: str, status: str) -> None:
        try:
            model = await db.get_model_by_name(model_name)
            if model:
                await db.update_model_status(model.id, status)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to persist status '{status}' for {model_name}: {e}")

    async def _graceful_shutdown(self, instance: ModelInstance):
        """Try graceful shutdown via /shutdown endpoint, then force kill."""
        try:
            client = get_client()
            resp = await client.post(f"{instance.base_url}/shutdown",
                                     timeout=httpx.Timeout(5.0))
            if resp.status_code in (200, 204):
                logger.info(f"Graceful shutdown requested for {instance.model.name}")
                # Wait for process to exit
                try:
                    await asyncio.wait_for(instance.process.wait(), timeout=10.0)
                    return
                except asyncio.TimeoutError:
                    logger.warning("Graceful shutdown timed out, force killing")
        except Exception as e:
            logger.debug(f"Graceful shutdown failed: {e}")

        # Force kill
        await self._kill_process(instance.process)

    async def unload_all(self, keep_pinned: bool = False):
        """Unload every instance.

        keep_pinned=False (the default) is for teardown paths — backend
        shutdown, engine hot-swap that must release exe/dll file locks — where
        nothing may stay resident. Automatic-switch callers pass True.
        """
        async with self._lock:
            await self._unload_all_locked(keep_pinned=keep_pinned)

    async def set_vision(self, model_name: str, enabled: bool) -> bool:
        """Toggle the vision encoder on a loaded model.

        llama-server takes --mmproj at startup, so toggling requires a
        restart of the instance with / without the vision encoder.
        Returns True if the model now runs with vision == enabled.
        """
        instance = self.instances.get(model_name)
        if not instance:
            logger.warning(f"Model not loaded: {model_name}")
            return False

        currently = bool(instance.launch_config.mmproj_path)
        if currently == enabled:
            logger.info(f"Vision already {'on' if enabled else 'off'} for {model_name}")
            return True

        model = instance.model
        await self.unload_model(model_name)
        ok = await self.load_model(model, keep_previous=False, vision_enabled=enabled)
        if ok:
            logger.info(f"Vision {'enabled' if enabled else 'disabled'} for {model_name}")
            event_log.info(
                "vision",
                f"{model_name} 视觉编码器已" + ("挂载" if enabled else "卸载"),
                model=model_name, vision=enabled,
            )
        else:
            # Restore previous state so the UI stays truthful
            logger.error(f"Failed to {'enable' if enabled else 'disable'} vision for {model_name}, restoring")
            event_log.error(
                "vision",
                f"切换 {model_name} 视觉状态失败，正在恢复原状态",
                model=model_name,
            )
            await self.load_model(model, keep_previous=False, vision_enabled=currently)
        return ok

    async def _unload_all_locked(self, keep_pinned: bool = False):
        names = list(self.instances.keys())
        failed: list[str] = []
        for name in names:
            inst = self.instances.get(name)
            # 负 keep_alive（存成 inf）= 常驻：自动切换/加载连坐不卸载，
            # 与钉选同豁免；显式卸载和退出清理（keep_pinned=False）照常。
            if keep_pinned and inst is not None and (
                    inst.pinned or math.isinf(inst.keep_alive_seconds or 0)):
                logger.info(f"Keeping resident model {name} through switch "
                            f"(pinned={inst.pinned})")
                continue
            # One model failing to unload must not strand the rest. Previously a
            # single exception here aborted the whole loop, leaving every
            # later model resident in VRAM after a shutdown/switch.
            try:
                await self._unload_model_locked(name)
            except Exception as e:  # noqa: BLE001
                failed.append(name)
                logger.error(f"Error unloading {name}: {e}")
                event_log.error(
                    "lifecycle",
                    f"卸载模型 {name} 时出错：{e}",
                    model=name,
                )
                # Best-effort: make sure the process is really gone and the port
                # is released even if bookkeeping blew up mid-way.
                inst = self.instances.get(name)
                if inst is not None:
                    try:
                        await self._kill_process(inst.process)
                    except Exception:
                        pass
                    self._used_ports.discard(inst.launch_config.port)
                    self.instances.pop(name, None)
        return failed

    async def switch_model(
        self,
        target_model: ModelRecord,
        keep_previous: bool = False,
    ) -> bool:
        if not keep_previous:
            # 切换也要先问账本，否则同一对模型走 /api/models/switch 还是会被清场
            # ——两条入口必须给同一个答案。这里多解算一次（load_model 里面还会
            # 再来一次）：第二次看到的是让步后的状态，落在容差内不会重复重载。
            if await self._make_room_for(target_model) is not True:
                await self.unload_all(keep_pinned=True)
        return await self.load_model(target_model, keep_previous=keep_previous)

    async def _reap_dead_instances(self) -> list[str]:
        """Drop instances whose engine process has exited.

        An engine can vanish without the backend's knowledge: the GUI's
        kill-on-close job object takes it down when the window closes, a manual
        taskkill does the same, or it crashes outright. Without this the
        registry keeps advertising a model as loaded on port N while nothing is
        listening there — the GUI then shows "loaded" and every inference call
        fails.

        Deliberately does NOT go through ``_unload_model_locked``: that kills
        the process, and here the process is already gone. Only bookkeeping
        (instance entry, port reservation, stderr reader) needs cleaning.

        Locking: this runs on the GUI's poll path, and ``load_model`` holds
        ``_lock`` for the whole load — up to ``startup_timeout`` (120s) while it
        waits for the engine's /health. Taking ``_lock`` here meant a poll during
        a load blocked until the client timed out, which the GUI then read as
        "nothing is loaded" and blanked every badge. So the scan is done on a
        snapshot and only the actual removal takes the lock, and only when there
        is something to remove. A concurrent load can therefore finish without
        this call ever blocking.
        """
        candidates = [
            (name, inst)
            for name, inst in self.instances.items()
            if inst is not None and not inst.is_alive()
        ]
        if not candidates:
            return []

        dead: list[str] = []
        async with self._lock:
            for name, inst in candidates:
                # Re-check under the lock: a concurrent load may have replaced
                # the instance between the snapshot and here.
                current = self.instances.get(name)
                if current is not inst or current is None:
                    continue
                if current.is_alive():
                    continue
                code = getattr(current.process, "returncode", None)
                logger.warning(
                    f"Engine for {name} exited (returncode={code}); "
                    f"dropping stale instance on port {current.launch_config.port}"
                )
                event_log.warning(
                    "lifecycle",
                    f"引擎进程已退出（代码 {code}），{name} 状态已重置为未加载",
                    model=name,
                    port=current.launch_config.port,
                )
                # Release the stderr reader task before dropping the instance.
                task = getattr(current, "_stderr_task", None)
                if task is not None and not task.done():
                    task.cancel()
                self._used_ports.discard(current.launch_config.port)
                self.instances.pop(name, None)
                dead.append(name)

        # The DB has its own status column and external callers read it
        # (routes/models.py decides what to unload at shutdown, and the
        # OpenAI-compatible /v1/models lists it). Leaving it at "loaded" after
        # reaping means the stale state resurfaces on the next restart.
        for name in dead:
            await self._safe_status_update_by_name(name, "unloaded")
        return dead

    async def get_loaded_models(self) -> list[dict]:
        """Loaded-model list for the GUI.

        Reaps dead engines first: this endpoint is polled continuously by the
        GUI, so it is the one place where a stale entry is guaranteed to become
        visible. Filtering here means a model whose engine was killed shows as
        "not loaded" on the very next poll instead of up to a watchdog interval
        later — and it still gets cleaned if the watchdog is not running.

        The reap is bounded by a timeout. This endpoint is on the GUI's poll
        path and the GUI gives up after 10s; if we let it block, a slow client
        would turn into "the list came back empty" instead of an honest error,
        and an empty list means every badge clears. Timing out keeps the
        distinction: the caller either gets a real answer or gets nothing at
        all, never a wrong one.
        """
        try:
            await asyncio.wait_for(self._reap_dead_instances(), timeout=REAP_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning(
                "Reaping dead engines timed out (a load is probably in "
                "progress); reporting the current registry as-is"
            )
        return [inst.to_dict() for inst in self.instances.values()]

    async def get_model_instance(self, model_name: str) -> Optional[ModelInstance]:
        """Return a live instance, or None.

        A stale instance (engine already exited) is reaped here and treated as
        absent, so the caller takes its normal "model not found" path and
        re-loads instead of proxying to a dead port and surfacing a 502.
        """
        inst = self.instances.get(model_name)
        if inst is not None and not inst.is_alive():
            await self._reap_dead_instances()
            inst = self.instances.get(model_name)
        return inst

    async def proxy_request(
        self,
        model_name: str,
        method: str,
        path: str,
        json_data: Optional[dict] = None,
        timeout: float = 300.0,
    ) -> Optional[httpx.Response]:
        instance = self.instances.get(model_name)
        if not instance:
            return None

        url = f"{instance.base_url}{path}"
        try:
            # 共享连接池：按请求新建 httpx.AsyncClient 会白付三份 SSLContext
            # 的 CA 加载（Windows 上 ~450ms），而引擎是明文 127.0.0.1。
            client = get_client()
            per_request = httpx.Timeout(timeout)
            if method.upper() == "GET":
                return await client.get(url, timeout=per_request)
            elif method.upper() == "POST":
                return await client.post(url, json=json_data, timeout=per_request)
            elif method.upper() == "DELETE":
                return await client.delete(url, timeout=per_request)
            else:
                return None
        except Exception as e:
            logger.error(f"Proxy error to {url}: {e}")
            return None

    async def _kill_process(self, process: asyncio.subprocess.Process):
        if process.returncode is not None:
            return

        pid = process.pid
        try:
            if sys.platform == "win32":
                # Kill the whole tree: llama-server can spawn CUDA helper
                # children that survive a parent-only kill and keep VRAM.
                kill_process_tree(pid)
            else:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5.0)
                    return
                except asyncio.TimeoutError:
                    process.kill()
        except Exception as e:
            logger.debug(f"Error killing process: {e}")
            try:
                process.kill()
            except Exception:
                pass

        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning(f"Process {pid} did not exit within 5s of kill")


lifecycle = LifecycleManager()
