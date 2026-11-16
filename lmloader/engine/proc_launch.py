"""ProcessLaunchMixin — 端口、子进程环境、健康检查与 d3 契约。

从 engine/lifecycle.py 拆出：这几步只在启动一只引擎时用到，不需要任何
管理器状态（除 _used_ports）。kill_process_tree 仍留在 façade，因为测试
monkeypatch 的是 engine.lifecycle.kill_process_tree。
"""

import asyncio
import os
import socket
import time
from pathlib import Path
from typing import Optional

import httpx

from lmloader.config import settings
from lmloader.engine.lifecycle_instance import ModelInstance
from lmloader.engine.router import LaunchConfig
from lmloader.logger import logger


class ProcessLaunchMixin:
    def _allocate_port(self) -> Optional[int]:
        start = settings.port_range.start
        end = settings.port_range.end
        for port in range(start, end):
            if port in self._used_ports:
                continue
            if self._is_port_free(port):
                return port
        return None

    def _is_port_free(self, port: int) -> bool:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.1)
                s.bind(("127.0.0.1", port))
                return True
        except OSError:
            return False

    def _build_env(self, launch_config: Optional[LaunchConfig] = None) -> dict:
        env = os.environ.copy()
        cuda_path = settings.cuda_path
        if cuda_path:
            cuda_bin = str(Path(cuda_path))
            # Always prepend. The old `if cuda_bin not in path` guard was a
            # substring test over the whole PATH string: it matched an existing
            # entry with different casing or separators and then skipped the
            # prepend entirely, so the CUDA DLLs stayed invisible to the engine
            # and it silently fell back to CPU with "no usable GPU found".
            # Prepending is idempotent in effect and cheap.
            env["PATH"] = f"{cuda_bin}{os.pathsep}{env.get('PATH', '')}"
        env["BONSAI_THINKING"] = "0"

        # CUDA JIT 的 PTX 缓存。这台机器上的引擎 ARCHS 只到 900，而 RTX 5080
        # Laptop 是 sm_120（Blackwell），所以每个 CUDA kernel 都要从 PTX 现场
        # 编译到 sm_120。
        #
        # 实测（2026-11-16）：同一个 984MB 模型，用默认目录
        # %APPDATA%\NVIDIA\ComputeCache 时恒定 18~20s；换成独立空目录后
        # 冷 25.0s、热 3.0s —— 说明 JIT 结果本来能缓存，只是从默认目录里拿
        # 不到（该目录已 1.9GB / 503 条目，推测超过 CUDA 默认 1GB 上限后被
        # 循环淘汰，这一点未逐条验证）。耗时与权重体积无关：-ngl 0 纯 CPU
        # 只要 0.86s，-ngl 8/16/24/999 全是 ~16s。
        #
        # 给引擎单独一个目录并放宽上限，命中率就不会被 torch / ComfyUI 的
        # 条目冲掉。首次（冷）仍要付一次编译成本，之后稳定命中。
        if not env.get("CUDA_CACHE_PATH"):
            # 目录必须落在普通可写位置：实测放在盘根（D:\_cuda_cache\llama）时
            # CUDA 一个字节都不写、静默退回默认缓存，JIT 照样每次重跑（18.99s），
            # 换成项目内同名目录才生效（冷 18.72s → 热 2.64s）。
            cuda_jit_dir = Path(__file__).resolve().parents[2] / "_cuda_cache" / "llama"
            try:
                cuda_jit_dir.mkdir(parents=True, exist_ok=True)
                env["CUDA_CACHE_PATH"] = str(cuda_jit_dir)
                env.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))
            except OSError as exc:
                logger.warning(f"Could not prepare CUDA JIT cache {cuda_jit_dir}: {exc}")

        # vLLM (Windows community wheel) specifics. Only applied to vLLM
        # launches — the built-in binary/ternary llama engines get an
        # untouched environment, so their behavior is never changed.
        if launch_config is not None and launch_config.kind == "vllm":
            # The engine log reader decodes these pipes as UTF-8
            # (see _stream_output), but a Python child on a cp936 console
            # writes GBK, so every Chinese engine line and every progress bar
            # came through mojibake — and vLLM's APIServer raised
            # UnicodeEncodeError inside its own logging. Same fix the d3 branch
            # uses; unbuffered also keeps the GUI load progress live.
            env.setdefault("PYTHONIOENCODING", "utf-8")
            env.setdefault("PYTHONUNBUFFERED", "1")
            # The wheel defaults to FlashInfer's top-p/top-k sampler, which
            # JIT-compiles a CUDA extension with nvcc + MSVC (cl.exe) on the
            # first run and aborts startup ("Cannot find compiler 'cl.exe'")
            # when no MSVC toolchain is on PATH. Attention uses the prebuilt
            # FlashAttention backend, and the PyTorch sampler is functionally
            # equivalent for serving, so skip the FlashInfer sampler JIT.
            env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            # torch >= 2.10 turns AOT compile on by default. Its entry point
            # does os.makedirs(VLLM_CACHE_ROOT/torch_compile_cache/...) from the
            # EngineCore process, and on Windows that intermittently returns
            # WinError 5 (the dir is being created/scanned elsewhere), which
            # kills the engine mid-startup. The plain inductor cache still
            # caches compiled graphs, so dropping AOT costs startup time only.
            env.setdefault("VLLM_USE_AOT_COMPILE", "0")
            # FlashInfer's JIT workspace defaults to ``%SystemDrive%\_fij``
            # (C:\_fij). It must exist AND be writable at import time, and the
            # long path can also exceed MAX_PATH. Put a flat ``_fij`` on the
            # drive of the running workspace (D:) so it stays off C and the
            # log file can never be locked by a system-drive install.
            # vLLM's usage-telemetry file defaults to
            # ``~/.config/vllm/usage_stats.json`` on C:. Both the APIServer and
            # EngineCore append to it at the same moment, and the loser gets
            # WinError 5 which aborts the engine. Opting out of telemetry kills
            # that write entirely, and the config root moves to the workspace
            # drive so anything else still written there stays off C.
            env.setdefault("VLLM_NO_USAGE_STATS", "1")
            env.setdefault("DO_NOT_TRACK", "1")
            drive = os.path.splitdrive(os.getcwd())[0] or None
            if drive:
                vllm_cache = os.path.join(drive, os.sep, "_vllm_cache")
                cache_dirs = [
                    os.path.join(drive, os.sep, "_fij"),
                    vllm_cache,
                    os.path.join(vllm_cache, "inductor"),
                    os.path.join(vllm_cache, "config"),
                    # vllm/compilation/backends.py builds its torch.compile cache
                    # under VLLM_CACHE_ROOT and mkdir's it from EngineCore; that
                    # create intermittently comes back as WinError 5 on Windows,
                    # which dynamo re-raises as BackendCompilerFailed and kills
                    # the engine mid-startup. Pre-creating it here is the only
                    # thing that avoids it — VLLM_USE_AOT_COMPILE=0 does not
                    # cover this path (it only disables the AOT variant).
                    os.path.join(vllm_cache, "torch_compile_cache"),
                ]
                env.setdefault("FLASHINFER_CACHE_DIR", cache_dirs[0])
                # torch.compile / vLLM caches default to C:\Users\<user>\.cache\vllm.
                # Keep them on the workspace drive so a near-full system drive
                # cannot stall the first (uncached) compile.
                env.setdefault("VLLM_CACHE_ROOT", vllm_cache)
                env.setdefault("TORCHINDUCTOR_CACHE_DIR", cache_dirs[2])
                env.setdefault("VLLM_CONFIG_ROOT", cache_dirs[3])
                # vLLM spawns APIServer + EngineCore which import torch
                # concurrently; two processes creating the same fresh path race
                # on Windows and one gets WinError 5 (access denied) rather than
                # the benign FileExistsError that exist_ok would absorb.
                for d in cache_dirs:
                    for attempt in range(3):
                        try:
                            os.makedirs(d, exist_ok=True)
                            break
                        except OSError as exc:
                            if attempt == 2:
                                logger.warning(
                                    f"Could not pre-create vLLM cache dir {d}: {exc}"
                                )
                            else:
                                time.sleep(0.2)
            # Route any HuggingFace Hub lookups through the configured mirror.
            hf_mirror = getattr(getattr(settings, "download", None), "hf_mirror", None)
            if hf_mirror:
                env.setdefault("HF_ENDPOINT", hf_mirror)

        if launch_config is not None and launch_config.kind == "d3":
            # d3_server.py is a plain Python process whose runtime prints
            # progress bars and box-drawing banners. On a Chinese Windows
            # console (cp936) that raises UnicodeEncodeError inside logging and
            # the whole startup dies on a cosmetic print, so force UTF-8 and
            # unbuffered output — the latter matters because the GUI shows the
            # load progress live.
            env.setdefault("PYTHONIOENCODING", "utf-8")
            env.setdefault("PYTHONUNBUFFERED", "1")
            drive = os.path.splitdrive(os.getcwd())[0] or None
            if drive:
                # Triton (used by flash-linear-attention's gated-deltanet
                # kernels) caches under ~/.triton on the system drive; keep the
                # build off a near-full C: like every other GPU engine here.
                triton_cache = os.path.join(drive, os.sep, "_d3_cache", "triton")
                try:
                    os.makedirs(triton_cache, exist_ok=True)
                    env.setdefault("TRITON_CACHE_DIR", triton_cache)
                except OSError as exc:
                    logger.warning(f"Could not pre-create d3 triton cache {triton_cache}: {exc}")
            hf_mirror = getattr(getattr(settings, "download", None), "hf_mirror", None)
            if hf_mirror:
                env.setdefault("HF_ENDPOINT", hf_mirror)
        if launch_config is not None and launch_config.kind == "strata":
            # The Terminal bundle ships its own Python 3.12 and its strata.cmd
            # launcher scrubs the host's Python variables before starting it.
            # Spawned directly, the same cleanup must happen here: a PYTHONHOME
            # or PYTHONPATH inherited from another install would make the
            # bundled interpreter import that one's standard library.
            env["PYTHONUTF8"] = "1"
            env["PYTHONNOUSERSITE"] = "1"
            env.pop("PYTHONHOME", None)
            env.pop("PYTHONPATH", None)
        return env

    async def _wait_for_health(self, instance: ModelInstance) -> bool:
        # Per-engine-slot configurable timeout (settings.engines.<slot>.startup_timeout)
        slot = instance.launch_config.engine_slot
        slot_cfg = getattr(settings.engines, slot, None)
        if slot_cfg is not None:
            timeout = int(slot_cfg.startup_timeout)
        else:
            # Discovered/custom engines (vLLM, ...): cold start includes model
            # loading + torch.compile cache build + CUDA graph capture and can
            # run well past 120s on the first load. This branch never applies
            # to primary/ternary, which have slot configs.
            timeout = 900
        url = f"{instance.base_url}/health"
        start = time.time()

        while time.time() - start < timeout:
            if instance.process.returncode is not None:
                # stderr is continuously drained by the background reader task
                return False

            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        if self._health_is_ready(instance, resp):
                            return True
            except Exception:
                pass

            await asyncio.sleep(0.5)

        logger.error(f"Health check timed out after {timeout}s for port {instance.launch_config.port}")
        return False

    @staticmethod
    def _health_is_ready(instance: ModelInstance, resp: httpx.Response) -> bool:
        """Whether a 200 from this engine kind actually means "model ready".

        Strata answers 200 on /health (and every other route) from the moment
        its API socket is bound, and reports readiness in the JSON body — a
        bare 200 would mark the model loaded while it is still starting, and
        the first chat would then sit in a loading server. The service name
        also guards against some other program answering on our port.
        """
        if instance.launch_config.kind != "strata":
            return True
        try:
            body = resp.json()
        except Exception:  # noqa: BLE001 - a non-JSON body proves nothing
            return False
        return (
            isinstance(body, dict)
            and body.get("service") == "strata"
            and body.get("loaded") is True
        )

    async def _read_d3_contract(self, instance: ModelInstance) -> None:
        """Ask a d3 server what it can actually do (modalities and limits).

        The package derives this from its own weights (vision tower present or
        not, kernel availability), so reading it beats guessing from files, and
        the GUI shows it instead of an empty chat box.
        """
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(f"{instance.base_url}/v1/models")
                if resp.status_code != 200:
                    return
                models = (resp.json() or {}).get("models") or []
                if models:
                    instance.system_one = models[0]
        except Exception as e:  # noqa: BLE001 - a missing contract is cosmetic
            logger.debug(f"Could not read d3 contract: {e}")
