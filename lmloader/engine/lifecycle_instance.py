"""ModelInstance — 一个已加载引擎实例的状态与日志解析。

从 engine/lifecycle.py 拆出：存活判定、显存/缓存行解析、stderr 读取都只
围绕这一只实例，与进程的 spawn/kill/看门狗无关。façade（engine/lifecycle.py）
原样 re-export ModelInstance 与 is_decision_model，旧 import 路径不变。
"""

import asyncio
import math
import re
import time
from collections import deque
from typing import Optional

from lmloader.engine.router import LaunchConfig, router
from lmloader.engine import run_stats
from lmloader.infra.database import ModelRecord, db
from lmloader.infra.events import event_log
from lmloader.logger import logger


# llama-common echoes every resolved parameter and tokenizer detail, but only
# once verbosity passes its default. We assembled those arguments ourselves, so
# echoing them back is noise; the server's own operational lines still pass.
# See _read_stderr, which pairs this with libllama's untagged INFO stream.
_V4_ECHO_TAGS = frozenset({"common_param", "common_init_", "common_params_fit_impl"})

# Only used to decide what must never be swallowed as a multi-line-dump
# continuation: llama.cpp prints its own aborts and ggml assertion failures
# without the "<elapsed> <level> " prefix, so nothing but the wording tells us.
_CRASH_KEYS = ("error", "fatal", "failed", "abort", "assert", "exception")


def is_decision_model(model: ModelRecord, engine_kind: str) -> bool:
    """True for either shape of decision model: a d3 package (kind "d3") or a
    decision-type GGUF. The GGUF variant resolves with kind "llama" (see
    router.resolve_engine), so its ``decision_type`` metadata is the only mark.

    ``engine_kind`` is the caller's already-resolved shortcut; the record is
    judged on its own so callers that never resolved an engine (the model list)
    get the same answer from one implementation.
    """
    return engine_kind == "d3" or router.is_decision_model(model)


def is_resident_model(model: ModelRecord, engine_kind: str,
                      run_cfg: Optional[dict]) -> bool:
    """钉选（自动路径绝不卸载）的完整判据：决策模型 + 用户勾了「常驻」的模型。

    只看 ``decision_type`` 这个 GGUF 键会把"身份"押在文件格式上：一只 0.5B 的路由
    模型每次请求都要用，却因为没写那个键而被连坐卸载，而一只更大的临时对话模型
    反而豁免。``resident`` 是运行配置里的一等标记，与架构、量化、包格式无关，
    由人（或调用方）按角色勾选，解算器只负责把它当成不可让步的额度。
    """
    return is_decision_model(model, engine_kind) or bool(
        (run_cfg or {}).get("resident"))


class ModelInstance:
    def __init__(
        self,
        model: ModelRecord,
        process: asyncio.subprocess.Process,
        launch_config: LaunchConfig,
        pinned: bool = False,
    ):
        self.model = model
        self.process = process
        self.launch_config = launch_config
        # Decision models are resident infrastructure (served on
        # /v1/systemone, slow to cold-start): automatic eviction paths —
        # switch bulk-unload and the idle watchdog — must never take them.
        # Explicit user unload and backend shutdown still do.
        self.pinned = pinned
        # Ollama-style per-request residency (see infra/keep_alive.py):
        # None = server default; PINNED = no idle timeout; 0 = unload after the
        # response (the route does that); anything else = seconds.
        # Deliberately separate from `pinned`: a negative keep_alive survives the
        # idle timer but is still evictable when another model needs the card,
        # which is exactly Ollama's contract.
        self.keep_alive_seconds: Optional[float] = None
        self.base_url = f"http://{launch_config.host}:{launch_config.port}"  # FIXED: B5
        self.started_at = time.time()
        # Last time this instance served a request; drives idle auto-unload.
        self.last_active_at = time.time()
        self._stderr_task: Optional[asyncio.Task] = None
        self._stdout_task: Optional[asyncio.Task] = None
        # Bounded raw-stderr ring, only read when the engine dies at boot so a
        # rejected launch flag can be diagnosed instead of guessed at.
        self._stderr_raw: deque[str] = deque(maxlen=80)
        # Same for stdout: some engines (Strata) report their startup there,
        # and a reader that never drains it can block the engine on a full pipe.
        self._stdout_raw: deque[str] = deque(maxlen=80)
        # slot -> latest timing metrics parsed from print_timing output
        self.latest_timing: dict[int, dict] = {}
        # NInfer 的实时速率：累计计数器在 /stats 里，靠后台轮询算增量比。
        self._ninfer_live_task: Optional[asyncio.Task] = None
        # slot -> 本轮的 prompt-cache 命中数（token）。引擎在 prompt 处理**之前**
        # 打 `cached n_tokens = N`，而 `prompt eval time` 那条要等处理完才打，
        # 且它会把 latest_timing[slot] 整体替换掉 —— 所以命中数先存在这里，
        # 由 prompt 分支取走并清空，避免上一轮的值串到下一轮。
        self._pending_cached: dict[int, int] = {}
        # (device, kind) -> the distinct allocations the engine printed for it,
        # as (printing function, MiB). One key can legitimately hold several
        # buffers: with MTP on, llama.cpp prints CUDA0 KV twice — the main
        # context's q4_0 buffer and the draft context's f16 one (measured at ctx
        # 65536 / -ngl 60: 1080.00 + 256.00 MiB, and the free-VRAM delta of
        # 15293 MiB only reconciles if both are counted). But sched_reserve also
        # reprints the *same* reservation on every graph re-reserve, so an
        # identical (function, MiB) pair under one key is a reprint, not a second
        # buffer. Two separate buffers of exactly the same size printed by the
        # same function would be merged here — that costs at most the 0.95 MiB
        # per-context output buffer, not a KV or weights line.
        self.memory_buffers: dict[tuple[str, str], list[tuple[str, float]]] = {}
        self.memory_summary_emitted = False
        # prompt 缓存的**实时占用**（引擎每轮 update 打一条 "cache state: N prompts,
        # X MiB (limits: L MiB, T tokens...)"）。这跟 --cache-ram 设的上限是两回事：
        # 上限是"设了多少"，这条才是"当下占了多少"。2026-10-21 那次 2.4 t/s 的塌陷
        # 就是占用（6 条 4754 MiB）逼近上限（8192 MiB）时发生的，光看配置列查不出来。
        # None = 这条引擎版本/级别下没打过，不写成 0。
        self.cache_state: Optional[dict] = None
        # 速度档案的"负载上下文"：加载那一刻有谁同驻、当时解算出的显存账。
        # 由 load_model 填，_parse_timing 每条记录原样带走——没有它，同一个配置
        # 在不同共存状态下跑出的速度差会被当成配置差异。
        self.run_env: dict = {}
        # d3 packages only: the System One contract reported by the package's
        # own server (modalities, token/media limits). None for other engines.
        self.system_one: Optional[dict] = None

    def is_alive(self) -> bool:
        """True while the engine process is still running.

        Uses only ``returncode``, matching the rest of this module (see
        ``_wait_for_health`` and ``_kill_process``). Do NOT be tempted to call
        ``poll()`` here: ``asyncio.subprocess.Process`` on Windows has no such
        method and raises AttributeError — an earlier version of this function
        called it, treated the AttributeError as "cannot tell", and consequently
        marked every healthy engine as dead.

        asyncio updates ``returncode`` via its child watcher, so it becomes
        non-None once the process is reaped. It can lag by a fraction of a
        second after the exit, which is harmless for our purpose: the dead
        engine is corrected on the next poll either way.
        """
        proc = self.process
        if proc is None:
            return False
        return getattr(proc, "returncode", None) is None

    def _arg_value(self, key: str) -> Optional[str]:
        args = self.launch_config.args
        for i, a in enumerate(args):
            if a == key and i + 1 < len(args):
                return args[i + 1]
        return None

    def to_dict(self) -> dict:
        return {
            "model": self.model.to_dict(),
            "port": self.launch_config.port,
            "engine_slot": self.launch_config.engine_slot,
            "engine_kind": self.launch_config.kind,
            # The GUI shows this row's call URL, and a decision model has no
            # chat endpoint — read it off the same predicate the loader used to
            # pin it, so the badge and the refusal can never disagree.
            "is_decision_model": is_decision_model(self.model, self.launch_config.kind),
            "pinned": self.pinned,
            # Ollama-compatible residency: null = server default, -1 = pinned
            # (no idle timeout), otherwise the per-request keep_alive in seconds.
            # inf 不在 JSON 里合法，序列化前必须转成 -1；/api/ps 按负数判常驻。
            "keep_alive_seconds": (-1 if math.isinf(self.keep_alive_seconds or 0)
                                   else self.keep_alive_seconds),
            "last_active_at": self.last_active_at,
            "system_one": self.system_one,
            "base_url": self.base_url,
            "api_base": f"{self.base_url}/v1",
            "pid": self.process.pid,
            "started_at": self.started_at,
            "mmproj": self.launch_config.mmproj_path,
            # llama 用 `-c`，NInfer 用 `--max-context`；只认 `-c` 会让聊天页的
            # 「上下文 x/-」永远没有分母。
            "ctx_size": self._arg_value("-c") or self._arg_value("--max-context"),
            "gpu_layers": self._arg_value("--n-gpu-layers"),
            "threads": self._arg_value("--threads"),
            "parallel": self._arg_value("--parallel"),
            "flash_attn": self._arg_value("--flash-attn"),
            "metrics": self._latest_metrics(),
            "memory": self.memory_breakdown(),
            "cache_state": self.cache_state,
            # 这一行给实时区用：它记的是"这次加载之前"机器还剩多少，加载后不再变，
            # 所以要跟 cache_state（每次请求都刷新）一样能读到，否则当场就看不出
            # bad allocation 是不是主机内存不够。
            "host_free": (self.run_env or {}).get("host"),
        }

    def _latest_metrics(self) -> Optional[dict]:
        """Most recent timing snapshot across slots (LM Studio-style stats)."""
        if not self.latest_timing:
            return None
        slot, m = max(self.latest_timing.items(), key=lambda kv: kv[1].get("ts", 0))
        out = dict(m)
        out["slot"] = slot
        # Prefer the full-request average once the request has finished.
        if out.get("tg_final"):
            out["tg"] = out["tg_final"]
        return out

    # llama.cpp prefixes every stderr line it initiates with "<elapsed> <level>
    # <tag>: " — "1.23.456.789 I srv  llama_server: ...". llama-common and the
    # server insert a module word (srv/cmn/slot/spec) before the function name,
    # libllama lines have no module, and "slot  operator ():" puts empty parens
    # before the colon, so the tag has to be allowed to be followed by them.
    _RE_ENG_LINE = re.compile(
        r"^\d+\.\d+\.\d+\.\d+\s+([IWED])\s+(?:(srv|cmn|slot|spec)\s+)?(\S+?)\s*(?:\(\S*\)\s*)?:"
    )

    # llama.cpp prints one line per (device, buffer class) when it allocates,
    # e.g. "load_tensors:  CPU_Mapped model buffer size = 2009.38 MiB" or
    # "llama_kv_cache:  CUDA0 KV buffer size = 96.00 MiB". Only visible at -lv 4.
    _RE_MEMBUF = re.compile(
        r"\b(?P<device>[A-Za-z][A-Za-z0-9_]*)\s+"
        r"(?P<kind>model|KV|RS|compute|output)\s+buffer size\s*=\s*"
        r"(?P<mib>[0-9]+(?:\.[0-9]+)?)\s*MiB"
    )
    _MEM_KINDS = {
        "model": "weights",
        "KV": "kv",
        "RS": "recurrent",
        "compute": "compute",
        "output": "output",
    }

    @staticmethod
    def _device_bucket(device: str) -> str:
        """CUDA0/Vulkan0/Metal are device memory; CPU*/…_Host are system RAM.

        Pinned host buffers show up as "CUDA_Host", so the _Host suffix must be
        checked before the CUDA prefix.
        """
        if device.startswith("CPU") or device.endswith("_Host"):
            return "ram"
        return "vram"

    def parse_memory_line(self, line: str) -> bool:
        """Record one allocation-report line. True if this line was one."""
        m = self._RE_MEMBUF.search(line)
        if not m:
            return False
        kind = self._MEM_KINDS.get(m.group("kind"))
        if not kind:
            return False
        # The printing function is what tells a second allocation apart from a
        # reprint of the first: both the main and the draft KV cache are printed
        # by llama_kv_cache, so only the size can separate them.
        eng = self._RE_ENG_LINE.match(line)
        tag = eng.group(3) if eng else "?"
        entry = (tag, float(m.group("mib")))
        buffers = self.memory_buffers.setdefault(
            (m.group("device"), kind), [])
        if entry not in buffers:
            buffers.append(entry)
        return True

    def memory_breakdown(self) -> Optional[dict]:
        """Engine-reported weights / KV / state split across VRAM and RAM, MiB.

        None until the engine has printed anything, so the GUI can tell "not
        reported yet" apart from "reported as zero".
        """
        if not self.memory_buffers:
            return None
        buckets: dict[str, dict[str, float]] = {
            "vram": {}, "ram": {},
        }
        devices: dict[str, dict[str, float]] = {}
        for (device, kind), entries in self.memory_buffers.items():
            mib = sum(v for _tag, v in entries)
            bucket = self._device_bucket(device)
            buckets[bucket][kind] = buckets[bucket].get(kind, 0.0) + mib
            devices.setdefault(device, {})[kind] = mib
        return {
            "vram": buckets["vram"],
            "ram": buckets["ram"],
            "devices": devices,
            "total_mib": {
                "vram": sum(buckets["vram"].values()),
                "ram": sum(buckets["ram"].values()),
            },
        }

    def _memory_log_line(self) -> str:
        bd = self.memory_breakdown()
        if not bd:
            return ""
        v, r = bd["vram"], bd["ram"]
        return (
            f"显存 权重 {v.get('weights', 0):.0f} + KV {v.get('kv', 0):.0f} "
            f"+ 状态 {v.get('recurrent', 0):.0f} + 计算 {v.get('compute', 0):.0f} MiB；"
            f"内存 权重 {r.get('weights', 0):.0f} + KV {r.get('kv', 0):.0f} "
            f"+ 状态 {r.get('recurrent', 0):.0f} + 计算 {r.get('compute', 0):.0f} MiB"
        )

    # llama.cpp prints this on every srv update once the prompt cache is wired
    # up: "cache state: 6 prompts, 4754.323 MiB (limits: 8192.000 MiB, 16128
    # tokens, 8589934592 est)". The trailing "est" field appeared with the
    # -4139-era cache accounting and is absent on older builds, so it is optional.
    _RE_CACHE_STATE = re.compile(
        r"cache state:\s*(?P<prompts>\d+)\s+prompts,\s*(?P<mib>[0-9]+(?:\.[0-9]+)?)\s*MiB"
        r"\s*\(limits:\s*(?P<limit_mib>[0-9]+(?:\.[0-9]+)?)\s*MiB,\s*"
        r"(?P<limit_tokens>\d+)\s+tokens(?:,\s*(?P<est>\d+)\s+est)?\)"
    )

    def parse_cache_state_line(self, line: str) -> bool:
        """Record the live prompt-cache occupancy. True if this line was one."""
        m = self._RE_CACHE_STATE.search(line)
        if not m:
            return False
        self.cache_state = {
            "prompts": int(m.group("prompts")),
            "mib": float(m.group("mib")),
            "limit_mib": float(m.group("limit_mib")),
            "limit_tokens": int(m.group("limit_tokens")),
            "est": int(m.group("est")) if m.group("est") else None,
            "ts": time.time(),
        }
        return True

    # print_timing line patterns (llama.cpp / PrismML fork share these)
    _RE_TG = re.compile(
        r"print_timing:\s*id\s+(\d+)\s*\|.*?n_gen\s*=\s*(\d+)\s*,\s*tg\s*=\s*([\d.]+)\s*t/s"
        r"(?:\s*,\s*tg_3s\s*=\s*([\d.]+))?"
    )
    _RE_PROMPT = re.compile(
        r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*"
        r"\([^)]*?([\d.]+)\s*tokens per second\)"
    )
    _RE_EVAL = re.compile(
        r"(?<![A-Za-z])eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens\s*"
        r"\([^)]*?([\d.]+)\s*tokens per second\)"
    )
    _RE_ACCEPT = re.compile(
        r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\s*\)"
        r"\s*,\s*mean len\s*=\s*([\d.]+)"
    )
    # llama.cpp 在处理 prompt **之前**打这行：
    #   slot operator(): id  0 | task 0 | new prompt, ..., task.n_tokens = 2670
    # 命中量不能直接读 `cached n_tokens` —— 那行在一次 prefill 里会按 ubatch 反复
    # 打印（实测 0 → 1310 → 2154 → 2666），它是"处理到第几个 token"的游标，最后
    # 一个值恒等于总长。真正的复用量是
    #       命中 = task.n_tokens − (prompt eval time 的 token 数)
    # 实测对照：同一个 5205 token 的 prompt 连发，第 2 次 prompt_n=1 → 命中 5204，
    # 与引擎 /completion 自报的 cache_n 一致。
    _RE_TASK_TOKENS = re.compile(r"task\.n_tokens\s*=\s*(\d+)")
    _RE_SLOT_ID = re.compile(r"\bid\s+(\d+)\s*\|")
    # NInfer prints one summary line per finished request instead of llama's
    # two eval-time lines:
    #   INFO  req#1 done | openai-chat | stop token | prompt 59 | output 51 |
    #         cache 0 (0.0%) | TTFT 234 ms | total 807 ms |
    #         prefill 252.5 tok/s | decode 88.5 tok/s
    # Two traps that silently drop requests: a long one switches the time unit
    # (`total 1.3s`) and a fast prefill gets a `k` suffix (`prefill 1.18k
    # tok/s`). Both are matched explicitly and normalised below.
    # The every-5s `throughput | 5.0s | prefill ... | decode ...` line carries
    # the same rate words, so the match is anchored on `req#N done` — without
    # that anchor a running average would be recorded as a finished request.
    _RE_NINFER_DONE = re.compile(
        r"req#(\d+)\s+done\b.*?"
        r"\bprompt\s+(\d+)\s*\|\s*output\s+(\d+)\s*\|\s*"
        r"cache\s+(\d+)\s*\([\d.]+%\).*?"
        r"TTFT\s+([\d.]+)\s*(ms|s)\s*\|\s*total\s+([\d.]+)\s*(ms|s).*?"
        r"prefill\s+([\d.]+)(k?)\s*tok/s\s*\|\s*decode\s+([\d.]+)(k?)\s*tok/s"
    )

    @staticmethod
    def _ninfer_seconds(value: str, unit: str) -> float:
        v = float(value)
        return v if unit == "s" else v / 1000.0

    @staticmethod
    def _ninfer_rate(value: str, kflag: str) -> float:
        v = float(value)
        return v * 1000.0 if kflag else v

    @staticmethod
    def _ninfer_live_rate(samples, window_s: float = 2.0) -> Optional[float]:
        """从 /stats 的累计计数器算最近的 decode 速率。

        `counters.committed_decode_tokens` 与
        `host_work.work_class_seconds.decode_device_wait` 都是累计量，两者的
        增量比就是引擎自己的 decode 速率 —— 跟 `req#N done | decode X tok/s`
        同口径（分母是设备时间而不是墙钟，排队空转不会被算进去）。实测同一次
        请求引擎报 109.6 t/s，这里 2 s 窗口读到 102~124，收尾时对齐。
        """
        if len(samples) < 2:
            return None
        t_now, dw_now, tok_now, _running = samples[-1]
        base = samples[0]
        for sample in samples:
            if t_now - sample[0] <= window_s:
                base = sample
                break
        d_tokens = tok_now - base[2]
        d_device = dw_now - base[1]
        if d_tokens <= 0 or d_device < 0.05:
            return None
        return d_tokens / d_device

    async def _poll_ninfer_live(self):
        """NInfer 生成过程中的实时速度：轮询 /stats 的累计计数器。

        NInfer 的准确速度只在请求结束那条 `req#N done` 里。它另外每 5 s 打一条
        `throughput | 5.0s | ... | decode X tok/s`，但那是引擎自己的节拍：实测
        一次 7.4 s 的对话只碰上一条，且窗口大半落在请求之外（读出来 26 t/s，
        实际 106 t/s）。所以这里不用那行，改用计数器的增量比。
        """
        from lmloader.infra.http_pool import get_client

        url = f"http://127.0.0.1:{self.launch_config.port}/stats"
        samples: deque = deque(maxlen=24)
        while self.process.returncode is None:
            await asyncio.sleep(0.5)
            try:
                resp = await get_client().get(url, timeout=2.0)
                data = resp.json()
            except Exception:
                continue
            counters = data.get("counters") or {}
            work = ((data.get("host_work") or {}).get("work_class_seconds") or {})
            tokens = int(counters.get("committed_decode_tokens") or 0)
            device_s = float(work.get("decode_device_wait") or 0.0)
            running = int((data.get("requests") or {}).get("running") or 0)
            samples.append((time.monotonic(), device_s, tokens, running))
            # 空闲时那条不算：收尾后计数器停住，增量会是 0/0，而"上一窗"的
            # 残留样本会把刚写好的收尾快照顶成一个旧值。
            if running < 1:
                continue
            rate = self._ninfer_live_rate(samples)
            if rate is None:
                continue
            # 只放速率，不放 token 数：这里没有干净的"本次请求累计"，冒充就是假数。
            self.latest_timing[0] = {
                "ts": time.time(),
                "tg": rate,
                "tg_3s": rate,
                "live": True,
            }

    def _note_task_tokens(self, line: str) -> None:
        """记下本轮 prompt 的**总长**，prompt eval 行到了再减出命中量。"""
        m = self._RE_TASK_TOKENS.search(line)
        if not m:
            return
        idm = self._RE_SLOT_ID.search(line)
        slot = int(idm.group(1)) if idm else 0
        self._pending_cached[slot] = int(m.group(1))

    def _parse_timing(self, line: str):
        """Parse one engine line; on a print_timing hit, record metrics + event.

        返回一条速度档案记录（仅生成收尾那条），由 _read_stderr 落库。
        """
        m = self._RE_NINFER_DONE.search(line)
        if m:
            (_req, prompt_tok, output_tok, cache_tok,
             ttft_val, ttft_unit, total_val, total_unit,
             prefill_val, prefill_k, decode_val, decode_k) = m.groups()
            prefill_tps = self._ninfer_rate(prefill_val, prefill_k)
            decode_tps = self._ninfer_rate(decode_val, decode_k)
            ttft_ms = self._ninfer_seconds(ttft_val, ttft_unit) * 1000.0
            total_ms = self._ninfer_seconds(total_val, total_unit) * 1000.0
            slot = 0  # NInfer has no slot ids; a request ends as one lane event
            snap = {
                "ts": time.time(),
                "prompt_tokens": int(prompt_tok),
                "prompt_tps": prefill_tps,
                "cached_tokens": int(cache_tok),
                "gen_tokens": int(output_tok),
                "tg_final": decode_tps,
                "tg": decode_tps,
                "ttft_ms": ttft_ms,
                "total_ms": total_ms,
            }
            self.latest_timing[slot] = snap
            event_log.info(
                "timing",
                f"提示词处理 {prompt_tok} tokens @ {prefill_tps:.1f} t/s；"
                f"生成 {output_tok} tokens @ {decode_tps:.1f} t/s"
                f"（TTFT {ttft_ms:.0f} ms）",
                model=self.model.name, slot=slot,
                metrics={"kind": "tg_final", "tg": decode_tps,
                         "gen_tokens": int(output_tok)},
            )
            lc = self.launch_config
            return run_stats.build_record(
                model_name=self.model.name,
                args=getattr(lc, "args", None) or [],
                engine_kind=getattr(lc, "kind", None),
                build=getattr(lc, "engine_slot", None),
                snap=snap, slot=slot,
                env={**getattr(self, "run_env", {}),
                     "mem": self.memory_breakdown(),
                     "cache": self.cache_state},
            )

        m = self._RE_ACCEPT.search(line)
        if m:
            rate, accepted, generated, mean_len = m.groups()
            slot = self._slot_from_line(line)
            snap = self.latest_timing.setdefault(slot, {"ts": time.time()})
            snap.update({
                "ts": time.time(), "acceptance": float(rate),
                "accepted": int(accepted), "drafted": int(generated),
                "mean_len": float(mean_len),
            })
            event_log.info(
                "timing",
                f"MTP 命中率 {float(rate) * 100:.1f}%（接受 {accepted} / 草稿 {generated}），"
                f"平均每轮命中 {float(mean_len):.2f} tokens",
                model=self.model.name, slot=slot,
                metrics={"kind": "acceptance", "acceptance": float(rate),
                         "accepted": int(accepted), "drafted": int(generated),
                         "mean_len": float(mean_len)},
            )
            return

        m = self._RE_TG.search(line)
        if m:
            slot_s, n_gen, tg, tg3 = m.groups()
            slot = int(slot_s)
            snap = self.latest_timing.setdefault(slot, {"ts": time.time()})
            # Live snapshot (printed every ~3s during long generations);
            # the final eval-time line below supersedes it.
            snap.update({
                "ts": time.time(), "n_gen": int(n_gen), "tg": float(tg),
                "tg_3s": float(tg3) if tg3 else float(tg),
            })
            return

        m = self._RE_PROMPT.search(line)
        if m:
            tokens, tps = m.groups()
            slot = self._slot_from_line(line)
            snap = {
                "ts": time.time(),
                "prompt_tokens": int(tokens),
                "prompt_tps": float(tps),
            }
            # 总长先到、这条后到。命中 = 总长 − 本次实算，取走即清 ——
            # 不留到下一轮冒充当轮的命中。
            total = self._pending_cached.pop(slot, None)
            if total is not None:
                hit = total - int(tokens)
                if hit >= 0:
                    snap["cached_tokens"] = hit
            self.latest_timing[slot] = snap
            event_log.info(
                "timing",
                f"提示词处理 {tokens} tokens @ {float(tps):.1f} t/s",
                model=self.model.name, slot=slot,
                metrics={"kind": "prompt", "prompt_tokens": int(tokens),
                         "prompt_tps": float(tps)},
            )
            return

        m = self._RE_EVAL.search(line)
        if m:
            tokens, tps = m.groups()
            slot = self._slot_from_line(line)
            snap = self.latest_timing.setdefault(slot, {"ts": time.time()})
            snap.update({"ts": time.time(), "gen_tokens": int(tokens),
                         "tg_final": float(tps)})
            # Final authoritative generation speed for this request.
            snap.setdefault("tg", float(tps))
            event_log.info(
                "timing",
                f"生成 {tokens} tokens，平均速度 {float(tps):.1f} t/s",
                model=self.model.name, slot=slot,
                metrics={"kind": "tg_final", "tg": float(tps),
                         "gen_tokens": int(tokens)},
            )
            lc = self.launch_config
            return run_stats.build_record(
                model_name=self.model.name,
                args=getattr(lc, "args", None) or [],
                engine_kind=getattr(lc, "kind", None),
                build=getattr(lc, "engine_slot", None),
                snap=snap, slot=slot,
                env={**getattr(self, "run_env", {}),
                     "mem": self.memory_breakdown(),
                     "cache": self.cache_state},
            )

    @staticmethod
    def _slot_from_line(line: str) -> int:
        m = re.search(r"print_timing:\s*id\s+(\d+)\s*\|", line)
        return int(m.group(1)) if m else 0

    def start_stderr_reader(self):
        """Start background tasks that drain both pipes and prevent blocking."""
        if self.process.stderr:
            self._stderr_task = asyncio.create_task(self._read_stderr())
        if getattr(self.process, "stdout", None):
            self._stdout_task = asyncio.create_task(self._read_stdout())
        if self.launch_config.kind == "ninfer":
            self._ninfer_live_task = asyncio.create_task(self._poll_ninfer_live())

    async def _read_stdout(self):
        """Drain stdout; the engine protocol lives on stderr, so this is only
        a safety valve (a full stdout pipe freezes the child mid-generation)."""
        try:
            while self.process.returncode is None:
                line = await self.process.stdout.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace").rstrip()
                if not decoded:
                    continue
                self._stdout_raw.append(decoded)
                logger.debug(
                    f"[engine-stdout:{self.launch_config.port}] {decoded[:500]}"
                )
        except (AttributeError, ValueError):
            # Streams closed by an unload/kill while the loop was waiting.
            pass

    def take_stderr_tail(self, limit: int = 25) -> str:
        """Recent raw stderr lines, for diagnosing an engine that died at boot."""
        lines = [ln for ln in getattr(self, "_stderr_raw", []) if ln.strip()]
        return "\n".join(lines[-limit:]) or "(no stderr captured)"

    def touch_activity(self):
        """Mark this instance as recently used (resets the idle-unload timer)."""
        self.last_active_at = time.time()

    def apply_keep_alive(self, seconds: Optional[float]) -> None:
        """Ollama-style per-request residency, measured from this request."""
        self.keep_alive_seconds = seconds
        self.touch_activity()

    def idle_limit_minutes(self, default_minutes: float) -> float:
        """This instance's idle limit: its own keep_alive, else the server default."""
        if self.keep_alive_seconds is None:
            return default_minutes
        if math.isinf(self.keep_alive_seconds):
            return math.inf
        return self.keep_alive_seconds / 60.0

    def idle_minutes(self) -> float:
        return (time.time() - self.last_active_at) / 60.0

    @staticmethod
    def _clean_engine_line(raw: str) -> str | None:
        """Normalise one llama-server stderr line; drop progress-bar noise."""
        # Progress bars use carriage returns; keep the last segment only.
        line = raw.replace("\r", "\n").strip().splitlines()
        line = line[-1].strip() if line else ""
        if not line:
            return None
        # llama.cpp load progress: "... 42.3% 1.2/3.4 GB ..."
        import re
        if re.search(r"\d+(?:\.\d+)?%\s+[\d.]+\s*[KMG]?B", line):
            return None
        if re.fullmatch(r"[.\s|/\\#=\-]+", line):
            return None
        return line[:1000]

    async def _read_stderr(self):
        """Drain stderr (prevents pipe blocking) and mirror to Developer Logs."""
        emitted = 0
        last_level = ""
        cap = 1200  # per-instance ceiling so a chatty engine can't flood the ring
        try:
            while self.process.returncode is None:
                line = await self.process.stderr.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace")
                self._stderr_raw.append(decoded.rstrip())
                cleaned = self._clean_engine_line(decoded)
                if not cleaned:
                    continue
                logger.debug(f"[llama-server:{self.launch_config.port}] {cleaned}")
                # print_timing lines become structured timing events / metrics
                # instead of raw engine log noise.
                # llama's structured timing rides on `print_timing:` lines;
                # NInfer's rides on its per-request `req#N done` summary. Both
                # must reach _parse_timing; every other engine keeps the raw
                # path untouched (no extra regex work on their lines).
                is_ninfer = self.launch_config.kind == "ninfer"
                if "print_timing" in cleaned or (is_ninfer and "req#" in cleaned):
                    try:
                        rec = self._parse_timing(cleaned)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"timing parse error: {e}")
                        continue
                    if rec is not None:
                        # The write is best-effort: a sqlite hiccup must never
                        # stop this drain, because a full stderr pipe freezes
                        # the engine mid-generation.
                        try:
                            await db.add_run_stat(rec)
                        except Exception as e:  # noqa: BLE001
                            logger.debug(f"run stat write failed: {e}")
                    continue
                if self.parse_memory_line(cleaned):
                    continue
                # 本轮 prompt 的总长：命中量要拿它减去 prompt eval 的实算数。
                # 先按子串筛，避免每行都跑正则 —— 这条在热点路径上。
                if "task.n_tokens" in cleaned:
                    self._note_task_tokens(cleaned)
                # Recorded, then left to follow its existing log path: at -lv 3
                # this line is already echoed to Developer Logs, and the parse
                # must not change what he sees there.
                self.parse_cache_state_line(cleaned)
                low = cleaned.lower()
                m = self._RE_ENG_LINE.match(cleaned)
                eng_level = m.group(1) if m else ""
                eng_module = m.group(2) if m else None
                eng_tag = m.group(3) if m else ""
                if m:
                    last_level = eng_level
                # -lv 4 (needed for the allocation report above) also switches on
                # libllama's whole INFO stream — tensor tables, metadata dumps,
                # scheduler reserves. None of it appeared at the old default of 3,
                # and it would bury the Developer Logs, so it stays in the debug
                # file. Errors and warnings still pass.
                if eng_level == "I" and (
                    eng_module is None or eng_tag in _V4_ECHO_TAGS
                ):
                    continue
                # llama.cpp tags every line it initiates with "<elapsed> <level> ",
                # but a multi-line dump (chat-template example, sampler parameter
                # block) prints its body lines untagged. Split out, those read as
                # garbage. Other engines are untagged by nature, so a bare line is
                # only a continuation when it follows a tagged INFO line — and even
                # then a line that talks about failing is kept, because a crash
                # trace from llama.cpp has no prefix of its own.
                if (
                    not m
                    and self.launch_config.kind == "llama"
                    and last_level == "I"
                    and not any(k in low for k in _CRASH_KEYS)
                ):
                    continue
                if emitted >= cap:
                    continue
                emitted += 1
                # Benign, self-handled engine notices that fire on every load —
                # surface them as info rather than scary warnings.
                benign = (
                    "embeddings enabled with n_batch",
                    "setting n_batch = n_ubatch",
                    "cors is set to allow all origins",
                    "this can be a security risk (cross-origin",
                    "more info: https://github.com/ggml-org/llama.cpp/pull/25655",
                )
                is_benign = any(k in low for k in benign)
                if eng_level == "E" or any(
                    k in low for k in ("error:", "fatal", "failed to", "aborted")
                ):
                    event_log.error("engine", cleaned, model=self.model.name)
                elif is_benign:
                    event_log.info("engine", cleaned, model=self.model.name)
                elif eng_level == "W" or any(k in low for k in ("warn", "deprecat")):
                    event_log.warning("engine", cleaned, model=self.model.name)
                else:
                    event_log.info("engine", cleaned, model=self.model.name)
                if "model loaded" in low and not self.memory_summary_emitted:
                    self.memory_summary_emitted = True
                    line = self._memory_log_line()
                    if line:
                        event_log.info("engine", line, model=self.model.name)
        except Exception as e:
            logger.debug(f"stderr reader error: {e}")
