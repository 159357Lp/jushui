"""Configuration management."""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel


class EngineDefaultsConfig(BaseModel):
    n_gpu_layers: int = 999
    ctx_size: int = 65536
    cache_type_k: str = "q4_0"
    cache_type_v: str = "q4_0"
    flash_attn: bool = True
    parallel: int = 1
    threads: int = 8
    batch_size: int = 2048
    # -1 = 按模型结构自适应（dense 512 / MoE 1024）。实测依据与"为什么不能
    # 按显存浮动"见 engine/planner/ubatch.py 的模块注释。
    ubatch_size: int = -1
    # llama.cpp 的 prompt cache 上限（MiB），引擎默认 8192。整卡常驻的模型上，
    # 这个缓存会按对话分支累积 context checkpoint：2026-10-21 实测 6 条分支
    # 存到 4754 MiB（其中 9379 token 那条独占 2108 MiB），显存余 136MB、内存余
    # 1.7GB 两头一起缺页，解码从 51-70 t/s 塌到 2.4 t/s。1024 足够缓存一两条
    # 长提示，又不会让第 6 条分支把卡挤穿。-1 = 不传该参数，保持引擎默认。
    cache_ram_mb: int = 1024
    mtp_enabled: bool = True
    # Draft depth for MTP speculative decoding. Benchmarked on RTX 50-series
    # (Qwen3.5-9B NVFP4, official b11541): d1=148, d2=160, d3=162, d4=141 t/s;
    # ternary PQ2 Bonsai peaks at d1 (69 vs d2 68). 2 is the best universal
    # default — near the peak for deep-trained MTP models and within 2% on
    # shallow ones. Per-model overrides are saved in model_run_configs.
    spec_draft_max: int = 2
    # Reasoning/thinking control for hybrid reasoning models:
    # -1 = engine default (thinking on); 0 = fully disable thinking (launch arg
    # --reasoning off, emits NO reasoning_content); N>0 = cap thinking to N tokens.
    # Bonsai (Qwen3.5 hybrid) is fastest at 0: default-on thinking emits ~750
    # hidden thought chars before the answer, which the GUI shows as a blank
    # "thinking" pause and drags perceived speed from ~100 to ~68. (Note
    # --reasoning-budget 0 alone still leaks ~108 chars, so 0 maps to the harder
    # --reasoning off switch.) The ternary slot sets 0; primary leaves -1.
    reasoning_budget: int = -1
    host: str = "127.0.0.1"
    # Sampling defaults. llama-server's own fallbacks are repeat_penalty=1.0 and
    # dry_multiplier=0.0, i.e. NO repetition suppression at all — a model that
    # drifts into a loop keeps looping until max_tokens. These two values are the
    # standard anti-loop pair: 1.1 penalises tokens already present in the
    # window, 0.8 applies DRY (exponential decay over the last 64 tokens).
    # Both are conservative: measured on qwen35-9b-mtp-nvfp4 they leave normal
    # answers untouched while visibly shortening degenerate runs.
    repeat_penalty: float = 1.1
    dry_multiplier: float = 0.8


class NInferConfig(BaseModel):
    """NInfer 引擎的专属调参。

    NInfer 与 llama.cpp 是两套完全不同的引擎语义，所以不复用
    EngineDefaultsConfig 里那些 llama 专属字段（n_gpu_layers / ubatch_size /
    cache_ram_mb 对 NInfer 完全无效，NInfer 分支根本不读它们）。
    放在独立段里，也避免和 llama 侧的 spec_draft_max 混淆——两者是不同
    引擎的不同 MTP 实现。
    """

    # 投机解码后端。none / mtp / dflash / dflash2 / dspark / dspine。
    # NInfer 的 Bonsai 2.5 artifact 自带 MTP head，实测开 mtp 后 decode
    # 从 83~88 t/s 提到 141~147 t/s（+63%~77%）。
    spec: str = "mtp"
    # 每轮验证几个 draft。实测 d=3 最稳（极差 2.9%），d=4 中位略高但极差
    # 10.9%（偶发掉到 134），d=6 比不开 spec 还慢 25%。
    draft_tokens: int = 3
    # KV cache 存储格式。rk8v4 与 bf16 速度相同（88.1 vs 88.3 t/s），但同
    # 份空闲显存能开 268k tokens 而不是 120k —— 16 GB 卡上这是实打实的
    # 上下文容量。代价：KV 精度低于 bf16。
    kv_dtype: str = "rk8v4"
    # 显存预算里给 CUDA Graph 留的额度（MiB）。不给的话 KV sizing 只留
    # 24 MiB 而图需要 ~50 MiB，引擎会打 WARN 并降级。
    cuda_graph_allowance_mib: int = 256



class EngineSlotConfig(BaseModel):
    binary_path: str = ""
    defaults: EngineDefaultsConfig = EngineDefaultsConfig()
    # NInfer-only knobs. Kept out of `defaults` because they are meaningless
    # to llama.cpp (and vice versa) — see NInferConfig.
    ninfer: NInferConfig = NInferConfig()
    # Seconds to wait for a freshly launched engine to pass /health.
    # Lives on the SLOT (not on defaults) because that is where the settings
    # page reads and writes it — it used to live under defaults, where the UI
    # never touched it, so the value edited in the GUI never reached the engine.
    startup_timeout: int = 120
    # GitHub release source for one-click updates.
    #   kind="official" -> stock ggml-org/llama.cpp rolling b-releases
    #   kind="prism"    -> PrismML-Eng/llama.cpp ternary fork
    update_repo: str = ""
    update_kind: str = ""  # "official" | "prism", backfilled per slot on load
    # Sub-directory under engines/ this slot's builds are installed into
    # ("" means the bundled engines/ root, used by the PrismML ternary build).
    update_subdir: str = ""


class EnginesConfig(BaseModel):
    primary: EngineSlotConfig = EngineSlotConfig(
        update_repo="ggml-org/llama.cpp",
        update_kind="official",
        update_subdir="official",
    )
    ternary: EngineSlotConfig = EngineSlotConfig(
        update_repo="PrismML-Eng/llama.cpp",
        update_kind="prism",
        update_subdir="",
    )
    # Per-custom-engine settings, keyed by the engine's name (the same key
    # used in `custom_engines` in config.yaml). Custom engines are not part
    # of the fixed primary/ternary slots, so their tunables live here rather
    # than in `defaults` (which would apply llama semantics to them).
    custom: dict[str, EngineSlotConfig] = {}


class PortRangeConfig(BaseModel):
    start: int = 8100
    end: int = 8200


class DownloadConfig(BaseModel):
    hf_mirror: str = "https://hf-mirror.com"
    chunk_size: int = 10485760  # 10MB
    max_retries: int = 3
    timeout: int = 300


class RouterConfig(BaseModel):
    # Ollama's default OLLAMA_KEEP_ALIVE is 5 minutes; a request may override it
    # per call with keep_alive (0 = unload now, negative = no idle timeout).
    idle_unload_minutes: int = 5
    max_concurrent_models: int = 1
    auto_unload_on_switch: bool = True


class VllmConfig(BaseModel):
    # Fraction of total GPU memory vLLM is allowed to reserve at startup for
    # weights + KV cache. The upstream/Windows-fork default is 0.90–0.92, which
    # grabs nearly all VRAM on a laptop (the Windows desktop/display and any
    # co-resident engine are left with almost nothing). 0.85 keeps a safe
    # headroom margin; raise it (toward 0.9) on a dedicated serving box.
    gpu_memory_utilization: float = 0.85
    # Cap per-request context; None = use the model's built-in max.
    max_model_len: Optional[int] = None


class VramArbiterConfig(BaseModel):
    """ComfyUI ↔ LLM 显存仲裁（见 engine/vram_arbiter.py）。

    Ollama/llama-server 不会因为 ComfyUI 加载模型就自己卸载——这份配置决定
    掬水是否代为仲裁：ComfyUI 队列一忙就卸载空闲模型，任务结束后再拉回来。
    """

    enabled: bool = True
    comfyui_url: str = "http://127.0.0.1:8188"
    backend: str = "self"          # self = 掬水自己的引擎；ollama = 外部 ollama serve
    ollama_url: str = "http://127.0.0.1:11434"
    poll_interval: float = 1.5
    # 最近 N 秒内有活动（可能正在生成）的模型不卸载，避免打断请求。
    min_idle_seconds: float = 15.0
    unload_on_busy: bool = True
    restore_after_job: bool = True
    # ComfyUI 执行完仍缓存模型；不先 /free 就拉起 LLM 可能 OOM。
    free_comfyui_before_restore: bool = True
    free_settle_seconds: float = 2.0
    # 队列空后等这么久才算“任务结束”，避免批量任务之间的空隙被当成结束。
    idle_settle_seconds: float = 3.0
    restore_keep_alive: str = "5m"


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8900
    # Bearer token required on every /api, /v1 and /shutdown request.
    # Empty means auth is DISABLED — which is the right default for a
    # loopback-only desktop tool, and unsafe the moment `host` is anything
    # other than 127.0.0.1. Startup refuses that combination unless
    # allow_unauthenticated_network is explicitly set.
    api_token: str = ""
    # Escape hatch for users who deliberately want a tokenless LAN service.
    allow_unauthenticated_network: bool = False
    # Extra browser origins allowed to call the API. The bundled web UI is
    # same-origin, so this stays empty unless a separate frontend is used.
    cors_origins: list[str] = []


class DatabaseConfig(BaseModel):
    path: str = "./lmloader.db"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: Optional[str] = "./lmloader.log"


class AppConfig(BaseModel):
    model_dirs: list[str] = ["./models"]
    ollama_dir: str = ""
    proxy: str = ""
    engines: EnginesConfig = EnginesConfig()
    engine_scan_dirs: list[str] = []
    custom_engines: list[dict] = []
    # GGUF architecture -> custom engine name. Lets an architecture that
    # postdates the bundled builds (e.g. "flint") run on a newer binary
    # without moving every other model off its tuned primary.
    arch_engines: dict[str, str] = {}
    cuda_path: str = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4/bin"
    port_range: PortRangeConfig = PortRangeConfig()
    download: DownloadConfig = DownloadConfig()
    router: RouterConfig = RouterConfig()
    vllm: VllmConfig = VllmConfig()
    vram_arbiter: VramArbiterConfig = VramArbiterConfig()
    server: ServerConfig = ServerConfig()
    database: DatabaseConfig = DatabaseConfig()
    logging: LoggingConfig = LoggingConfig()


def load_config(config_path: Optional[str] = None) -> AppConfig:
    if config_path is None:
        config_path = "config.yaml"

    path = Path(config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        cfg = AppConfig(**(data or {}))
    else:
        cfg = AppConfig()

    # Backfill per-slot update sources on configs written before v0.2 dual
    # engine slots (pydantic only applies field defaults when the whole slot
    # is missing, not when individual sub-keys are absent).
    slot_defaults = {
        "primary": ("ggml-org/llama.cpp", "official", "official"),
        "ternary": ("PrismML-Eng/llama.cpp", "prism", ""),
    }
    for slot_name, (repo, kind, subdir) in slot_defaults.items():
        slot = getattr(cfg.engines, slot_name)
        if not slot.update_repo:
            slot.update_repo = repo
        if not slot.update_kind:
            slot.update_kind = kind
        if not slot.update_subdir:
            slot.update_subdir = subdir
    return cfg


class Settings:
    def __init__(self):
        self._config = load_config()

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def model_dirs(self) -> list[str]:
        return self._config.model_dirs

    @property
    def ollama_dir(self) -> str:
        return self._config.ollama_dir

    @property
    def proxy(self) -> str:
        return self._config.proxy

    @property
    def engines(self) -> EnginesConfig:
        return self._config.engines

    @property
    def cuda_path(self) -> str:
        return self._config.cuda_path

    @property
    def port_range(self) -> PortRangeConfig:
        return self._config.port_range

    @property
    def download(self) -> DownloadConfig:
        return self._config.download

    @property
    def router(self) -> RouterConfig:
        return self._config.router

    @property
    def vllm(self) -> VllmConfig:
        return self._config.vllm

    @property
    def vram_arbiter(self) -> VramArbiterConfig:
        return self._config.vram_arbiter

    @property
    def server(self) -> ServerConfig:
        return self._config.server

    @property
    def engine_scan_dirs(self) -> list[str]:
        """Extra directories a custom engine binary may live in."""
        return self._config.engine_scan_dirs

    @property
    def custom_engines(self) -> list[dict]:
        return self._config.custom_engines

    @property
    def arch_engines(self) -> dict[str, str]:
        return self._config.arch_engines

    @property
    def database(self) -> DatabaseConfig:
        return self._config.database

    @property
    def logging(self) -> LoggingConfig:
        return self._config.logging


settings = Settings()
