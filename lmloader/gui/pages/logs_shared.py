"""端点表与级别/来源配色，日志页三个模块共用。

从 pages/logs.py 拆出。`_primary_path` / `_endpoints_for` 由
tests/test_pinned_decision_model.py 按模块属性取用，façade 原样 re-export，
旧 import 路径不变。配色助手两边都要用（服务面板的模型行、事件流的每一行），
单独成模块是为了避免两个 mixin 互相 import 出环。
"""

from lmloader.gui.i18n import tr
from lmloader.gui.styles import c


def _level_style(level: str) -> tuple[str, str]:
    styles = {
        "info": (c("accent"), tr("logs.level_info")),
        "warning": (c("warn"), tr("logs.level_warning")),
        "error": (c("red"), tr("logs.level_error")),
    }
    return styles.get(level, (c("accent"), tr("logs.level_info")))


def _source_color(source: str) -> str:
    # Terminal-style ANSI hues per log source, adapted to the panel background.
    dark = c("log_bg").lower() != "#ffffff"
    palette = {
        "http": ("#79c0ff", "#0969da"),       # blue  — inbound API traffic
        "engine": ("#56d364", "#1a7f37"),     # green — llama-server output
        "server": ("#d2a8ff", "#8250df"),     # purple — startup banner
        "lifecycle": ("#e3b341", "#9a6700"),  # amber — load/unload events
        "timing": ("#2dd4bf", "#0f766e"),     # teal — tg t/s, MTP acceptance
    }
    pair = palette.get(source)
    if not pair:
        return c("muted")
    return pair[0] if dark else pair[1]

_CHAT_ENDPOINTS = [
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/embeddings"),
    ("POST", "/v1/responses"),
]
# A decision model answers nothing on the chat endpoints: 掬水 refuses them with
# a 400 on purpose (sampling it as chat yields letter soup, not an error). So it
# gets its own one-line list instead of five URLs that cannot work.
_DECISION_ENDPOINTS = [
    ("POST", "/v1/systemone"),
]


def _endpoints_for(item: dict) -> list[tuple[str, str]]:
    return _DECISION_ENDPOINTS if item.get("is_decision_model") else _CHAT_ENDPOINTS


def _primary_path(item: dict) -> str:
    """The one endpoint you would actually POST to for this model."""
    return "/v1/systemone" if item.get("is_decision_model") else "/v1/chat/completions"


def _fmt_gb(size_bytes: float) -> str:
    if not size_bytes:
        return "-"
    return f"{size_bytes / (1024**3):.2f} GB"
