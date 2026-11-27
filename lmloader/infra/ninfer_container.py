"""NInfer ``.ninfer`` 容器头解析。

``.ninfer`` **不是** GGUF —— 它是 NInfer 自己的容器。文件头长这样：

    offset 0   magic      b"NINFER\\x00"      (6 bytes)
    offset 6   version    u8                  (= 3, ninfer-v3)
    offset 7   reserved   u8 + u16            (= 0)
    offset 8   header_len u32 little-endian   (= JSON header 的字节数)
    offset 12  digest     16 bytes            (payload 的 sha256 前 16 字节)
    offset 28  padding    4 bytes
    offset 32  header     JSON, header_len 字节

JSON header 里是 ``{"components": {"text": {"config": {...}}, "vision": {...},
"mtp": {...}}, "objects": [...], "bindings": {...}, "provenance": {...}}``，
其中 ``components.text.config`` 是一份 HuggingFace 风格的 config。

只读这 32 字节头 + header_len 字节 JSON，**不碰后面的 GB 级权重**。

量化标签容器头里没有（权重是逐专家混合低比特，引擎自决），所以这里不猜，
``quantization`` 留空。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

NINFER_MAGIC = b"NINFER\x00"
NINFER_VERSION = 3
# magic(8, 含 version 字节) + header_len(4) + pad(4) + digest(16)
HEADER_PREFIX_BYTES = 32

# HF 的类名 → 本项目用的 architecture id（与 GGUF 的 general.architecture 对齐，
# 这样同一模型的两个容器在 GUI 上显示同一个架构名）。
_ARCH_ALIASES = {
    "qwen3_5forcausallm": "qwen35",
    "qwen3_5mtp": "qwen35",
    "qwen3nextforcausallm": "qwen3next",
    "gemma3forcausallm": "gemma3",
}


def _arch_id(architectures: list) -> str:
    """HF architectures 列表 → 项目 arch id；认不出就小写原样返回。"""
    if not architectures:
        return ""
    first = str(architectures[0]).strip().lower()
    if first in _ARCH_ALIASES:
        return _ARCH_ALIASES[first]
    for suffix in ("forcausallm", "forconditionalgeneration",
                   "forsequenceclassification", "formaskedlm"):
        if first.endswith(suffix) and len(first) > len(suffix):
            trimmed = first[: -len(suffix)]
            return _ARCH_ALIASES.get(trimmed, trimmed)
    return first


def parse_ninfer(path: str | Path) -> dict | None:
    """读 .ninfer 容器头，返回 metadata dict；不是 .ninfer 或头坏了返回 None。"""
    try:
        with open(path, "rb") as fh:
            head = fh.read(HEADER_PREFIX_BYTES)
            if len(head) < HEADER_PREFIX_BYTES or not head.startswith(NINFER_MAGIC):
                return None
            header_len = struct.unpack("<I", head[8:12])[0]
            # 一个 372 KB 的 JSON 头；给个上限，别让坏文件把内存吃光。
            if not (0 < header_len <= 8 * 1024 * 1024):
                return None
            raw = fh.read(header_len)
            if len(raw) < header_len:
                return None
            doc = json.loads(raw)
    except (OSError, ValueError, struct.error):
        return None

    if not isinstance(doc, dict):
        return None

    components = doc.get("components")
    components = components if isinstance(components, dict) else {}
    text = components.get("text")
    text = text if isinstance(text, dict) else {}
    cfg = text.get("config")
    cfg = cfg if isinstance(cfg, dict) else {}

    provenance = doc.get("provenance")
    provenance = provenance if isinstance(provenance, dict) else {}

    architectures = cfg.get("architectures")
    if not isinstance(architectures, list):
        architectures = []

    meta: dict = {
        "format": "NInfer",
        "container": str(provenance.get("converter") or ""),
        "architectures": [str(a) for a in architectures],
        "architecture": _arch_id(architectures),
        "context_length": int(cfg.get("max_position_embeddings") or 0),
        "embedding_length": int(cfg.get("hidden_size") or 0),
        "vocab_size": int(cfg.get("vocab_size") or 0),
        "num_hidden_layers": int(cfg.get("num_hidden_layers") or 0),
        # 自带 MTP 头 —— 这是 NInfer 上 MTP 投机解码能生效的前提。
        "has_mtp": "mtp" in components,
    }
    if provenance.get("recipe"):
        meta["recipe"] = str(provenance["recipe"])
    return meta


def ninfer_architecture(path: str | Path) -> str:
    """只要架构 id（解析失败时返回空串）。"""
    meta = parse_ninfer(path)
    return (meta or {}).get("architecture", "")
