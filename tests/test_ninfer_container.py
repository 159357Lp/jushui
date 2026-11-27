"""``.ninfer`` 容器头的解析与扫描登记。

回归点（2026-11-27）：``.ninfer`` 是 NInfer 自己的容器（文件头 magic
``NINFER\\0``），不是 GGUF。但

* 模型卡的「格式」列只认 ``metadata["format"]``，缺键时硬编码回退 "GGUF"
  —— NInfer 模型因此被标成 GGUF（用户报的假标签）；
* 扫描器 / 「添加模型」的扩展名白名单里没有 ``.ninfer``
  —— GUI 直接拒绝："不支持的模型文件类型：.ninfer"。

这两条都是"把 .ninfer 当 GGUF 处理"的遗留，容器头解析器一次修掉。
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import struct
from pathlib import Path

import pytest

from lmloader.infra.ninfer_container import (
    HEADER_PREFIX_BYTES,
    NINFER_MAGIC,
    parse_ninfer,
)

# lmloader.infra 的惰性导出把单例对象命名为 scanner，和子模块同名，
# `from lmloader.infra import scanner` 拿到的是那个实例而不是模块。
sc = importlib.import_module("lmloader.infra.scanner")

REAL_NINFER = Path(__file__).resolve().parents[1] / (
    "models/bonsai2.5 pq1/ninfer/Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
)


def _write_ninfer(path: Path, header: dict, version: int = 3) -> Path:
    """按 .ninfer 的真实头部布局造一个最小容器（权重部分可以为空）。"""
    blob = json.dumps(header).encode("utf-8")
    head = (
        NINFER_MAGIC
        + bytes([version])
        + struct.pack("<I", len(blob))
        + b"\x00" * 4
        + b"\x11" * 16
    )
    assert len(head) == HEADER_PREFIX_BYTES
    path.write_bytes(head + blob + b"\x00" * 16)
    return path


SAMPLE_HEADER = {
    "components": {
        "text": {
            "config": {
                "architectures": ["Qwen3_5ForCausalLM"],
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "vocab_size": 248320,
                "num_hidden_layers": 64,
                "max_position_embeddings": 262144,
            }
        },
        "mtp": {"config": {"architectures": ["Qwen3_5MTP"]}, "target": "text"},
    },
    "provenance": {"converter": "ninfer-v3", "recipe": "bonsai2_27b_ternary"},
    "objects": [],
}


# ----------------------------------------------------------------- 解析器

def test_parses_architecture_context_and_mtp(tmp_path):
    path = _write_ninfer(tmp_path / "m.ninfer", SAMPLE_HEADER)
    meta = parse_ninfer(path)
    assert meta is not None
    assert meta["format"] == "NInfer"
    assert meta["architecture"] == "qwen35"
    assert meta["context_length"] == 262144
    assert meta["embedding_length"] == 5120
    assert meta["vocab_size"] == 248320
    assert meta["num_hidden_layers"] == 64
    assert meta["container"] == "ninfer-v3"
    # 自带 MTP 头 —— NInfer 上 MTP 投机解码能生效的前提
    assert meta["has_mtp"] is True


def test_unknown_architecture_falls_back_to_lowercase_name(tmp_path):
    header = json.loads(json.dumps(SAMPLE_HEADER))
    header["components"]["text"]["config"]["architectures"] = ["SomethingElseForCausalLM"]
    path = _write_ninfer(tmp_path / "m.ninfer", header)
    meta = parse_ninfer(path)
    assert meta["architecture"] == "somethingelse"


def test_not_a_ninfer_file_returns_none(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + b"\x00" * 64)
    assert parse_ninfer(path) is None


def test_truncated_header_returns_none(tmp_path):
    path = tmp_path / "m.ninfer"
    path.write_bytes(NINFER_MAGIC + bytes([3]) + struct.pack("<I", 999) + b"\x00" * 8)
    assert parse_ninfer(path) is None


def test_broken_json_returns_none(tmp_path):
    path = tmp_path / "m.ninfer"
    blob = b"{not json"
    path.write_bytes(
        NINFER_MAGIC + bytes([3]) + struct.pack("<I", len(blob))
        + b"\x00" * 4 + b"\x11" * 16 + blob
    )
    assert parse_ninfer(path) is None


@pytest.mark.skipif(not REAL_NINFER.is_file(), reason="本机没有那个 6.2GB 的 .ninfer 模型")
def test_real_artifact_header():
    """对着真容器解析一次 —— 布局不能只靠造的文件自证。"""
    meta = parse_ninfer(REAL_NINFER)
    assert meta is not None
    assert meta["format"] == "NInfer"
    assert meta["architecture"] == "qwen35"
    assert meta["context_length"] == 262144
    assert meta["container"] == "ninfer-v3"
    assert meta["has_mtp"] is True


# ----------------------------------------------------------------- 扫描器

def test_ninfer_is_in_the_scan_whitelist():
    """.ninfer 以前不在白名单里 → GUI 的「添加模型」直接拒收。"""
    assert ".ninfer" in sc.OTHER_EXTS


def test_process_other_registers_ninfer_with_real_metadata(tmp_path, monkeypatch):
    path = _write_ninfer(tmp_path / "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer", SAMPLE_HEADER)

    added: list = []

    async def fake_get_model_by_name(name):
        return None

    async def fake_add_model(record):
        added.append(record)
        record.id = 1
        return record

    monkeypatch.setattr(sc.db, "get_model_by_name", fake_get_model_by_name)
    monkeypatch.setattr(sc.db, "add_model", fake_add_model)

    record = asyncio.run(sc.ModelScanner()._process_other(path, "ninfer"))
    assert record is not None
    assert record.metadata["format"] == "NInfer"
    assert record.architecture == "qwen35"
    assert record.quantization == "-"
    assert record.metadata["context_length"] == 262144
    assert len(added) == 1
