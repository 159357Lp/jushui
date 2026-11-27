"""模型卡「格式」列的标签来源。

回归点（2026-11-27 用户报）：``Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer`` 在格式列
显示成 **GGUF**。原因是格式列只认 ``metadata["format"]``，缺键时兜底成硬编码的
``"GGUF"`` —— 而 .ninfer 的 metadata 是从 NInfer 容器头解析出来的（architecture /
context_length / ftype / container …），根本没有 format 键。

.ninfer 是 NInfer 自己的容器（文件头 magic ``NINFER\\0`` + uint64 长度 + JSON），
不是 GGUF；router 那边早就按扩展名认它了，GUI 这里是唯一漏判的地方。
"""

import pytest

from lmloader.gui.i18n import tr
from lmloader.gui.pages.models_card import model_format_text


def _ninfer_record() -> dict:
    """DB 里那条 .ninfer 记录的 metadata 形状（键名照抄，未删任何一个）。"""
    return {
        "id": 94,
        "name": "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
        "path": "D:/models/bonsai2.5 pq1/ninfer/Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
        "architecture": "qwen35",
        "quantization": "PTQ1_0",
        "parameters": "27B",
        "metadata": {
            "architecture": "qwen35",
            "quantization": "PTQ1_0",
            "parameters": "27B",
            "context_length": 262144,
            "embedding_length": 5120,
            "vocab_size": 248320,
            "n_params": 28452676336,
            "engine": "ninfer",
            "ftype": "bf16+fp32+gguf_ptq1_0+gguf_q4_0",
            "container": "ninfer-v3",
        },
    }


def test_ninfer_model_is_not_labelled_gguf():
    """用户报的那个 case：.ninfer 不能显示 GGUF。"""
    assert model_format_text(_ninfer_record()) == "NInfer"


@pytest.mark.parametrize("filename,expected", [
    ("model.gguf", "GGUF"),
    ("model.ggml", "GGML"),
    ("model.ninfer", "NInfer"),
    ("model.safetensors", "Safetensors"),
    ("model.onnx", "ONNX"),
])
def test_format_falls_back_to_extension(filename, expected):
    model = {"name": filename, "path": f"D:/models/{filename}", "metadata": {}}
    assert model_format_text(model) == expected


def test_metadata_format_wins_over_extension():
    """metadata 里有 format 就用它（HF 目录没有扩展名，只能靠 metadata）。"""
    model = {
        "name": "some-hf-model",
        "path": "D:/models/some-hf-model",
        "metadata": {"format": "HF"},
    }
    assert model_format_text(model) == "HF"


def test_ollama_backend_label():
    model = {"name": "llama3:8b", "path": "", "backend": "ollama", "metadata": {}}
    assert model_format_text(model) == "Ollama"


def test_decision_model_label():
    model = {"name": "router.gguf", "path": "D:/m/router.gguf",
             "is_decision_model": True, "metadata": {}}
    assert model_format_text(model) == tr("models.fmt_decision")


def test_unknown_extension_keeps_legacy_gguf_fallback():
    """完全认不出的路径仍回退 GGUF —— 老行为不能因为这次修复而变。"""
    model = {"name": "blob", "path": "", "metadata": {}}
    assert model_format_text(model) == "GGUF"
