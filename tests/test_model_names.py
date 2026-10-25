"""Tests for unified model name resolution."""

import pytest
from lmloader.infra.model_names import normalize_spec, spec_to_repo_tag, spec_to_registration_name


def test_normalize_spec_with_tag():
    assert normalize_spec("Qwen/Qwen3-4B-GGUF:Q4_K_M") == "Qwen/Qwen3-4B-GGUF:Q4_K_M"


def test_normalize_spec_without_tag():
    assert normalize_spec("Qwen/Qwen3-4B-GGUF") == "Qwen/Qwen3-4B-GGUF:latest"


def test_normalize_spec_filename():
    assert normalize_spec("model.gguf") == "model.gguf"


def test_spec_to_repo_tag_with_tag():
    repo, tag = spec_to_repo_tag("Qwen/Qwen3-4B-GGUF:Q4_K_M")
    assert repo == "Qwen/Qwen3-4B-GGUF"
    assert tag == "Q4_K_M"


def test_spec_to_repo_tag_without_tag():
    repo, tag = spec_to_repo_tag("Qwen/Qwen3-4B-GGUF")
    assert repo == "Qwen/Qwen3-4B-GGUF"
    assert tag == "latest"


def test_spec_to_registration_name_with_spec():
    name = spec_to_registration_name("Qwen/Qwen3-4B-GGUF:Q4_K_M", "some-file.gguf")
    assert name == "Qwen/Qwen3-4B-GGUF:Q4_K_M"


def test_spec_to_registration_name_with_filename():
    name = spec_to_registration_name("model.gguf", "model.gguf")
    assert name == "model.gguf"


# ------------------------------------------------- client-name leniency (DB stubbed)
import asyncio
import types


def _rec(name, path):
    return types.SimpleNamespace(name=name, path=path)


def _patch_db(monkeypatch, records):
    by_name = {r.name: r for r in records}

    async def get_by_name(n):
        return by_name.get(n)

    async def list_models():
        return list(records)

    from lmloader.infra import model_names
    monkeypatch.setattr(model_names.db, "get_model_by_name", get_by_name)
    monkeypatch.setattr(model_names.db, "list_models", list_models)
    return model_names


@pytest.mark.parametrize("probe", [
    "qwen3-8b",
    "qwen3-8b.gguf",
    "QWEN3-8B.GGUF",
    "qwen3-8b:latest",
])
def test_resolve_accepts_client_spellings(monkeypatch, probe):
    """Clients omit .gguf / use lowercase / append :latest — all must resolve."""
    rec = _rec("qwen3-8b.gguf", "D:/models/qwen3-8b.gguf")
    mod = _patch_db(monkeypatch, [rec])
    assert asyncio.run(mod.resolve_model(probe)) is rec


def test_resolve_rejects_unknown_and_ambiguous(monkeypatch):
    a = _rec("qwen3-8b-instruct.gguf", "D:/m/qwen3-8b-instruct.gguf")
    b = _rec("qwen3-8b-coder.gguf", "D:/m/qwen3-8b-coder.gguf")
    mod = _patch_db(monkeypatch, [a, b])
    assert asyncio.run(mod.resolve_model("definitely-not-a-model")) is None
    # 前缀同时命中两个模型时宁可 404，也不猜
    assert asyncio.run(mod.resolve_model("qwen3-8b")) is None


def test_resolve_unique_prefix_is_accepted(monkeypatch):
    rec = _rec("qwen38-9b-distill-heretic_nvfp4_q4_k_m.gguf",
               "D:/m/qwen38-9b-distill-heretic_nvfp4_q4_k_m.gguf")
    mod = _patch_db(monkeypatch, [rec])
    assert asyncio.run(mod.resolve_model("qwen38-9b-distill-heretic")) is rec
