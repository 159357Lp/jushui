"""Strata 接入：钉选 kind、运行配置定位、启动参数、健康判据、管道排空。

Strata 与 llama 的接缝是三处不同的东西，这里逐条钉住：

* 架构钉选必须把**真实的** kind 交出去（以前写死 "llama"，Strata 会拿到
  llama 的参数装配，启动即失败）；反向对照：没钉的 GGUF 仍走 primary/llama，
  strata 也绝不能靠格式或二进制名自动接管普通 GGUF；
* 模型档位（ctx/KV/MTP/采样）全在 Strata 自己的 ``strata-<tag>.json`` 里，
  加载器只负责找到**唯一**那份：缺失与二义都拒绝，不猜档位；
* Strata 的 /health 永远 200，就绪只在 JSON 里——只认 ``service=="strata"``
  且 ``loaded is True``；
* 引擎协议在 stderr，但 stdout 不排空同样能把子进程卡死。
"""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmloader.config import settings
from lmloader.engine.kinds import ENGINE_KINDS, kinds_for_format
from lmloader.engine.lifecycle_instance import ModelInstance
from lmloader.engine.proc_launch import ProcessLaunchMixin
from lmloader.engine.router import LaunchConfig, EngineRouter
from lmloader.infra.database import ModelRecord

router_mod = importlib.import_module("lmloader.engine.router")
proc_mod = importlib.import_module("lmloader.engine.proc_launch")
strata_mod = importlib.import_module("lmloader.engine.strata")


# ----------------------------------------------------------------------------- fixtures & helpers

@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Isolate every folder Strata discovery reads from the host's real installs."""
    monkeypatch.delenv("STRATA_INSTALL_DIR", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    return tmp_path


@pytest.fixture()
def bundle(tmp_path):
    """A Terminal bundle layout: <root>/python/python.exe + <root>/strata.py."""
    root = tmp_path / "Strata-terminal"
    (root / "python").mkdir(parents=True)
    (root / "python" / "python.exe").write_bytes(b"MZ")
    (root / "strata.py").write_text("print('stub')\n", encoding="utf-8")
    return root


def _record(arch: str = "qwen4exp", path: str = "F:/models/strata-test.gguf") -> ModelRecord:
    return ModelRecord(
        id=1, name=f"{arch}-test.gguf", path=path,
        size=1, architecture=arch, quantization="FP8", parameters="35B",
        metadata={"context_length": 32768, "block_count": 48},
    )


def _write_config(root: Path, tag: str, args: list, **extra) -> Path:
    cfg = {
        "exe": "component:strata-engine",
        "args": args,
        "cwd": str(root),
        "model_name": f"qwen4exp-{tag}",
        "log": str(root / f"strata-{tag}.log"),
        "lib_dirs": [],
        "port": 8080,
        "backend": "cuda",
        **extra,
    }
    path = root / f"strata-{tag}.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _pin_to(monkeypatch, name: str, binary_path):
    """arch_engines: qwen4exp -> `name`, and make the lookup hit a strata engine."""
    monkeypatch.setattr(settings._config, "arch_engines", {"qwen4exp": name})
    monkeypatch.setattr(
        router_mod, "find_engine_by_name",
        lambda n, discovered=None: (
            {"name": n, "kind": "strata", "binary_path": str(binary_path)}
            if n == name else None
        ),
    )


# ----------------------------------------------------------------------------- kind & routing

def test_strata_kind_is_explicit_only():
    spec = ENGINE_KINDS["strata"]
    assert spec["binary_names"] == [], "strata 不许靠扫描目录的二进制名自动出现"
    assert spec["formats"] == [], "strata 不许认领 .gguf，否则会抢走所有普通 GGUF"
    assert spec["args_template"] is None
    # 反向对照：GGUF 的格式归属没有变，仍是 llama。
    assert "strata" not in kinds_for_format(".gguf")
    assert "llama" in kinds_for_format(".gguf")


def test_arch_pin_reports_the_real_kind(monkeypatch):
    _pin_to(monkeypatch, "strata-terminal", "X:/bundle/python/python.exe")
    slot, kind = EngineRouter().resolve_engine(_record("qwen4exp"))
    assert (slot, kind) == ("strata-terminal", "strata"), (
        "钉选处又把 kind 写死成 llama 了：Strata 会拿到 llama 的参数装配")


def test_unpinned_gguf_still_routes_to_llama(monkeypatch):
    # 反向对照：同样的 qwen4exp 架构，没有钉选时必须原地不动。
    monkeypatch.setattr(settings._config, "arch_engines", {})
    slot, kind = EngineRouter().resolve_engine(_record("qwen4exp"))
    assert (slot, kind) == ("primary", "llama")


# ----------------------------------------------------------------------------- run config discovery

def test_run_config_is_found_by_the_gguf_in_its_args(isolated_env, monkeypatch):
    root = isolated_env
    gguf = _record().path
    cfg = _write_config(root, "qwen4exp-test", ["--native", gguf, "--max-context", "32768"])
    # 同一目录里另一只模型的配置不许造成二义。
    _write_config(root, "other", ["--native", "F:/models/other.gguf"])
    assert strata_mod.run_config_for(gguf, str(root / "python" / "python.exe")) == cfg


def test_run_config_matches_a_relative_arg_via_cwd(isolated_env):
    data = isolated_env / "data"
    (data / "models").mkdir(parents=True)
    gguf = data / "models" / "qwen4exp.gguf"
    cfg = _write_config(isolated_env, "qwen4exp", ["--native", "models/qwen4exp.gguf"],
                        cwd=str(data))
    assert strata_mod.run_config_for(str(gguf), str(isolated_env / "python" / "python.exe")) == cfg


def test_missing_run_config_refuses(isolated_env):
    with pytest.raises(ValueError) as err:
        strata_mod.run_config_for("F:/models/none.gguf", str(isolated_env / "python" / "python.exe"))
    assert "没有找到模型" in str(err.value)
    assert "strata-*.json" in str(err.value)


def test_ambiguous_run_config_refuses(isolated_env):
    gguf = "F:/models/same.gguf"
    a = _write_config(isolated_env, "a", ["--native", gguf])
    b = _write_config(isolated_env, "b", ["--native", gguf])
    with pytest.raises(ValueError) as err:
        strata_mod.run_config_for(gguf, str(isolated_env / "python" / "python.exe"))
    assert "2 份 Strata 运行配置" in str(err.value)
    assert str(a) in str(err.value) and str(b) in str(err.value)
    assert "不替你挑档位" in str(err.value)


def test_strata_install_dir_is_exclusive(isolated_env, monkeypatch):
    # STRATA_INSTALL_DIR 指向哪里，就只看哪里——与 Strata 自己的 discovery 一致。
    install = isolated_env / "install"
    install.mkdir()
    gguf = "F:/models/explicit.gguf"
    cfg = _write_config(install, "explicit", ["--native", gguf])
    _write_config(isolated_env, "here", ["--native", gguf])   # 干扰项：bundle 根下
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(install))
    assert strata_mod.run_config_for(gguf, str(isolated_env / "python" / "python.exe")) == cfg


def test_bundle_script_needs_the_terminal_layout(isolated_env):
    root = isolated_env / "terminal"
    (root / "python").mkdir(parents=True)
    (root / "strata.py").write_text("", encoding="utf-8")
    assert strata_mod.bundle_script(str(root / "python" / "python.exe")) == root / "strata.py"
    with pytest.raises(ValueError) as err:
        strata_mod.bundle_script(str(root / "bin" / "strata.cmd"))
    # 拒绝理由必须说清"启动器不能直接起进程"，而不是落到另一条"找不到 strata.py"上。
    # 不能只查 "cmd"：错误里带着 binary_path，路径自己就含 strata.cmd。
    assert "无法直接创建为进程" in str(err.value)


# ----------------------------------------------------------------------------- launch args

def test_launch_args_point_at_script_and_unique_config(isolated_env, bundle, monkeypatch):
    gguf = str(isolated_env / "models" / "qwen4exp.gguf")
    record = _record("qwen4exp", path=gguf)
    cfg = _write_config(bundle, "qwen4exp-test", ["--native", gguf, "--max-context", "32768"])
    _pin_to(monkeypatch, "strata-terminal", bundle / "python" / "python.exe")

    lc = router_mod.EngineRouter().build_launch_config(record, 8123)

    assert lc.kind == "strata"
    assert lc.host == "127.0.0.1"
    assert lc.engine_slot == "strata-terminal"
    assert lc.args == [
        str(bundle / "strata.py"), "serve",
        "--config", str(cfg),
        "--host", "127.0.0.1",
        "--port", "8123",
        "--quiet",
    ]
    cmd = lc.to_command(str(bundle / "python" / "python.exe"))
    assert cmd[0] == str(bundle / "python" / "python.exe")
    assert cmd[1] == str(bundle / "strata.py")


# ----------------------------------------------------------------------------- health

class _Resp:
    def __init__(self, body, status=200):
        self.status_code = status
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


def _health(monkeypatch, kind: str, body, timeout: float = 1.05) -> bool:
    # 1.05: _wait_for_health 把它 int() 成秒，低于 1 的预算会直接判超时、一次都不探。
    class _Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url):
            return _Resp(body)

    monkeypatch.setattr(proc_mod.httpx, "AsyncClient", lambda **kw: _Client())
    monkeypatch.setattr(
        proc_mod, "settings",
        SimpleNamespace(engines=SimpleNamespace(strata=SimpleNamespace(startup_timeout=timeout))),
    )
    lc = LaunchConfig(model_path="X:/m.gguf", port=9911, args=[],
                      engine_slot="strata", kind=kind)
    instance = SimpleNamespace(launch_config=lc, process=SimpleNamespace(returncode=None),
                               base_url="http://127.0.0.1:9911")
    return asyncio.run(ProcessLaunchMixin()._wait_for_health(instance))


def test_strata_health_needs_loaded_true(monkeypatch):
    assert _health(monkeypatch, "strata", {
        "status": "ok", "service": "strata", "loaded": True}) is True
    # 200 但模型还在加载：不许宣布已加载。
    assert _health(monkeypatch, "strata", {
        "status": "ok", "service": "strata", "loaded": False}) is False


def test_strata_health_rejects_a_foreign_200(monkeypatch):
    # 端口被别的服务占了、或健康页不是 Strata 的形状：都不算就绪。
    assert _health(monkeypatch, "strata", {"status": "ok"}) is False
    assert _health(monkeypatch, "strata", None) is False


def test_llama_health_still_accepts_any_200(monkeypatch):
    # 反向对照：这次收紧只针对 strata，llama/vllm/d3 的行为不许变。
    assert _health(monkeypatch, "llama", {"status": "ok"}) is True
    assert _health(monkeypatch, "vllm", None) is True


# ----------------------------------------------------------------------------- pipes & env

def test_start_reader_drains_stdout_and_stderr():
    async def scenario():
        stdout = asyncio.StreamReader()
        stdout.feed_data("loading the model\nREADY 32768\n".encode())
        stdout.feed_eof()
        stderr = asyncio.StreamReader()
        stderr.feed_data(b"warning: tight RAM\n")
        stderr.feed_eof()
        proc = SimpleNamespace(returncode=None, stdout=stdout, stderr=stderr)
        lc = LaunchConfig(model_path="X:/m.gguf", port=9912, args=[],
                          engine_slot="strata", kind="strata")
        instance = ModelInstance(_record(), proc, lc)
        instance.start_stderr_reader()
        assert instance._stdout_task is not None, "stdout 没人排空：子进程写满管道就卡死"
        await asyncio.wait_for(
            asyncio.gather(instance._stdout_task, instance._stderr_task), timeout=3)
        return instance

    instance = asyncio.run(scenario())
    assert list(instance._stdout_raw) == ["loading the model", "READY 32768"]


def test_strata_env_scrubs_the_host_python(monkeypatch):
    monkeypatch.setenv("PYTHONHOME", "C:/other-python")
    monkeypatch.setenv("PYTHONPATH", "C:/other-python/Lib")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONNOUSERSITE", "0")
    monkeypatch.setattr(proc_mod, "settings", SimpleNamespace(cuda_path=None))
    mixin = ProcessLaunchMixin()

    strata = mixin._build_env(LaunchConfig(
        model_path="X:/m.gguf", port=1, args=[], engine_slot="strata", kind="strata"))
    assert strata["PYTHONUTF8"] == "1"
    assert strata["PYTHONNOUSERSITE"] == "1"
    assert "PYTHONHOME" not in strata and "PYTHONPATH" not in strata

    # 反向对照：llama 启动的环境保持原样（继承的 PYTHONHOME 不动）。
    llama = mixin._build_env(LaunchConfig(
        model_path="X:/m.gguf", port=1, args=[], engine_slot="primary", kind="llama"))
    assert llama.get("PYTHONHOME") == "C:/other-python"
