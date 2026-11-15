"""Strata engine plumbing — the Terminal entry script and a model's run config.

A Strata model is not launched from lmloader's own argument set: Strata's setup
writes a run config (``strata-<tag>.json``) that names the weights, the engine
component, quantisation and every context/sampling knob. The loader only starts
``strata.py serve --config <that file>``, so what it has to find is which JSON
belongs to this model.

Run configs live where Strata itself looks for them (strata_control.discovery):
an explicit ``STRATA_INSTALL_DIR`` (then it is the only place), the Terminal
bundle's own folder, the installs remembered in Strata's settings files, and the
desktop app's install folder (``<LOCALAPPDATA>\\Strata\\install``).
"""

import json
import os
from pathlib import Path


def _bundle_root(binary_path: str) -> Path:
    exe = Path(binary_path)
    return exe.parent.parent if exe.parent.name.lower() == "python" else exe.parent


def bundle_script(binary_path: str) -> Path:
    """``<root>/strata.py`` for a registered ``<root>/python/python.exe``.

    The bundle's ``strata.cmd`` is not usable as the registered binary: a batch
    file cannot be handed to CreateProcess directly, so the loader spawns the
    bundled interpreter and puts the script first in the argument list.
    """
    exe = Path(binary_path)
    if not exe.name.lower().startswith("python"):
        raise ValueError(
            f"Strata 引擎的二进制应指向终端包里的 python\\python.exe，"
            f"当前是 {binary_path}（cmd/bat 启动器无法直接创建为进程）。"
        )
    root = _bundle_root(binary_path)
    script = root / "strata.py"
    if not script.is_file():
        raise ValueError(
            f"{root} 下没有 strata.py：{binary_path} 不像 Strata 终端包的 python\\python.exe。"
        )
    return script


def _remembered_install_dirs() -> list[Path]:
    """Folders Strata itself remembers: settings.json "installs" and the app's settings."""
    files: list[Path] = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        files.append(Path(appdata) / "Strata" / "settings.json")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        files.append(Path(local) / "Strata" / "app-settings.json")
    found: list[Path] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        for raw in (data.get("installs") or [])[:20]:
            if isinstance(raw, str) and raw:
                found.append(Path(raw).expanduser())
    return found


def places(binary_path: str) -> list[Path]:
    """Existing folders that may hold run configs, in Strata's own order."""
    explicit = os.environ.get("STRATA_INSTALL_DIR")
    if explicit:
        return [Path(explicit)]
    candidates = [_bundle_root(binary_path)]
    candidates += _remembered_install_dirs()
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Strata" / "install")
    out: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        try:
            key = os.path.normcase(str(path.resolve()))
        except OSError:
            key = os.path.normcase(str(path))
        if key in seen or not path.is_dir():
            continue
        seen.add(key)
        out.append(path)
    return out


def _is_config(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("strata-")
        and name.endswith(".json")
        and not name.endswith(".shared-settings.json")
        and len(name) > len("strata-.json")
    )


def _names_model(arg, base: Path, want: str) -> bool:
    if not isinstance(arg, str) or not arg.lower().endswith(".gguf"):
        return False
    path = Path(arg)
    if not path.is_absolute():
        path = base / path
    try:
        path = path.resolve()
    except OSError:
        pass
    return os.path.normcase(str(path)) == want


def run_config_for(model_path: str, binary_path: str) -> Path:
    """The one ``strata-*.json`` whose args name this GGUF.

    Missing and ambiguous both refuse: nothing in the loader can tell a wrong
    context/KV tier from a right one, and the wrong pick only shows up as an
    OOM minutes into loading. Errors are Chinese because they surface in the GUI.
    """
    resolved = Path(model_path)
    try:
        resolved = resolved.resolve()
    except OSError:
        pass
    want = os.path.normcase(str(resolved))
    found: list[Path] = []
    seen: set[str] = set()
    for place in places(binary_path):
        try:
            configs = sorted(place.glob("strata-*.json"))
        except OSError:
            continue
        for config in configs:
            if not _is_config(config):
                continue
            try:
                data = json.loads(config.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            args = data.get("args")
            if not isinstance(args, list):
                continue
            base = Path(str(data.get("cwd") or place))
            if not base.is_absolute():
                base = place / base
            if not any(_names_model(arg, base, want) for arg in args):
                continue
            try:
                key = os.path.normcase(str(config.resolve()))
            except OSError:
                key = os.path.normcase(str(config))
            if key not in seen:
                seen.add(key)
                found.append(config)
    if not found:
        where = "、".join(str(p) for p in places(binary_path)) or "（没有可用的 Strata 安装目录）"
        raise ValueError(
            f"没有找到模型 {model_path} 的 Strata 运行配置：在 {where} 下没有 args "
            f"指向它的 strata-*.json。请先在 Strata 里为这只模型跑一次 setup。"
        )
    if len(found) > 1:
        listing = "、".join(str(p) for p in found)
        raise ValueError(
            f"模型 {model_path} 对应 {len(found)} 份 Strata 运行配置：{listing}。"
            f"加载器不替你挑档位，请只保留一份（或在 Strata 里删掉旧的）。"
        )
    return found[0]
