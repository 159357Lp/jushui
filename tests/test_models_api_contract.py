"""The load/unload endpoints take the model name in DIFFERENT places.

Hit while writing probe_models_poll_live.py: `load` wants a JSON body,
`unload` wants a query parameter, and mixing them up returns a 422 whose
detail ("loc": ["query", "model_name"]) points at the real cause only if you
read it carefully. A probe that fails to clean up after itself then leaves an
engine running — the exact failure the user reported twice.

The probe itself is local-only (``.gitignore`` excludes ``probe_*.py``), so the
call-style judgment below is pinned on ``LMLoaderAPI``, the caller that ships.

These tests read the real route signatures rather than calling the app, so they
stay fast and need no server.
"""

import ast
import inspect
import pathlib

import pytest

ROUTES = pathlib.Path(__file__).resolve().parent.parent / "lmloader" / "api" / "routes" / "models.py"


def _func(name):
    tree = ast.parse(ROUTES.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {ROUTES.name}")


def test_load_takes_a_pydantic_body():
    """load(request: LoadModelRequest) -> model_name comes from the JSON body."""
    node = _func("load_model")
    args = [a.arg for a in node.args.args]
    assert args == ["request"], (
        "load must take a single Pydantic body; if this changes, the probe and "
        "any external client posting to /api/models/load must change with it"
    )


def test_unload_takes_a_query_param():
    """unload(model_name: str) -> a bare str param is a QUERY param in FastAPI.

    This is the asymmetry that caused a 422: sending model_name as JSON to
    unload fails, because FastAPI looks for it in the query string.
    """
    node = _func("unload_model")
    args = node.args.args
    assert len(args) == 1 and args[0].arg == "model_name"
    assert args[0].annotation is None or getattr(args[0].annotation, "id", "") == "str", (
        "unload's parameter must stay a plain str (=> query param). Annotating it "
        "with a BaseModel would silently move it to the request body and break "
        "every existing caller."
    )
    # A body model would show up as the annotation being a ClassDef, not Name.
    assert not isinstance(args[0].annotation, ast.ClassDef), (
        "a ClassDef annotation means unload switched to a request body — that "
        "changes the HTTP contract"
    )


def test_unload_has_no_pydantic_body_param():
    node = _func("unload_model")
    assert node.args.kwonlyargs == []
    assert node.args.vararg is None
    assert node.args.kwarg is None


def test_the_two_endpoints_disagree_on_placement():
    """Explicit statement of the trap, so deleting it looks deliberate."""
    load_node = _func("load_model")
    unload_node = _func("unload_model")
    assert load_node.args.args[0].arg == "request"
    assert unload_node.args.args[0].arg == "model_name"
    assert load_node.args.args[0].arg != unload_node.args.args[0].arg, (
        "if both now take the same argument, one of the two call styles in "
        "LMLoaderAPI.load_model / unload_model must be updated"
    )


def test_the_gui_client_uses_the_right_style_for_each_call(monkeypatch):
    """Lock the shipped caller: load->body, unload->query.

    This judgment used to read ``probe_models_poll_live.py``, which lives only
    on the machine that wrote it — ``.gitignore`` excludes every ``probe_*.py``,
    so a clean checkout failed on a file that is missing by design. The GUI
    client is the one caller in the repo, so the trap is pinned there now.
    """
    import lmloader.gui.api_client as api_client

    sent: dict[str, dict] = {}

    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"ok": True}

    def record(url, **kwargs):
        sent[url.rsplit("/", 1)[-1]] = kwargs
        return _Resp()

    monkeypatch.setattr(api_client, "http_post", record)
    api = api_client.LMLoaderAPI("http://127.0.0.1:8900")
    api.load_model("qwen35-9b.gguf")
    api.unload_model("qwen35-9b.gguf")

    assert set(sent) == {"load", "unload"}, f"both calls must reach the wire, got {sorted(sent)}"
    assert sent["load"].get("json", {}).get("model_name") == "qwen35-9b.gguf", (
        "load must send a JSON body"
    )
    assert sent["unload"].get("params") == {"model_name": "qwen35-9b.gguf"}, (
        "unload must pass model_name in the query string"
    )
    assert "json" not in sent["unload"], (
        "unload with a JSON body returns 422 and leaves the engine running"
    )