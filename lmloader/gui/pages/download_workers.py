"""下载页的四个后台 worker：只做 IO，不碰界面。

从 pages/download.py 拆出。它们都是 QObject（用签名发送结果），线程由页面侧的
QThread 持有，这里不自己起线程。``_DownloadWorker`` 的 ``_resp``/``_client`` 是
Stop 的逃生门：关掉响应才能把阻塞中的 ``iter_lines()`` 叫醒，否则用户要等下一个
进度事件才停得下来。tests/test_download_tasks.py 从 façade 导入这个类，façade 里
有 re-export。
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
from PySide6.QtCore import QObject, Signal

class _OllamaSearchWorker(QObject):
    """Search the Ollama library (or list one model's tags) via the backend."""
    finished = Signal(object, object)   # (models | None, tags | None)
    failed = Signal(str)

    def __init__(self, base_url: str, query: str = "", model: str = ""):
        super().__init__()
        self._base = base_url.rstrip("/")
        self._query = query
        self._model = model

    def run(self):
        try:
            if self._model:
                path = "/api/ollama/tags"
                params = {"model": self._model}
            else:
                path = "/api/ollama/search"
                params = {"q": self._query}
            with httpx.Client(timeout=httpx.Timeout(25.0)) as client:
                resp = client.get(f"{self._base}{path}", params=params)
                resp.raise_for_status()
                data = resp.json()
            if self._model:
                self.finished.emit(None, data.get("tags", []))
            else:
                self.finished.emit(data.get("models", []), None)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


class _SearchWorker(QObject):
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, query: str, hf_mirror: str):
        super().__init__()
        self._query = query
        self._hf_mirror = hf_mirror

    def run(self):
        try:
            url = f"{self._hf_mirror}/api/models"
            resp = httpx.get(url, params={"search": self._query, "limit": 20, "sort": "downloads", "direction": -1}, timeout=15.0)
            resp.raise_for_status()
            self.finished.emit(resp.json())
        except Exception as e:
            self.error.emit(str(e))


class _RepoSizeWorker(QObject):
    """Fetch each repo's file tree; emit one GGUF file row per quantization."""
    finished = Signal(object)  # [(search_index, repo_id, files | None)]
    failed = Signal(str)

    def __init__(self, repos: list[tuple[int, str]], hf_mirror: str, seq: int):
        super().__init__()
        self._repos = repos          # [(search_index, repo_id)]
        self._mirror = hf_mirror
        self._seq = seq

    def _fetch_one(self, item: tuple[int, str]):
        """Returns (index, repo_id, files) — files is None when the request failed."""
        idx, repo_id = item
        files: list[tuple[str, int]] = []
        try:
            url = f"{self._mirror}/api/models/{repo_id}/tree/main"
            resp = httpx.get(url, params={"recursive": "true"}, timeout=12.0)
            resp.raise_for_status()
            data = resp.json()
            entries = data if isinstance(data, list) else []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if entry.get("type") == "file" and entry.get("path", "").lower().endswith(".gguf"):
                    files.append((entry["path"], int(entry.get("size") or 0)))
        except Exception:
            return idx, repo_id, None
        return idx, repo_id, files

    def run(self):
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                results = list(pool.map(self._fetch_one, self._repos))
            results.sort(key=lambda x: x[0])
            self.finished.emit(results)
        except Exception as e:
            self.failed.emit(str(e))


class _DownloadWorker(QObject):
    """Downloads via /api/pull and emits progress/result signals."""
    progress_updated = Signal(int, str)   # (percent, detail)
    finished_ok = Signal(str)             # path
    failed = Signal(str)                  # error message
    cancelled = Signal()                  # user pressed Stop

    def __init__(self, api_base_url: str, repo_or_spec: str,
                 endpoint: str = "/api/pull", extra_params: dict | None = None):
        super().__init__()
        self._url = f"{api_base_url}{endpoint}"
        self._spec = repo_or_spec
        self._params = extra_params or {}
        self._stop = threading.Event()
        # Kept so stop_download() can close the live response and unblock the
        # blocking readline() instead of waiting for the next progress event.
        self._resp = None
        self._client = None

    def stop(self):
        """Request cancellation. Safe to call from the GUI thread."""
        self._stop.set()
        resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def run(self):
        try:
            with httpx.Client(timeout=httpx.Timeout(600.0)) as client:
                self._client = client
                params = {"name": self._spec}
                params.update(self._params)
                with client.stream("POST", self._url, params=params) as resp:
                    self._resp = resp
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if self._stop.is_set():
                            self.cancelled.emit()
                            return
                        if not line.strip():
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        status = event.get("status", "")
                        if status == "downloading":
                            progress = event.get("progress", 0)
                            speed = event.get("speed", 0)
                            speed_mb = speed / (1024 * 1024) if speed else 0
                            self.progress_updated.emit(
                                int(progress),
                                f"{progress}% — {speed_mb:.1f} MB/s",
                            )
                        elif status == "completed":
                            self.finished_ok.emit(event.get("path", ""))
                            return
                        elif status == "cancelled":
                            self.cancelled.emit()
                            return
                        elif status == "error":
                            self.failed.emit(event.get("error", "unknown"))
                            return
        except Exception as e:  # noqa: BLE001
            # Closing the response mid-stream surfaces as a transport error;
            # that is the expected outcome of a Stop, not a real failure.
            if self._stop.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(e))
        finally:
            self._resp = None
            self._client = None
