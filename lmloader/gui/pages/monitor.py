"""Resource monitor page — system stats display."""

import psutil
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QProgressBar, QGroupBox, QScrollArea,
)
from PySide6.QtCore import QTimer, Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPainterPath

from lmloader.gui.api_client import run_in_thread
from lmloader.gui.i18n import tr
from lmloader.gui.styles import c


def _fmt_mib(mib: float) -> str:
    if mib >= 1024:
        return f"{mib / 1024:.1f} GB"
    return f"{mib:.0f} MB"


def _fmt_count(n: float) -> str:
    """Token counts read as 5.6k / 120.2k; raw digits overflow the card."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{n:.0f}"


def _fmt_bytes(n: float) -> str:
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.0f} MB"
    return f"{n / 1024:.0f} KB"


def _pct(used: float, total: float) -> float:
    return (used / total * 100.0) if total > 0 else 0.0


class SegmentBar(QWidget):
    """Horizontal stacked bar, one colored run per memory class.

    QProgressBar can only express a single value; the point of these two cards
    is which class owns which slice of the pool. Widths are scaled against the
    pool's capacity, so the filled extent still reads as the usage percent.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(10)
        self._parts: list[tuple[float, str]] = []
        self._capacity = 0.0

    def set_parts(self, parts: list[tuple[float, str]], capacity: float):
        self._parts = [(float(v), col) for v, col in parts if v and v > 0]
        self._capacity = float(capacity)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        track = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(track, 5, 5)
        p.setClipPath(clip)
        p.fillPath(clip, QColor(c("border")))
        if self._capacity <= 0:
            return
        x = track.left()
        for value, color in self._parts:
            w = track.width() * min(1.0, value / self._capacity)
            if w <= 0:
                continue
            p.setBrush(QColor(color))
            p.drawRect(QRectF(x, track.top(), max(1.0, w), track.height()))
            x += w
            if x >= track.right():
                break


class MonitorPage(QWidget):
    def __init__(self, api):
        super().__init__()
        self.api = api
        self._refresh_thread = None
        self._refreshing = False
        self._init_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)

    def _init_ui(self):
        # Content lives in a scroll area: with six resource cards plus engine /
        # loaded / NInfer-telemetry groups the page's minimum height passed the
        # window's 680px floor, and QVBoxLayout would rather squeeze the cards
        # than admit it. Scrolling keeps every card at its honest height.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        title = QLabel(tr("monitor.title"))
        title.setObjectName("title")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(16)

        self.cpu_bar = self._make_stat_card(tr("monitor.cpu"))
        self.ram_bar = self._make_stat_card(tr("monitor.ram"), segmented=True)
        self.swap_bar = self._make_stat_card(tr("monitor.swap"))
        self.gpu_bar = self._make_stat_card(tr("monitor.gpu"))  # FIXED: G3
        self.vram_bar = self._make_stat_card(tr("monitor.vram"), segmented=True)
        self.disk_bar = self._make_stat_card(tr("monitor.disk"))

        cards = [self.cpu_bar, self.ram_bar, self.swap_bar,
                 self.gpu_bar, self.vram_bar, self.disk_bar]
        # Three equal columns and two equal rows. Without the stretches the grid
        # sized each column to its content, so the wide cards ate the row and the
        # empty sixth cell made it worse.
        for col in range(3):
            grid.setColumnStretch(col, 1)
        for row in range(2):
            grid.setRowStretch(row, 1)
        for index, card in enumerate(cards):
            grid.addWidget(card["group"], index // 3, index % 3)

        # The grid takes part of the page's slack (factor 1, shared with the
        # addStretch below) so both rows are stretched to the same height instead
        # of each keeping its own content height — otherwise the row holding the
        # two legend cards sits taller than the row without legends.
        layout.addLayout(grid, 1)

        self.engine_group = QGroupBox(tr("monitor.engine_status"))
        engine_layout = QVBoxLayout(self.engine_group)
        self.engine_status_label = QLabel(tr("monitor.not_connected"))
        self.engine_status_label.setObjectName("subtitle")
        self.engine_status_label.setWordWrap(True)
        engine_layout.addWidget(self.engine_status_label)
        layout.addWidget(self.engine_group)

        self.loaded_group = QGroupBox(tr("monitor.loaded_models"))
        loaded_layout = QVBoxLayout(self.loaded_group)
        self.loaded_status_label = QLabel(tr("monitor.no_models_loaded"))
        self.loaded_status_label.setObjectName("subtitle")
        loaded_layout.addWidget(self.loaded_status_label)
        layout.addWidget(self.loaded_group)

        # NInfer reports pool/cache accounting on its own port; the backend
        # folds it into loaded_models[].engine_stats. The whole group stays
        # hidden for llama models — seven of the eight engine kinds have no
        # such telemetry and an always-empty card would just be noise.
        self.ninfer_group = QGroupBox(tr("monitor.ninfer_stats"))
        ninfer_layout = QVBoxLayout(self.ninfer_group)
        blocks_row = QHBoxLayout()
        blocks_row.setSpacing(16)
        self.ninfer_kv = self._make_metric_block(tr("monitor.ninfer_kv_pool"))
        self.ninfer_cache = self._make_metric_block(tr("monitor.ninfer_host_cache"))
        self.ninfer_queue = self._make_metric_block(tr("monitor.ninfer_pipeline"))
        self.ninfer_reuse = self._make_metric_block(tr("monitor.ninfer_reuse"))
        for block in (self.ninfer_kv, self.ninfer_cache,
                      self.ninfer_queue, self.ninfer_reuse):
            blocks_row.addWidget(block["box"], 1)
        ninfer_layout.addLayout(blocks_row)
        self.ninfer_note = QLabel("")
        self.ninfer_note.setObjectName("subtitle")
        self.ninfer_note.setWordWrap(True)
        ninfer_layout.addWidget(self.ninfer_note)
        self.ninfer_group.setVisible(False)
        layout.addWidget(self.ninfer_group)

        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget "
                             "{ background: transparent; }")
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        self._refresh()

    def _make_stat_card(self, name: str, segmented: bool = False) -> dict:
        group = QGroupBox(name)
        inner = QVBoxLayout(group)

        value_label = QLabel("0%")
        value_label.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {c('accent')};")
        value_label.setAlignment(Qt.AlignCenter)
        inner.addWidget(value_label)

        bar = SegmentBar() if segmented else QProgressBar()
        if not segmented:
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
        inner.addWidget(bar)

        legend_label = QLabel("")
        legend_label.setObjectName("subtitle")
        legend_label.setAlignment(Qt.AlignCenter)
        legend_label.setWordWrap(True)
        legend_label.setTextFormat(Qt.TextFormat.RichText)
        # Reserve the legend line in EVERY card, even when it has no breakdown
        # to show. Hiding it collapsed the slot only in the plain cards (CPU /
        # swap / GPU), so a row ended up with 3 content rows in some cards and
        # 4 in others. QVBoxLayout then split the card's extra height across a
        # different number of items per card, pushing each progress bar to a
        # different y ("高的高低的低"). An always-present, minimum-height slot
        # locks the vertical rhythm so bars and labels line up across the row.
        legend_label.setMinimumHeight(20)
        inner.addWidget(legend_label)

        detail_label = QLabel("")
        detail_label.setObjectName("subtitle")
        detail_label.setAlignment(Qt.AlignCenter)
        # Without wrapping, the longest detail string (the GPU name) sets its
        # column's size hint and that column ends up wider than the other two.
        detail_label.setWordWrap(True)
        inner.addWidget(detail_label)

        # The grid stretches every card to its row's height. Without a trailing
        # stretch that surplus is shared among the labels themselves, so the bar
        # drifts down by a different amount in each card. A bottom stretch sends
        # all surplus to the bottom, keeping value/bar/legend/detail anchored to
        # the same offsets everywhere.
        inner.addStretch()

        return {
            "group": group, "value": value_label, "bar": bar,
            "legend": legend_label, "detail": detail_label,
            "segmented": segmented,
        }

    def _set_percent(self, card: dict, pct: float):
        if not card["segmented"]:
            card["bar"].setValue(int(pct))

    def _set_breakdown(self, card: dict, parts: list[tuple[float, str, str]], capacity: float):
        """parts: (MiB, color, label) — legend shows only the non-zero slices."""
        shown = [(v, col, label) for v, col, label in parts if v and v > 0.05]
        card["bar"].set_parts([(v, col) for v, col, _ in shown], capacity)
        if not shown:
            card["legend"].setText("")
            return
        chips = "  ".join(
            f'<span style="color:{col};">■</span> {label} {_fmt_mib(v)}'
            for v, col, label in shown
        )
        card["legend"].setText(chips)
        card["legend"].show()

    def _clear_breakdown(self, card: dict, _reason: str = ""):
        card["bar"].set_parts([], 0)
        card["legend"].setText("")

    @staticmethod
    def _class_parts(pool: dict) -> list[tuple[float, str, str]]:
        """Weights / KV / recurrent-state / compute slices from one memory pool."""
        return [
            (pool.get("weights", 0.0), c("accent"), tr("monitor.mem_weights")),
            (pool.get("kv", 0.0), c("green"), tr("monitor.mem_kv")),
            (pool.get("recurrent", 0.0), c("warn"), tr("monitor.mem_state")),
            (pool.get("compute", 0.0) + pool.get("output", 0.0),
             c("mem_compute"), tr("monitor.mem_compute")),
        ]

    def _render_vram(self, used_mib: float, total_mib: float, breakdown: dict):
        pool = (breakdown or {}).get("vram") or {}
        parts = self._class_parts(pool)
        reported = sum(v for v, _, _ in parts)
        # Whatever the GPU says is used but no engine claims: the desktop
        # compositor, other processes, and each engine's CUDA context — that
        # last one is not separable on Windows, where nvidia-smi answers [N/A]
        # for per-process memory.
        parts.append((max(0.0, used_mib - reported), c("mem_other"),
                      tr("monitor.mem_other_proc")))
        self._set_breakdown(self.vram_bar, parts, total_mib)

    def _render_ram(self, used_mib: float, total_mib: float, breakdown: dict):
        pool = (breakdown or {}).get("ram") or {}
        parts = self._class_parts(pool)
        reported = sum(v for v, _, _ in parts)
        engine_rss = float((breakdown or {}).get("engine_rss_mib") or 0.0)
        parts.append((max(0.0, engine_rss - reported), c("mem_other"),
                      tr("monitor.mem_engine_overhead")))
        parts.append((max(0.0, used_mib - engine_rss), c("mem_system"),
                      tr("monitor.mem_system_other")))
        self._set_breakdown(self.ram_bar, parts, total_mib)

    def _render_disk(self, disk: dict):
        """Busy time is the bar; throughput and the installed drive's free space
        are the two lines under it. Rates are deltas between polls, so the first
        sample of a session legitimately reads 0."""
        busy = disk.get("busy_percent", 0)
        self.disk_bar["value"].setText(f"{busy}%")
        self._set_percent(self.disk_bar, busy)
        legend = self.disk_bar["legend"]
        if disk:
            legend.setText(tr("monitor.disk_io").format(
                r=disk.get("read_mb_s", 0), w=disk.get("write_mb_s", 0)))
        else:
            legend.setText("")
        used_gb = disk.get("used", 0) / (1024 ** 3)
        total_gb = disk.get("total", 0) / (1024 ** 3)
        drive = disk.get("drive") or ""
        prefix = f"{drive} " if drive else ""
        self.disk_bar["detail"].setText(f"{prefix}{used_gb:.0f} / {total_gb:.0f} GB")

    @staticmethod
    def _model_memory_suffix(bd: dict | None) -> str:
        """One-line weights/KV account for a loaded model, MiB."""
        if not bd:
            return ""

        def side(pool: str) -> str:
            d = bd.get(pool) or {}
            return (
                f"{tr('monitor.mem_weights')} {d.get('weights', 0):.0f}"
                f" + {tr('monitor.mem_kv')} {d.get('kv', 0):.0f} MB"
            )

        return (
            f"  |  {tr('monitor.mem_vram_short')} {side('vram')}"
            f"  ·  {tr('monitor.mem_ram_short')} {side('ram')}"
        )

    def _make_metric_block(self, title: str) -> dict:
        """One compact column: caption, big value, a bar, a detail line.

        Smaller than ``_make_stat_card`` on purpose — these four sit inside a
        single group box and must not compete with the six resource cards above.
        The bar is a ``SegmentBar`` with a single run so it shares the rounded
        track and theming of the RAM/VRAM cards.
        """
        box = QWidget()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(4)

        caption = QLabel(title)
        caption.setObjectName("subtitle")
        inner.addWidget(caption)

        value = QLabel("—")
        value.setStyleSheet(f"font-size: 19px; font-weight: bold; color: {c('accent')};")
        inner.addWidget(value)

        bar = SegmentBar()
        inner.addWidget(bar)

        detail = QLabel("")
        detail.setObjectName("subtitle")
        detail.setWordWrap(True)
        inner.addWidget(detail)

        return {"box": box, "value": value, "bar": bar, "detail": detail}

    @staticmethod
    def _set_block(block: dict, value: str, used: float, capacity: float,
                   detail: str, color: str) -> None:
        block["value"].setText(value)
        block["bar"].set_parts([(max(0.0, float(used)), color)], max(1.0, float(capacity)))
        block["detail"].setText(detail)

    @staticmethod
    def _clear_block(block: dict) -> None:
        block["value"].setText("—")
        block["bar"].set_parts([], 0)
        block["detail"].setText("")

    @staticmethod
    def _fmt_uptime(seconds: float) -> str:
        seconds = int(seconds)
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)
        if hours:
            return f"{hours}h{minutes:02d}m"
        if minutes:
            return f"{minutes}m{secs:02d}s"
        return f"{secs}s"

    def _render_ninfer(self, loaded: list[dict]) -> None:
        """Chart the loaded NInfer model's pool / cache accounting.

        Each NInfer instance owns the whole GPU, so only one can be loaded in
        practice; the note line still names it, because "whose numbers are
        these" is the one thing a stats card must never leave open.
        """
        item = next((i for i in loaded if i.get("engine_kind") == "ninfer"), None)
        if item is None:
            self.ninfer_group.setVisible(False)
            return

        self.ninfer_group.setVisible(True)
        name = (item.get("model") or {}).get("name") or "?"
        telemetry = item.get("engine_stats")
        if not telemetry:
            for block in (self.ninfer_kv, self.ninfer_cache,
                          self.ninfer_queue, self.ninfer_reuse):
                self._clear_block(block)
            self.ninfer_note.setText(tr("monitor.ninfer_unavailable").format(model=name))
            return

        kv = telemetry.get("kv") or {}
        slots = telemetry.get("slots") or {}
        reqs = telemetry.get("requests") or {}
        tokens = telemetry.get("tokens") or {}

        kv_used = kv.get("used_tokens", 0)
        kv_cap = kv.get("capacity_tokens", 0)
        self._set_block(
            self.ninfer_kv,
            f"{_fmt_count(kv_used)} / {_fmt_count(kv_cap)} tok",
            kv_used, kv_cap,
            tr("monitor.ninfer_kv_detail").format(
                pages=kv.get("used_pages", 0), total=kv.get("capacity_pages", 0),
                page=kv.get("page_tokens", 0), pct=_pct(kv_used, kv_cap)),
            c("accent"),
        )

        cache = telemetry.get("cache") or {}
        host_used = cache.get("host_used_bytes", 0)
        host_cap = cache.get("host_capacity_bytes", 0)
        self._set_block(
            self.ninfer_cache,
            f"{_fmt_bytes(host_used)} / {_fmt_bytes(host_cap)}",
            host_used, host_cap,
            tr("monitor.ninfer_cache_detail").format(
                blocks=cache.get("device_blocks", 0),
                evictable=cache.get("evictable_blocks", 0),
                writes=cache.get("host_writes", 0),
                restores=cache.get("host_restores", 0)),
            c("warn"),
        )

        running = reqs.get("running", 0)
        conc = slots.get("max_concurrency") or 1
        self._set_block(
            self.ninfer_queue,
            tr("monitor.ninfer_running").format(
                running=running, waiting=reqs.get("waiting", 0)),
            running, conc,
            tr("monitor.ninfer_pipeline_detail").format(
                conc=conc,
                slots=slots.get("state_slots", 0),
                slots_total=slots.get("state_slots_total", 0),
                queue=reqs.get("queue_depth", 0),
                peak=reqs.get("peak_admitted", 0)),
            c("green"),
        )

        reused = tokens.get("reused", 0)
        prefill = tokens.get("prefill", 0)
        self._set_block(
            self.ninfer_reuse,
            f"{_pct(reused, prefill):.1f}%",
            reused, prefill,
            tr("monitor.ninfer_reuse_detail").format(
                reused=_fmt_count(reused), prefill=_fmt_count(prefill),
                snapshots=cache.get("snapshots", 0),
                hits=cache.get("snapshot_hits", 0)),
            c("mem_compute"),
        )

        note = tr("monitor.ninfer_note").format(
            model=name,
            uptime=self._fmt_uptime(telemetry.get("uptime_seconds", 0)),
            decode=_fmt_count(tokens.get("decode", 0)),
            ctx=_fmt_count(slots.get("max_context", 0)),
        )
        pressure = telemetry.get("pressure") or {}
        if pressure:
            # A non-zero pressure counter means the admission/cache path had to
            # degrade under load. Those zeros stay hidden above, so this line is
            # the only place the user would ever see it move.
            shown = ", ".join(f"{k}={v}" for k, v in list(pressure.items())[:3])
            note += "  " + tr("monitor.ninfer_pressure").format(counters=shown)
        if not telemetry.get("has_stats"):
            note += "  " + tr("monitor.ninfer_stats_missing")
        self.ninfer_note.setText(note)

    def _refresh(self):
        if self._refreshing:
            return
        self._refreshing = True

        def fetch():
            return self.api.get_monitor(), self.api.get_engine()

        def on_result(result):
            self._refreshing = False
            self._refresh_thread = None
            self._render_data(*result)

        def on_error(_err):
            self._refreshing = False
            self._refresh_thread = None
            self.engine_status_label.setText(tr("monitor.server_not_reachable"))
            self.loaded_status_label.setText("-")

        self._refresh_thread = run_in_thread(fetch, on_result, on_error)

    def _render_data(self, monitor: dict, engine: dict):
        if monitor:
            cpu = monitor.get("cpu", {})
            cpu_pct = cpu.get("percent", psutil.cpu_percent(interval=0))
            self.cpu_bar["value"].setText(f"{cpu_pct}%")
            self._set_percent(self.cpu_bar, cpu_pct)
            cores = cpu.get("cores", psutil.cpu_count())
            self.cpu_bar["detail"].setText(tr("monitor.cores").format(cores=cores))

            mem = monitor.get("memory", {})
            breakdown = monitor.get("memory_breakdown") or {}
            ram_pct = mem.get("percent", 0)
            self.ram_bar["value"].setText(f"{ram_pct}%")
            used_mib = mem.get("used", 0) / (1024 ** 2)
            total_mib = mem.get("total", 0) / (1024 ** 2)
            self.ram_bar["detail"].setText(
                f"{used_mib / 1024:.1f} / {total_mib / 1024:.1f} GB"
            )
            self._render_ram(used_mib, total_mib, breakdown)

            swap = monitor.get("swap", {})
            swap_pct = swap.get("percent", 0)
            self.swap_bar["value"].setText(f"{swap_pct}%")
            self._set_percent(self.swap_bar, swap_pct)
            swap_used = swap.get("used", 0) / (1024**3)
            swap_total = swap.get("total", 0) / (1024**3)
            self.swap_bar["detail"].setText(f"{swap_used:.1f} / {swap_total:.1f} GB")

            gpu_data = monitor.get("gpu", {})
            gpus = gpu_data.get("gpus", [])
            if gpus:
                gpu = gpus[0]
                util = gpu.get("utilization")
                if util is None:
                    self.gpu_bar["value"].setText("N/A")
                    self._set_percent(self.gpu_bar, 0)
                else:
                    self.gpu_bar["value"].setText(f"{util:.0f}%")
                    self._set_percent(self.gpu_bar, util)
                name = gpu.get("name", "GPU")
                temp = gpu.get("temperature")
                self.gpu_bar["detail"].setText(
                    f"{name} | {temp}°C" if temp is not None else name
                )

                mem_used = gpu.get("memory_used")
                mem_total = gpu.get("memory_total")
                if mem_used is not None and mem_total:
                    vram_pct = round(mem_used / mem_total * 100, 1)
                    self.vram_bar["value"].setText(f"{vram_pct}%")
                    self.vram_bar["detail"].setText(
                        f"{mem_used / 1024:.1f} / {mem_total / 1024:.1f} GB"
                    )
                    self._render_vram(mem_used, mem_total, breakdown)
                else:
                    self._clear_breakdown(self.vram_bar)
                    self.vram_bar["value"].setText("N/A")
                    self.vram_bar["detail"].setText(tr("monitor.no_data"))
            else:
                self.gpu_bar["value"].setText("N/A")
                self._set_percent(self.gpu_bar, 0)
                self.gpu_bar["detail"].setText(tr("monitor.no_gpu"))
                self.vram_bar["value"].setText("N/A")
                # The detail row used to keep whatever the previous poll wrote,
                # so a page that had once seen the server offline went on
                # blaming the server after it came back — two cards in one page
                # telling two different stories.
                self.vram_bar["detail"].setText(tr("monitor.no_gpu"))
                self._clear_breakdown(self.vram_bar)
            self._render_disk(monitor.get("disk", {}))
        else:
            cpu_pct = psutil.cpu_percent(interval=0)
            self.cpu_bar["value"].setText(f"{cpu_pct}%")
            self._set_percent(self.cpu_bar, cpu_pct)
            self.cpu_bar["detail"].setText(tr("monitor.cores").format(cores=psutil.cpu_count()))

            mem = psutil.virtual_memory()
            self.ram_bar["value"].setText(f"{mem.percent}%")
            self.ram_bar["detail"].setText(f"{mem.used / (1024**3):.1f} / {mem.total / (1024**3):.1f} GB")
            self._render_ram(mem.used / (1024 ** 2), mem.total / (1024 ** 2), {})

            swap = psutil.swap_memory()
            self.swap_bar["value"].setText(f"{swap.percent}%")
            self._set_percent(self.swap_bar, swap.percent)
            self.swap_bar["detail"].setText(f"{swap.used / (1024**3):.1f} / {swap.total / (1024**3):.1f} GB")

            self.gpu_bar["value"].setText("N/A")
            self._set_percent(self.gpu_bar, 0)
            self.gpu_bar["detail"].setText(tr("monitor.server_offline"))

            self.vram_bar["value"].setText("N/A")
            self._clear_breakdown(self.vram_bar, tr("monitor.server_offline"))
            self.vram_bar["detail"].setText(tr("monitor.server_offline"))

            self.disk_bar["value"].setText("N/A")
            self._set_percent(self.disk_bar, 0)
            self.disk_bar["legend"].setText("")
            self.disk_bar["detail"].setText(tr("monitor.server_offline"))

        if engine:
            engines = engine.get("engines", {})
            parts = []
            for slot_name, slot_data in engines.items():
                cuda = slot_data.get("cuda_available", False)
                ver = slot_data.get("version", "N/A")
                binary = slot_data.get("binary_path", "")
                status = tr("monitor.ok") if binary and ver != "N/A" else tr("monitor.not_found")
                cuda_str = tr("monitor.cuda") if cuda else tr("monitor.no_cuda")
                parts.append(f"{slot_name}: {status} ({ver}, {cuda_str})")
            self.engine_status_label.setText("\n".join(parts) if parts else tr("monitor.no_engines"))

            loaded = engine.get("loaded_models", [])
            if loaded:
                lines = []
                for item in loaded:
                    model = item.get("model", {})
                    name = model.get("name", "?")
                    port = item.get("port", "?")
                    pid = item.get("pid", "?")
                    slot = item.get("engine_slot", "?")
                    line = f"  {name}  |  port={port}  |  pid={pid}  |  engine={slot}"
                    line += self._model_memory_suffix(item.get("memory"))
                    lines.append(line)
                self.loaded_status_label.setText("\n".join(lines))
            else:
                self.loaded_status_label.setText(tr("monitor.no_models_loaded"))
            self._render_ninfer(loaded)
        else:
            self.engine_status_label.setText(tr("monitor.server_not_reachable"))
            self.loaded_status_label.setText("-")
            self.ninfer_group.setVisible(False)

    def on_navigate(self):
        self._timer.start(2000)
        self._refresh()

    def on_leave(self):
        self._timer.stop()
