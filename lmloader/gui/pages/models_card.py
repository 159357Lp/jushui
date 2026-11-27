"""One card row of the model list — the column layout itself.

从 pages/models.py 拆出。宽度全部向 models_geometry 要；动作回调仍走 self.*
（_load/_unload/_toggle_vision/_open_config/_copy_model_name 在
models_actions.py），靠 ModelsPage 的 MRO 解析，所以这里搬走的只是排版。
"""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QPushButton

from lmloader.engine.kinds import format_of
from lmloader.gui.i18n import tr
from lmloader.gui.styles import c, tint
from lmloader.gui.icons import copy_icon, eye_icon, gear_icon
from lmloader.gui.pages.models_geometry import (
    COL_SPACING,
    LAYOUT_MODES,
    _ElidedLabel,
    column_width,
)


def model_format_text(model: dict) -> str:
    """「格式」列该显示什么。

    历史包袱：这里原来兜底成硬编码的 ``"GGUF"``。``.ninfer`` 是 NInfer 自己的
    容器（文件头 magic ``NINFER\\0``），它的 metadata 里没有 ``format`` 键，
    于是 NInfer 模型在格式列被标成 GGUF —— 一个会误导人的假标签。router 那边
    早就用 :func:`format_of` 按扩展名认 .ninfer，GUI 这里是唯一漏判的地方。

    缺键时按扩展名推断（.gguf→GGUF / .ninfer→NInfer / …）。HF 目录没有扩展名，
    扫描时已把 ``format="HF"`` 写进 metadata，走不到推断；Ollama 的 blob 也没
    扩展名，但上面的 backend 分支先接住了。
    """
    if model.get("backend") == "ollama":
        return "Ollama"
    if model.get("is_decision_model"):
        return tr("models.fmt_decision")
    meta = model.get("metadata") or {}
    fmt = meta.get("format")
    if fmt:
        return str(fmt)
    return format_of(model.get("path") or "") or "GGUF"


class ModelsCardMixin:

    def _build_card(self, model: dict, loaded_info: dict, mode: dict | None = None) -> QWidget:
        name = model["name"]
        is_loaded = name in self._loaded_names
        has_vision = model.get("has_vision", False)
        has_cfg = model.get("has_run_config", False)

        # A bare bool is still accepted (True == compact) so older callers and
        # probes keep working; everything below reads `hidden` / `name_min`.
        if mode is None or isinstance(mode, bool):
            mode = LAYOUT_MODES[1] if mode else LAYOUT_MODES[0]
        hidden = set(mode["hidden"])

        card = QWidget()
        card.setObjectName("modelCard")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(12, 10, 10, 10)
        lay.setSpacing(COL_SPACING)

        fm = QFontMetrics(card.font())

        def _spacer(w: int) -> QWidget:
            """Fixed-width placeholder so columns line up across rows."""
            sp = QWidget()
            sp.setFixedWidth(w)
            sp.setFixedHeight(1)
            return sp

        # ---- name (elastic: absorbs slack, elides, never widens the row) --
        name_lbl = _ElidedLabel(name, min_width=mode["name_min"])
        name_lbl.setStyleSheet(f"font-weight: 600; font-size: 13px; color: {c('title')};")
        # Give the name the lion's share of any slack (6:1 against the trailing
        # gap), so removing the author column actually widens the name instead
        # of just growing the decorative space before the action cluster.
        lay.addWidget(name_lbl, 6, Qt.AlignVCenter)

        copy_name_btn = QPushButton()
        copy_name_btn.setFixedSize(32, 30)
        copy_name_btn.setIconSize(QSize(18, 18))
        copy_name_btn.setIcon(copy_icon(c("muted")))
        copy_name_btn.setToolTip(tr("models.copy_name"))
        copy_name_btn.clicked.connect(
            lambda checked=False, n=name: self._copy_model_name(n)
        )
        lay.addWidget(copy_name_btn, 0, Qt.AlignVCenter)

        # ---- saved-config badge (fixed-width slot, placeholder otherwise) -
        cfg_slot_w = column_width("cfg", mode)
        if has_cfg:
            cfg_badge = QLabel(tr("models.cfg_badge"))
            cfg_badge.setFixedWidth(cfg_slot_w)
            cfg_badge.setAlignment(Qt.AlignCenter)
            cfg_badge.setStyleSheet(
                f"color: {c('accent')}; background: {tint('accent', 0x22 / 255)}; border-radius: 8px;"
                "padding: 1px 4px; font-size: 11px; font-weight: 600;"
            )
            lay.addWidget(cfg_badge, 0, Qt.AlignVCenter)
        else:
            lay.addWidget(_spacer(cfg_slot_w))

        # ---- quant badge (fixed) ----------------------------------------
        quant_w = column_width("quant", mode)
        quant = model.get("quantization", "-")
        q_badge = QLabel(fm.elidedText(str(quant), Qt.ElideRight, quant_w - 4))
        q_badge.setFixedWidth(quant_w)
        q_badge.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        q_badge.setStyleSheet(f"color: {c('accent')}; font-size: 12px; font-weight: 600;")
        lay.addWidget(q_badge, 0, Qt.AlignVCenter)

        # ---- params / arch / format / size (fixed, aligned) --------------
        # In the compact mode there is room to show these two, but not at
        # their full width — the name column gets the slack instead, so give
        # them a readable share rather than the 8-character stubs the fixed
        # widths produced ("12…", "ge…").
        if "params" not in hidden:
            params_w = column_width("params", mode)
            params = model.get("parameters", "-") or "-"
            p_lbl = QLabel(fm.elidedText(str(params), Qt.ElideRight, params_w - 8))
            p_lbl.setFixedWidth(params_w)
            p_lbl.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
            lay.addWidget(p_lbl, 0, Qt.AlignVCenter)

        if "arch" not in hidden:
            arch_w = column_width("arch", mode)
            arch = model.get("architecture", "-") or "-"
            a_lbl = QLabel(fm.elidedText(arch, Qt.ElideRight, arch_w - 12))
            a_lbl.setFixedWidth(arch_w)
            a_lbl.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
            lay.addWidget(a_lbl, 0, Qt.AlignVCenter)

        if "fmt" not in hidden:
            fmt_w = column_width("fmt", mode)
            fmt_text = model_format_text(model)
            fmt_lbl = QLabel(fmt_text)
            fmt_lbl.setFixedWidth(fmt_w)
            fmt_lbl.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
            if model.get("is_decision_model"):
                fmt_lbl.setToolTip(tr("models.decision_tip"))
            lay.addWidget(fmt_lbl, 0, Qt.AlignVCenter)

        size_w = column_width("size", mode)
        size_bytes = model.get("size", 0)
        size_str = f"{size_bytes / (1024**3):.1f} GB" if size_bytes else "-"
        s_lbl = QLabel(size_str)
        s_lbl.setFixedWidth(size_w)
        s_lbl.setStyleSheet(f"color: {c('muted')}; font-size: 12px;")
        lay.addWidget(s_lbl, 0, Qt.AlignVCenter)

        # elastic gap: info columns hug the name, actions stay right-aligned
        lay.addStretch(1)

        # ---- status badge (fixed-width slot so action columns align) -----
        if is_loaded:
            badge_text, badge_color = tr("models.status_loaded"), c("green")
        elif model.get("status") == "loading":
            badge_text, badge_color = tr("models.status_loading"), c("warn")
        elif model.get("status") == "failed":
            badge_text, badge_color = tr("models.status_failed"), c("red")
        else:
            badge_text, badge_color = tr("models.status_unloaded"), c("muted")
        badge = self._badge(badge_text, badge_color)
        badge.setFixedWidth(column_width("badge", mode))
        badge.setAlignment(Qt.AlignCenter)
        lay.addWidget(badge, 0, Qt.AlignVCenter)

        # ---- engine info when loaded (fixed slot, placeholder otherwise) --
        # The slot is reserved even while idle so the row keeps the same width
        # before and after a load — that is what lets pick_layout_mode promise a
        # row never overflows, and it keeps the action cluster aligned.
        eng_slot_w = column_width("engine", mode)
        if is_loaded and name in loaded_info:
            info = loaded_info[name]
            eng = QLabel(f"{info.get('engine_slot', '-')} :{info.get('port', '-')}")
            eng.setFixedWidth(eng_slot_w)
            eng.setStyleSheet(f"color: {c('accent')}; font-size: 12px;")
            tip_bits = [f"{info.get('engine_slot', '-')} :{info.get('port', '-')}",
                        tr("models.cfg_ctx_short").format(n=info.get("ctx_size", "-")),
                        tr("models.cfg_parallel_short").format(n=info.get("parallel", "-"))]
            if info.get("pinned"):
                tip_bits.append(tr("models.resident_badge"))
            eng.setToolTip("  ".join(tip_bits))
            lay.addWidget(eng, 0, Qt.AlignVCenter)
        else:
            lay.addWidget(_spacer(eng_slot_w))

        # ---- eye (vision toggle; fixed slot, placeholder when no vision) --
        eye_slot_w = column_width("eye", mode)
        if model.get("is_decision_model"):
            # Its vision tower ships inside the weights, so there is no encoder
            # to mount or unmount: this is a read-only capability mark, not a
            # toggle, and clicking it must not try to reload the model.
            mods = "/".join(model.get("modalities") or ["text"])
            mark = QLabel()
            mark.setFixedSize(eye_slot_w, 32)
            mark.setAlignment(Qt.AlignCenter)
            mark.setPixmap(eye_icon(c("green") if has_vision else c("muted"),
                                    slashed=not has_vision, size=18).pixmap(18, 18))
            mark.setToolTip(tr("models.decision_vision_tip").format(mods=mods))
            lay.addWidget(mark, 0, Qt.AlignVCenter)
        elif has_vision:
            eye = QPushButton()
            eye.setFixedSize(eye_slot_w, 32)
            eye.setIconSize(eye.size() - QSize(10, 10))
            if is_loaded:
                vision_on = bool(loaded_info.get(name, {}).get("mmproj"))
                if vision_on:
                    eye.setIcon(eye_icon(c("green"), slashed=False))
                    eye.setToolTip(tr("models.vision_on_tip"))
                else:
                    eye.setIcon(eye_icon(c("muted"), slashed=True))
                    eye.setToolTip(tr("models.vision_off_tip"))
                eye.clicked.connect(
                    lambda checked, n=name, on=vision_on: self._toggle_vision(n, not on)
                )
            else:
                # Not loaded: the eye stays visible and loads the model WITH
                # its vision encoder (the default pairing).
                eye.setIcon(eye_icon(c("muted"), slashed=False))
                eye.setToolTip(tr("models.vision_load_with"))
                eye.clicked.connect(lambda checked, n=name: self._load(n))
            lay.addWidget(eye, 0, Qt.AlignVCenter)
        else:
            lay.addWidget(_spacer(eye_slot_w))

        # ---- gear: per-model run config -----------------------------------
        gear_w = column_width("gear", mode)
        gear = QPushButton()
        gear.setFixedSize(gear_w, 30)
        gear.setIconSize(gear.size() - QSize(9, 9))
        gear.setIcon(gear_icon(c("muted")))
        gear.setToolTip(tr("models.cfg_open"))
        gear.clicked.connect(lambda checked, n=name: self._open_config(n))
        lay.addWidget(gear, 0, Qt.AlignVCenter)

        # ---- load / unload / delete (fixed-width buttons) -----------------
        action_w = column_width("load", mode)
        if is_loaded:
            unload_btn = QPushButton(tr("models.unload"))
            unload_btn.setFixedWidth(action_w)
            unload_btn.clicked.connect(lambda checked, n=name: self._unload(n))
            lay.addWidget(unload_btn, 0, Qt.AlignVCenter)
        else:
            load_btn = QPushButton(tr("models.load"))
            load_btn.setObjectName("primary")
            load_btn.setFixedWidth(action_w)
            load_btn.clicked.connect(lambda checked, n=name: self._load(n))
            lay.addWidget(load_btn, 0, Qt.AlignVCenter)

        del_btn = QPushButton(tr("models.delete"))
        del_btn.setObjectName("danger")
        del_btn.setFixedWidth(column_width("delete", mode))
        del_btn.clicked.connect(lambda checked, mid=model["id"]: self._delete(mid, name))
        lay.addWidget(del_btn, 0, Qt.AlignVCenter)

        return card

    def _badge(self, text: str, color: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f"color: {color}; background: {tint(color, 0x22 / 255)}; border-radius: 10px;"
            "padding: 2px 10px; font-size: 12px; font-weight: 600;"
        )
        return lbl
