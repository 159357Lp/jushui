"""Per-model run-config editor (the gear button on each card).

从 pages/models.py 拆出。它只摸 self.api（LMLoaderAPI）和从 GGUF 头里读出来的
真实上限，不依赖列表页的任何状态，所以是独立对话框而不是页面方法。
"""

import os
from typing import Optional

from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout, QPushButton, QLabel, QMessageBox,
    QDialog, QFormLayout, QSpinBox, QCheckBox, QComboBox, QWidget,
)

from lmloader.gui.api_client import LMLoaderAPI, run_in_thread
from lmloader.gui.i18n import tr

class ModelConfigDialog(QDialog):
    """LM Studio style per-model run config editor."""

    def __init__(self, api: LMLoaderAPI, model_name: str, config: dict, parent=None,
                 vram_total_mb: Optional[int] = None):
        super().__init__(parent)
        self.api = api
        self.model_name = model_name
        self._saved = config.get("saved", False)
        self._vram_total_mb = vram_total_mb
        cfg = config.get("config", {})

        # Real model limits parsed from the GGUF header
        model_dict = config.get("model") or {}
        self._model_dict = model_dict
        meta = model_dict.get("metadata") or {}
        arch = model_dict.get("architecture") or meta.get("architecture") or "-"
        quant = model_dict.get("quantization") or meta.get("quantization") or "-"
        params = model_dict.get("parameters") or "-"
        native_ctx = int(meta.get("context_length") or 0)
        block_count = int(meta.get("block_count") or 0)
        self._block_count = block_count

        self.setWindowTitle(tr("models.config_title").format(name=model_name))
        self.setMinimumWidth(480)
        form = QFormLayout(self)
        form.setSpacing(10)

        # Real model limits parsed from the GGUF header
        native_ctx = int(meta.get("context_length") or 0)
        block_count = int(meta.get("block_count") or 0)
        self._block_count = block_count
        self._supports_mtp = bool(meta.get("supports_mtp"))
        cpu_threads = os.cpu_count() or 8
        self._cpu_threads = cpu_threads

        # Model identity / capability line
        bits = [str(arch), str(quant)]
        if params and params != "-":
            bits.append(str(params))
        if block_count:
            bits.append(tr("models.cfg_info_layers").format(n=block_count))
        if self._supports_mtp:
            bits.append(tr("models.cfg_info_mtp"))
        info = QLabel("  ·  ".join(bits))
        info.setObjectName("subtitle")
        form.addRow("", info)

        # ---- section: context & offload ----
        form.addRow("", self._section_label(tr("models.cfg_sec_offload")))

        # Context length — hard upper limit is the model's native trained context
        ctx_row = QWidget()
        ctx_hbox = QHBoxLayout(ctx_row)
        ctx_hbox.setContentsMargins(0, 0, 0, 0)
        self.ctx_spin = QSpinBox()
        ctx_max = native_ctx or 262144
        self.ctx_spin.setRange(512, ctx_max)
        self.ctx_spin.setSingleStep(1024)
        ctx_val = int(cfg.get("ctx_size") or (native_ctx or 4096))
        if native_ctx and not self._saved and ctx_val > native_ctx:
            ctx_val = native_ctx
        self.ctx_spin.setValue(min(ctx_val, ctx_max))
        ctx_hbox.addWidget(self.ctx_spin, 1)
        if native_ctx:
            ctx_hint = QLabel(tr("models.cfg_ctx_native").format(n=native_ctx))
            ctx_hint.setObjectName("subtitle")
            ctx_hbox.addWidget(ctx_hint)
        form.addRow(tr("models.cfg_ctx"), ctx_row)

        # GPU layers — 999 means full offload. The range must NOT be capped at
        # block_count: the vision mmproj and MTP draft head add layers beyond
        # the trunk, and clamping there leaves those on CPU (cuts MTP speed by
        # ~25%). Migrate legacy configs saved at the trunk-only count to 999.
        # -1 is the auto-tier sentinel: a checkbox takes over and the spin is
        # disabled, so the two modes can never disagree on save.
        raw_gpu = cfg.get("n_gpu_layers")
        gpu_val = 999 if raw_gpu is None else int(raw_gpu)
        auto_gpu = gpu_val == -1
        if not auto_gpu and block_count > 0 and gpu_val == block_count:
            gpu_val = 999
        gpu_row = QWidget()
        gpu_hbox = QHBoxLayout(gpu_row)
        gpu_hbox.setContentsMargins(0, 0, 0, 0)
        self.gpu_auto_chk = QCheckBox(tr("models.cfg_gpu_auto"))
        self.gpu_auto_chk.setToolTip(tr("models.cfg_gpu_auto_tip"))
        self.gpu_auto_chk.setChecked(auto_gpu)
        self.gpu_spin = QSpinBox()
        self.gpu_spin.setRange(0, 999)
        self.gpu_spin.setValue(min(max(gpu_val, 0), 999))
        self.gpu_spin.setSpecialValueText(tr("models.cfg_gpu_cpu"))
        self.gpu_spin.setDisabled(auto_gpu)
        if block_count > 0:
            self.gpu_spin.setToolTip(
                tr("models.cfg_gpu_tip") + f" [trunk layers: {block_count}]"
            )
        else:
            self.gpu_spin.setToolTip(tr("models.cfg_gpu_tip"))
        gpu_hbox.addWidget(self.gpu_spin, 1)
        gpu_hbox.addWidget(self.gpu_auto_chk)
        self.gpu_auto_chk.toggled.connect(self.gpu_spin.setDisabled)
        form.addRow(tr("models.cfg_gpu"), gpu_row)

        # CPU threads — must not exceed logical core count
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, cpu_threads)
        self.threads_spin.setSuffix(tr("models.cfg_threads_suffix").format(n=cpu_threads))
        self.threads_spin.setValue(min(int(cfg.get("threads") or cpu_threads), cpu_threads))
        self.threads_spin.setToolTip(tr("models.cfg_threads_tip"))
        form.addRow(tr("models.cfg_threads"), self.threads_spin)

        # ---- section: advanced ----
        form.addRow("", self._section_label(tr("models.cfg_sec_advanced")))

        # Logical / physical batch sizes (bounded by context and each other)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(8, self.ctx_spin.value())
        self.batch_spin.setValue(min(int(cfg.get("batch_size") or 2048), self.ctx_spin.value()))
        self.batch_spin.setToolTip(tr("models.cfg_batch_tip"))
        form.addRow(tr("models.cfg_batch"), self.batch_spin)

        self.ubatch_spin = QSpinBox()
        # -1 = 按模型自适应（dense 512 / MoE 1024）。Qt 的 specialValueText 让
        # 最小值显示成"自动"，不用为这一个开关另开一行控件。
        self.ubatch_spin.setRange(-1, self.batch_spin.value())
        self.ubatch_spin.setSpecialValueText(tr("models.cfg_ubatch_auto"))
        raw_ub = cfg.get("ubatch_size")
        raw_ub = -1 if raw_ub is None else int(raw_ub)
        self.ubatch_spin.setValue(
            min(raw_ub, self.batch_spin.value()) if raw_ub > 0 else -1)
        self.ubatch_spin.setToolTip(tr("models.cfg_ubatch_tip"))
        form.addRow(tr("models.cfg_ubatch"), self.ubatch_spin)

        self.ctx_spin.valueChanged.connect(
            lambda v: self.batch_spin.setMaximum(max(1, v)))
        self.batch_spin.valueChanged.connect(
            lambda v: self.ubatch_spin.setMaximum(max(self.ubatch_spin.minimum(), v)))

        # ---- parallel slots: capped by a VRAM estimate for THIS model ----
        parallel_row = QWidget()
        p_hbox = QHBoxLayout(parallel_row)
        p_hbox.setContentsMargins(0, 0, 0, 0)
        self.parallel_spin = QSpinBox()
        self.parallel_spin.setRange(1, 8)
        self.parallel_spin.setValue(min(int(cfg.get("parallel") or 1), 8))
        self.parallel_spin.setToolTip(tr("models.cfg_parallel_tip"))
        p_hbox.addWidget(self.parallel_spin, 1)
        self.parallel_hint = QLabel("")
        self.parallel_hint.setObjectName("subtitle")
        p_hbox.addWidget(self.parallel_hint)
        form.addRow(tr("models.cfg_parallel"), parallel_row)

        # Recompute the slot cap whenever ctx or KV cache quant changes.
        # Initialize MTP widgets to None now so _sync_parallel_limit() (and
        # _values()) can run safely before the MTP section is built below.
        self.mtp_chk = None
        self.spec_draft_spin = None
        self.ctx_spin.valueChanged.connect(self._sync_parallel_limit)
        self.kv_k_combo = None  # assigned below; signals wired after creation
        self.kv_v_combo = None

        self.flash_chk = QCheckBox()
        self.flash_chk.setChecked(bool(cfg.get("flash_attn", True)))
        form.addRow(tr("models.cfg_flash"), self.flash_chk)

        kv_k_label = tr("models.cfg_kv_k") + " " + tr("models.cfg_experimental")
        self.kv_k_combo = QComboBox()
        for v in ("q8_0", "q4_0", "f16", "q8_1"):
            self.kv_k_combo.addItem(v, v)
        idx = self.kv_k_combo.findData(str(cfg.get("cache_type_k", "q4_0")))
        self.kv_k_combo.setCurrentIndex(max(0, idx))
        self.kv_k_combo.currentIndexChanged.connect(self._sync_parallel_limit)
        form.addRow(kv_k_label, self.kv_k_combo)

        kv_v_label = tr("models.cfg_kv_v") + " " + tr("models.cfg_experimental")
        self.kv_v_combo = QComboBox()
        for v in ("q8_0", "q4_0", "f16", "q8_1"):
            self.kv_v_combo.addItem(v, v)
        idx = self.kv_v_combo.findData(str(cfg.get("cache_type_v", "q4_0")))
        self.kv_v_combo.setCurrentIndex(max(0, idx))
        self.kv_v_combo.currentIndexChanged.connect(self._sync_parallel_limit)
        form.addRow(kv_v_label, self.kv_v_combo)

        self._sync_parallel_limit()

        # MTP speculative decoding — shown ONLY for models that embed MTP layers
        self.mtp_chk = None
        self.spec_draft_spin = None
        if self._supports_mtp:
            mtp_row = QWidget()
            mtp_hbox = QHBoxLayout(mtp_row)
            mtp_hbox.setContentsMargins(0, 0, 0, 0)
            self.mtp_chk = QCheckBox(tr("models.cfg_mtp_enable"))
            self.mtp_chk.setChecked(bool(cfg.get("mtp_enabled", True)))
            mtp_hbox.addWidget(self.mtp_chk)
            mtp_hbox.addWidget(QLabel(tr("models.cfg_mtp_draft")))
            self.spec_draft_spin = QSpinBox()
            self.spec_draft_spin.setRange(0, 16)
            self.spec_draft_spin.setValue(min(int(cfg.get("spec_draft_max") or 1), 16))
            mtp_hbox.addWidget(self.spec_draft_spin)
            mtp_hbox.addStretch()
            form.addRow(tr("models.cfg_mtp"), mtp_row)

            # MTP rollback window (1 + draft-max) must fit the micro-batch, so
            # batch/ubatch need a dynamic floor of draft-max + 2.
            self.mtp_chk.toggled.connect(self._sync_batch_limits)
            self.spec_draft_spin.valueChanged.connect(self._sync_batch_limits)

        self._sync_batch_limits()

        # 常驻：与决策模型同一条豁免路。路由小模型没有 decision_type 这个 GGUF
        # 键，身份不能押在文件格式上，所以这里给一个按角色勾选的标记。
        self.resident_chk = QCheckBox(tr("models.cfg_resident_text"))
        self.resident_chk.setChecked(bool(cfg.get("resident")))
        self.resident_chk.setToolTip(tr("models.cfg_resident_tip"))
        form.addRow(tr("models.cfg_resident"), self.resident_chk)

        # state note
        note = QLabel(tr("models.cfg_saved_note") if self._saved else tr("models.cfg_unsaved_note"))
        note.setObjectName("subtitle")
        note.setWordWrap(True)
        form.addRow("", note)

        btns = QHBoxLayout()
        self.save_btn = QPushButton(tr("models.cfg_save"))
        self.save_btn.setObjectName("primary")
        self.save_btn.clicked.connect(self._save)
        btns.addWidget(self.save_btn)

        self.save_load_btn = QPushButton(tr("models.cfg_save_load"))
        self.save_load_btn.clicked.connect(self._save_and_load)
        btns.addWidget(self.save_load_btn)

        self.reset_btn = QPushButton(tr("models.cfg_reset"))
        self.reset_btn.clicked.connect(self._reset)
        btns.addWidget(self.reset_btn)

        cancel = QPushButton(tr("models.cfg_cancel"))
        cancel.clicked.connect(self.reject)
        btns.addWidget(cancel)
        btns.addStretch()
        form.addRow("", btns)

    def _sync_batch_limits(self, *_args):
        """Enforce engine batch constraints: ubatch <= batch, and with MTP on,
        both must be >= spec_draft_max + 2 (rollback window 1 + draft-max).

        -ub 的 -1（自动）要一直可选，所以最小值固定 -1；draft 下限只约束
        手填的正数值 —— 否则勾上 MTP 就把"自动"这条路挤掉了。
        """
        mtp_on = bool(self.mtp_chk and self.mtp_chk.isChecked())
        draft = self.spec_draft_spin.value() if self.spec_draft_spin else 1
        floor = max(3, draft + 2) if mtp_on else 8
        self.ubatch_spin.setMinimum(-1)
        self.batch_spin.setMinimum(floor)
        self.ubatch_spin.setMaximum(max(floor, self.batch_spin.value()))
        if 0 < self.ubatch_spin.value() < floor:
            self.ubatch_spin.setValue(floor)
        if self.batch_spin.value() < self.ubatch_spin.value():
            self.batch_spin.setValue(self.ubatch_spin.value())

    def _sync_parallel_limit(self, *_args):
        """Cap parallel slots by a VRAM estimate for this model + current ctx
        + KV cache quant, and surface the reason (LM Studio style)."""
        try:
            from lmloader.engine.router import estimate_max_parallel
            model = self._model_dict
            est = estimate_max_parallel(model, self._values(), self._vram_total_mb)
        except Exception:
            est = 8
        est = max(1, min(8, est))
        self.parallel_spin.setMaximum(est)
        if self.parallel_spin.value() > est:
            self.parallel_spin.setValue(est)
        if self._vram_total_mb:
            self.parallel_hint.setText(tr("models.cfg_parallel_hint").format(n=est))
        else:
            self.parallel_hint.setText("")

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        f = QFont()
        f.setBold(True)
        lbl.setFont(f)
        lbl.setContentsMargins(0, 6, 0, 0)
        return lbl

    def _values(self) -> dict:
        vals = {
            "ctx_size": self.ctx_spin.value(),
            "n_gpu_layers": -1 if self.gpu_auto_chk.isChecked() else self.gpu_spin.value(),
            "threads": self.threads_spin.value(),
            "parallel": self.parallel_spin.value(),
            "flash_attn": self.flash_chk.isChecked(),
            "cache_type_k": self.kv_k_combo.currentData(),
            "cache_type_v": self.kv_v_combo.currentData(),
            "batch_size": self.batch_spin.value(),
            "ubatch_size": self.ubatch_spin.value(),
            "resident": self.resident_chk.isChecked(),
        }
        if self._supports_mtp and self.mtp_chk is not None:
            vals["mtp_enabled"] = self.mtp_chk.isChecked()
            vals["spec_draft_max"] = self.spec_draft_spin.value()
        else:
            vals["mtp_enabled"] = True
            vals["spec_draft_max"] = 1
        return vals

    def _save(self):
        self.save_btn.setEnabled(False)

        def do_save():
            return self.api.save_model_run_config(self.model_name, self._values())

        def on_result(_r):
            self._saved = True
            self.save_btn.setEnabled(True)
            QMessageBox.information(self, tr("models.cfg_saved_title"), tr("models.cfg_saved_msg"))
            self.accept()

        def on_error(err):
            self.save_btn.setEnabled(True)
            QMessageBox.critical(self, tr("models.error_title"), tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_save, on_result, on_error)
        self._t = t

    def _save_and_load(self):
        self.save_load_btn.setEnabled(False)

        def do_both():
            self.api.save_model_run_config(self.model_name, self._values())
            return self.api.load_model(self.model_name)

        def on_result(_r):
            self.accept()

        def on_error(err):
            self.save_load_btn.setEnabled(True)
            QMessageBox.critical(self, tr("models.error_title"), tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_both, on_result, on_error)
        self._t = t

    def _reset(self):
        def do_reset():
            return self.api.delete_model_run_config(self.model_name)

        def on_result(_r):
            QMessageBox.information(self, tr("models.cfg_reset_title"), tr("models.cfg_reset_msg"))
            self.accept()

        def on_error(err):
            QMessageBox.critical(self, tr("models.error_title"), tr("models.error_prefix").format(err=err))

        t = run_in_thread(do_reset, on_result, on_error)
        self._t = t
