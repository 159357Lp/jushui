"""渲染模型卡的「格式」列，验证 .ninfer 显示成 NInfer 而不是 GGUF。

用法:
    QT_QPA_PLATFORM=offscreen py -3.12 _pydiag/format_label_shot_20261127.py <out.png>

GUI 进程还在跑着旧代码，不能靠它验证；这里用新代码离屏渲染同一张卡片，
把格式列那一格的文字直接读出来。
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from lmloader.gui.pages.models_card import ModelsCardMixin, model_format_text  # noqa: E402
from lmloader.gui.pages.models_geometry import LAYOUT_MODES  # noqa: E402


class FakePage(ModelsCardMixin):
    """只提供 _build_card 用到的那几个回调。"""

    def __init__(self):
        self._loaded_names = set()
        self._copy_model_name = lambda *a: None
        self._delete = lambda *a: None
        self._load = lambda *a: None
        self._unload = lambda *a: None
        self._toggle_vision = lambda *a: None
        self._open_config = lambda *a: None
        self._badge = lambda *a, **k: QLabel()


MODELS = [
    {
        "id": 83,
        "name": "Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf",
        "path": "D:/m/Qwen3.8-9B-distill-heretic_nvfp4_q4_k_m.gguf",
        "quantization": "NVFP4", "parameters": "9B", "architecture": "qwen35",
        "size": 4 * 1024 ** 3, "metadata": {"general.author": "x"},
    },
    {
        "id": 94,
        "name": "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
        "path": "D:/m/bonsai2.5 pq1/ninfer/Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
        "quantization": "PTQ1_0", "parameters": "27B", "architecture": "qwen35",
        "size": 6 * 1024 ** 3,
        # 真库里那条记录的 metadata：没有 format 键
        "metadata": {
            "architecture": "qwen35", "quantization": "PTQ1_0", "parameters": "27B",
            "context_length": 262144, "embedding_length": 5120,
            "vocab_size": 248320, "n_params": 28452676336,
            "engine": "ninfer", "ftype": "bf16+fp32+gguf_ptq1_0",
            "container": "ninfer-v3",
        },
    },
]


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "_pydiag/format_label_20261127.png"
    app = QApplication.instance() or QApplication([])
    page = FakePage()
    mode = LAYOUT_MODES[0]   # full：compact 模式下 fmt 列是隐藏的

    widgets = []
    for model in MODELS:
        card = page._build_card(model, {}, mode)
        widgets.append(card)
        labels = [w.text() for w in card.findChildren(QLabel)]
        print(f"{model['name'][:46]:48s} 格式列 = {model_format_text(model)!r}")
        print(f"    卡片上的标签: {labels}")

    # 截图（如果有输出路径）
    if out:
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        host = QWidget()
        lay = QVBoxLayout(host)
        for w in widgets:
            lay.addWidget(w)
        host.resize(900, 120)
        host.show()
        app.processEvents()
        pix = host.grab(QRect(0, 0, host.width(), host.height()))
        pix.save(out)
        print(f"\n截图: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
