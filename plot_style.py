"""Matplotlib 中文显示配置。"""

from __future__ import annotations

from matplotlib import font_manager, rcParams

_CJK_FONT_CANDIDATES = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Songti SC",
    "Heiti SC",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Micro Hei",
)

_CONFIGURED = False


def configure_matplotlib_cjk() -> None:
    """为 matplotlib 选择可用中文字体，避免图例/轴标签显示为方框。"""
    global _CONFIGURED
    if _CONFIGURED:
        return
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in _CJK_FONT_CANDIDATES:
        if name in available:
            rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break

    rcParams["axes.unicode_minus"] = False
    _CONFIGURED = True


# 导入时自动配置
configure_matplotlib_cjk()
