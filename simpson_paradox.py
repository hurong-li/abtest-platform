"""辛普森悖论检测：分组分析 + 方向一致性检查 + 森林图。

检测逻辑：
1. 确定分组维度（优先使用分流中的分层维度，否则按用户 ID 哈希分桶）
2. 在每个分组内运行与整体相同的统计检验
3. 检查各分组效应方向是否与整体一致
4. 出现方向反转时标记辛普森悖论风险
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from ab_inference import (
    INFERENCE_METHOD_MAP,
    _bootstrap_diff_ci,
    _proportion_z_test,
    _welch_t,
    detect_inference_type,
    recommend_method,
)

N_SUBGROUPS = 5  # 默认分组数


@dataclass
class SubgroupResult:
    """单个分组分析结果。"""
    label: str
    n_control: int
    n_treatment: int
    control_value: float
    treatment_value: float
    diff: float
    p_value: float
    ci_low: float
    ci_high: float
    direction: str  # "positive" | "negative" | "neutral"


@dataclass
class SimpsonCheckResult:
    """辛普森悖论检查完整结果。"""
    overall_diff: float
    overall_direction: str
    overall_p_value: float
    subgroup_dimension: str
    subgroups: List[SubgroupResult] = field(default_factory=list)
    reversed_subgroups: List[str] = field(default_factory=list)
    paradox_detected: bool = False
    warning_level: str = "none"  # "none" | "caution" | "warning"


# ═══════════════════════════════════════════
# 分组维度确定
# ═══════════════════════════════════════════

def _resolve_subgroup_column(df: pd.DataFrame) -> Optional[str]:
    """尝试从 DataFrame 中找到可用的分组列。"""
    # 优先：分层分流列
    for col in ["user_level", "city", "user_type", "device_type", "channel"]:
        if col in df.columns:
            return col
    return None


def _create_hash_subgroups(df: pd.DataFrame, n_groups: int = N_SUBGROUPS) -> pd.Series:
    """按用户 ID 哈希创建确定性分组。"""
    id_col = "user_id" if "user_id" in df.columns else (
        "unit_id" if "unit_id" in df.columns else None
    )
    if id_col is None:
        return pd.Series(np.arange(len(df)) % n_groups, index=df.index)

    def _hash_bucket(uid: Any) -> int:
        key = str(uid)
        return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % n_groups

    return df[id_col].apply(_hash_bucket)


# ═══════════════════════════════════════════
# 核心检测逻辑
# ═══════════════════════════════════════════

def run_simpson_paradox_check(
    df: pd.DataFrame,
    *,
    metric_col: str = "metric_value",
    version_col: str = "version",
    is_proportion: bool = False,
    alpha: float = 0.05,
    inference_type: str = "continuous_normal",
    test_method: str = "welch_t",
    n_subgroups: int = N_SUBGROUPS,
) -> SimpsonCheckResult:
    """对决策指标执行辛普森悖论检测。

    Args:
        df: 实验数据，需含 version 列和 metric 列
        metric_col: 指标列名
        version_col: 版本列名（含 '对照组' / '实验组'）
        is_proportion: 是否比例类指标
        alpha: 显著性水平
        inference_type: 推断类型
        test_method: 检验方法
        n_subgroups: 分组数（仅在使用哈希分桶时生效）

    Returns:
        SimpsonCheckResult
    """
    # ---- 选取对照组/实验组 ----
    normed = _normalize_version_column(df, version_col)
    ctrl = normed[normed[version_col] == "对照组"][metric_col].dropna().values
    treat = normed[normed[version_col] == "实验组"][metric_col].dropna().values

    # 整体效应
    overall = _run_test(ctrl, treat, is_proportion, inference_type, test_method, alpha)
    overall_diff = float(treat.mean() - ctrl.mean())
    overall_dir = _direction(overall_diff)

    # 确定分组
    sub_col = _resolve_subgroup_column(df)
    if not sub_col:
        # 无分层维度时跳过检测，返回空结果
        return SimpsonCheckResult(
            overall_diff=overall_diff,
            overall_direction=overall_dir,
            overall_p_value=overall[0],
            subgroup_dimension="未启用分层分流",
        )
    group_series = df[sub_col].astype(str)
    sub_labels_set = sorted(set(group_series.dropna().unique()))
    sub_labels = {v: v for v in sub_labels_set}

    # 逐组分析
    subgroups: List[SubgroupResult] = []
    reversed_groups: List[str] = []

    for key, label in sorted(sub_labels.items(), key=lambda x: str(x[0])):
        mask = group_series == key
        sub_df = normed[mask]
        sc = sub_df[sub_df[version_col] == "对照组"][metric_col].dropna().values
        st_vals = sub_df[sub_df[version_col] == "实验组"][metric_col].dropna().values

        if len(sc) < 5 or len(st_vals) < 5:
            continue  # 样本太小跳过

        result = _run_test(sc, st_vals, is_proportion, inference_type, test_method, alpha)
        diff = float(st_vals.mean() - sc.mean())
        dr = _direction(diff)
        label_str = str(label)

        subgroups.append(SubgroupResult(
            label=label_str,
            n_control=len(sc),
            n_treatment=len(st_vals),
            control_value=float(sc.mean()),
            treatment_value=float(st_vals.mean()),
            diff=diff,
            p_value=result[0],
            ci_low=result[3],
            ci_high=result[4],
            direction=dr,
        ))

        # 方向反转检测
        if overall_dir != "neutral" and dr != "neutral" and dr != overall_dir:
            reversed_groups.append(label_str)

    paradox_detected = len(reversed_groups) > 0

    if paradox_detected and len(reversed_groups) >= len(subgroups) / 3:
        warning_level = "warning"
    elif paradox_detected:
        warning_level = "caution"
    else:
        warning_level = "none"

    return SimpsonCheckResult(
        overall_diff=overall_diff,
        overall_direction=overall_dir,
        overall_p_value=overall[0],
        subgroup_dimension=sub_col or f"用户哈希分桶（{n_subgroups}组）",
        subgroups=subgroups,
        reversed_subgroups=reversed_groups,
        paradox_detected=paradox_detected,
        warning_level=warning_level,
    )


# ═══════════════════════════════════════════
# 辅助
# ═══════════════════════════════════════════

VERSION_ALIASES = {
    "对照组": "对照组", "control": "对照组", "a": "对照组", "0": "对照组",
    "实验组": "实验组", "treatment": "实验组", "b": "实验组", "1": "实验组",
}


def _normalize_version_column(df: pd.DataFrame, version_col: str) -> pd.DataFrame:
    """标准化 version 列，确保只有 对照组 / 实验组。"""
    out = df.copy()
    out[version_col] = out[version_col].apply(
        lambda v: VERSION_ALIASES.get(str(v).strip().lower(), None)
        if pd.notna(v) and str(v).strip().lower() not in ("none", "nan", "")
        else None
    )
    return out.dropna(subset=[version_col])


def _run_test(
    c: np.ndarray, t: np.ndarray,
    is_proportion: bool, inference_type: str, test_method: str, alpha: float,
) -> Tuple[float, float, float, float, float]:
    """运行指定的统计检验，返回 (p, ctrl_val, treat_val, ci_low, ci_high)。"""
    if is_proportion or inference_type == "proportion":
        return _proportion_z_test(c, t, alpha)
    try:
        return _welch_t(c, t, alpha)
    except Exception:
        return _bootstrap_diff_ci(c, t, alpha, n_boot=500) + (float(c.mean()), float(t.mean()))


def _direction(diff: float, epsilon: float = 1e-8) -> str:
    if diff > epsilon:
        return "positive"
    if diff < -epsilon:
        return "negative"
    return "neutral"


# ═══════════════════════════════════════════
# 森林图
# ═══════════════════════════════════════════

def plot_simpson_forest(result: SimpsonCheckResult, *, metric_name: str = "") -> plt.Figure:
    """绘制分组森林图。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.font_manager import FontProperties

    # 找到可用中文字体
    fp = None
    for name in ("Hiragino Sans GB", "PingFang SC", "Arial Unicode MS",
                  "Heiti SC", "Songti SC", "STHeiti"):
        for f in font_manager.fontManager.ttflist:
            if f.name == name:
                fp = FontProperties(fname=f.fname, size=9)
                break
        if fp:
            break
    if fp is None:
        fp = FontProperties(size=9)

    fp_title = FontProperties(fname=fp.get_file(), size=13, weight="bold") if fp.get_file() else FontProperties(size=13, weight="bold")
    fp_label = FontProperties(fname=fp.get_file(), size=9) if fp.get_file() else FontProperties(size=9)

    rows = [("整体", result.overall_diff, result.overall_p_value,
             result.overall_diff - 0, result.overall_diff + 0)]
    for sg in result.subgroups:
        rows.append((sg.label, sg.diff, sg.p_value, sg.ci_low, sg.ci_high))

    n = len(rows)
    fig, ax = plt.subplots(figsize=(8, max(3, n * 0.6)))

    y_positions = list(range(n))
    diffs = [r[1] for r in rows]
    ci_lows = [r[1] - r[3] if i > 0 else r[3] for i, r in enumerate(rows)]
    ci_highs = [r[1] + r[4] if i > 0 else r[4] for i, r in enumerate(rows)]

    overall_color = "#175CD3"
    subgroup_color = "#475467"
    danger_color = "#F04438"

    for i in range(n):
        color = overall_color if i == 0 else (
            danger_color if rows[i][0] in result.reversed_subgroups else subgroup_color
        )
        ax.plot([ci_lows[i], ci_highs[i]], [i, i], color=color, linewidth=2)

    for i in range(n):
        color = overall_color if i == 0 else (
            danger_color if rows[i][0] in result.reversed_subgroups else subgroup_color
        )
        marker_size = 80 if i == 0 else 50
        ax.scatter(diffs[i], i, color=color, s=marker_size, zorder=5)

    ax.axvline(0, color="#D0D5DD", linestyle="--", linewidth=1)

    labels = [
        f"{rows[i][0]}" + (f"  p={rows[i][2]:.4f}" if i == 0 else "")
        for i in range(n)
    ]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontproperties=fp_label)

    title = f"辛普森悖论检测 · {metric_name}" if metric_name else "辛普森悖论检测"
    ax.set_title(title, fontproperties=fp_title, color="#101828")
    ax.set_xlabel("效应量 (实验组 − 对照组)", fontproperties=fp_label, color="#475467")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    return fig


# ═══════════════════════════════════════════
# Streamlit 渲染
# ═══════════════════════════════════════════

def render_simpson_paradox_section(check: SimpsonCheckResult, *, metric_name: str = "") -> None:
    """在 Streamlit 中渲染辛普森悖论检测结果。"""
    if not check.subgroups:
        if "未启用" in check.subgroup_dimension:
            st.info(
                "当前数据没有分层维度（如城市、用户类型等）。"
                "请先在 **分流设置** 中启用分层分流，再重新生成数据后进行检测。"
            )
        else:
            st.caption("样本不足以执行分组分析。")
        return

    # 标题 + 警告
    if check.warning_level == "warning":
        st.error(
            f"⚠️ **检测到辛普森悖论风险**：{len(check.reversed_subgroups)}/"
            f"{len(check.subgroups)} 个分组的效应方向与整体相反"
        )
        st.markdown(
            "**建议处理方式：**\n\n"
            "1. 检查反转分组是否样本量过小（< 50），小样本方向的波动可能是噪声\n"
            "2. 确认该分组是否有特殊业务含义（如新用户 vs 老用户、一线城市 vs 低线城市）\n"
            "3. 若反转分组样本充足且业务上合理，结论应标注为「效果存在人群异质性，不建议一刀切全量上线」\n"
            "4. 考虑按人群分桶上线，避免损害反转分组用户的体验"
        )
    elif check.warning_level == "caution":
        st.warning(
            f"⚡ **注意**：{len(check.reversed_subgroups)} 个分组出现方向反转"
        )
        st.caption(
            "反转分组样本可能较小或处于边界，建议检查该分组的样本量和效应量后再决策。"
        )
    else:
        st.success(
            f"✅ 所有 {len(check.subgroups)} 个分组效应方向与整体一致，未检测到辛普森悖论"
        )

    st.caption(f"分组维度：{check.subgroup_dimension}")
    if "哈希" in check.subgroup_dimension:
        st.caption(
            "当前使用用户 ID 哈希随机分桶，无业务含义。"
            "如需更有意义的拆分（如按城市、用户类型），请在 **分流设置** 中启用分层分流。"
        )

    # 森林图
    fig = plot_simpson_forest(check, metric_name=metric_name)
    st.pyplot(fig)
    plt.close(fig)

    # 分组明细表
    with st.expander("分组明细", expanded=False):
        rows = []
        for sg in check.subgroups:
            rows.append({
                "分组": sg.label,
                "对照组 N": sg.n_control,
                "实验组 N": sg.n_treatment,
                "对照组均值": f"{sg.control_value:.4f}",
                "实验组均值": f"{sg.treatment_value:.4f}",
                "效应量": f"{sg.diff:+.4f}",
                "p 值": f"{sg.p_value:.4f}",
                "方向": {"positive": "↑", "negative": "↓", "neutral": "—"}[sg.direction],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
