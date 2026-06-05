"""数据质量检查 — 一键生成报告，5项必检 + 红黄绿信号灯。

规范：
- 红灯（阻断）：阻止直接下载结论，强制弹窗提示
- 黄灯（建议关注）：不阻断但标注
- 绿灯（通过）：无异常
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st


# ═══════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════

@dataclass
class QualityCheckItem:
    """单项检查结果。"""
    name: str                      # 检查项名称
    status: str                    # "green" | "yellow" | "red"
    value: str                     # 主指标值
    detail: str                    # 详细说明
    threshold: str = ""            # 判断阈值


@dataclass
class QualityReport:
    """完整数据质量报告。"""
    items: List[QualityCheckItem] = field(default_factory=list)
    has_red: bool = False
    has_yellow: bool = False
    overall_status: str = "green"  # "green" | "yellow" | "red"
    summary: str = ""

    @property
    def blocked(self) -> bool:
        """是否有红灯阻断项。"""
        return self.has_red


# ═══════════════════════════════════════════
# 5 项检查
# ═══════════════════════════════════════════

def _check_sample_size(
    df: pd.DataFrame,
    expected_per_group: Optional[int],
    version_col: str,
) -> QualityCheckItem:
    """检查1：样本量一致性。"""
    n_ctrl = int((df[version_col] == "对照组").sum())
    n_treat = int((df[version_col] == "实验组").sum())
    actual = n_ctrl + n_treat

    if expected_per_group is None:
        return QualityCheckItem(
            name="样本量一致性",
            status="green",
            value=f"对照组 {n_ctrl} / 实验组 {n_treat}",
            detail="无预期样本量可比对，仅展示实际值。",
            threshold="—",
        )

    expected_total = expected_per_group * 2
    diff_pct = abs(actual - expected_total) / max(expected_total, 1) * 100

    if actual < expected_total * 0.9:
        return QualityCheckItem(
            name="样本量一致性",
            status="red",
            value=f"实际 {actual:,} vs 预期 {expected_total:,}（仅 {actual/max(expected_total,1)*100:.0f}%）",
            detail="实际样本量不足预期的 90%，分析结果可能不可靠。请检查数据采集或延长实验周期。",
            threshold="实际 < 预期×90% 红灯",
        )
    elif actual < expected_total * 0.95:
        return QualityCheckItem(
            name="样本量一致性",
            status="yellow",
            value=f"实际 {actual:,} vs 预期 {expected_total:,}（仅 {actual/max(expected_total,1)*100:.0f}%）",
            detail="实际样本量在预期的 90%~95% 之间，建议关注或延长实验周期。",
            threshold="实际在 预期×90%~95% 黄灯",
        )
    return QualityCheckItem(
        name="样本量一致性",
        status="green",
        value=f"实际 {actual:,} vs 预期 {expected_total:,}（{actual/max(expected_total,1)*100:.0f}%）",
        detail="实际样本量满足或超过预期。",
        threshold="实际 ≥ 预期×95% 绿灯",
    )


def _check_traffic_contamination(
    df: pd.DataFrame,
    version_col: str,
) -> QualityCheckItem:
    """检查2：分流污染 — 用户跨组检测。"""
    id_col = "user_id" if "user_id" in df.columns else (
        "unit_id" if "unit_id" in df.columns else None
    )
    if id_col is None:
        return QualityCheckItem(
            name="分流污染",
            status="green",
            value="—",
            detail="数据中无 user_id/unit_id 列，跳过跨组检测。",
            threshold="—",
        )

    user_groups = df.groupby(id_col)[version_col].nunique()
    contaminated = (user_groups > 1).sum()
    if contaminated > 0:
        return QualityCheckItem(
            name="分流污染",
            status="red",
            value=f"{contaminated} 个用户跨组",
            detail=(
                f"发现 {contaminated} 个用户同时出现在多个实验组中，"
                "判定为分流污染。请修复分流逻辑或剔除跨组用户后重算。"
            ),
            threshold="存在任意跨组 → 红灯阻断",
        )
    return QualityCheckItem(
        name="分流污染",
        status="green",
        value="无跨组用户",
        detail="所有用户仅在单一实验组中出现，分流正常。",
        threshold="无跨组 → 绿灯",
    )


def _check_event_anomaly(
    df: pd.DataFrame,
    metric_col: str,
    version_col: str,
) -> QualityCheckItem:
    """检查3：埋点重复/漏报 — 人均事件数异常（仅业务唯一事件）。

    判定逻辑：人均事件数 > 99.9% 分位数的用户占比：
      - >1%  → 红灯
      - 0.1~1% → 黄灯
      - <0.1% → 绿灯
    """
    user_col = "user_id" if "user_id" in df.columns else (
        "unit_id" if "unit_id" in df.columns else None
    )
    if user_col is None or metric_col not in df.columns:
        return QualityCheckItem(
            name="埋点重复/漏报",
            status="green",
            value="—",
            detail="缺少 user_id 或指标列，跳过此项检查。",
            threshold="—",
        )

    # 人均事件数
    per_user = df.groupby(user_col)[metric_col].count()
    threshold_999 = np.percentile(per_user.values, 99.9)
    anomaly_ratio = (per_user > threshold_999).mean()

    anomaly_pct = anomaly_ratio * 100
    if anomaly_pct > 1:
        return QualityCheckItem(
            name="埋点重复/漏报",
            status="red",
            value=f"异常用户占比 {anomaly_pct:.2f}%",
            detail=(
                f"人均事件数 > P99.9（{threshold_999:.1f}）的用户占 {anomaly_pct:.2f}%。"
                "可能存在埋点重复上报或刷量行为，建议排查。"
            ),
            threshold="占比 >1% 红灯",
        )
    elif anomaly_pct > 0.1:
        return QualityCheckItem(
            name="埋点重复/漏报",
            status="yellow",
            value=f"异常用户占比 {anomaly_pct:.2f}%",
            detail=f"异常用户占比 0.1%~1%，建议关注。",
            threshold="占比 0.1%~1% 黄灯",
        )
    return QualityCheckItem(
        name="埋点重复/漏报",
        status="green",
        value=f"异常用户占比 {anomaly_pct:.2f}%",
        detail="人均事件数分布正常。",
        threshold="占比 <0.1% 绿灯",
    )


def _check_missing_rate(
    df: pd.DataFrame,
    metric_col: str,
    version_col: str,
) -> QualityCheckItem:
    """检查4：缺失率 + 组间差异。"""
    ctrl_mask = df[version_col] == "对照组"
    treat_mask = df[version_col] == "实验组"

    overall_missing = df[metric_col].isna().mean() * 100
    ctrl_missing = df.loc[ctrl_mask, metric_col].isna().mean() * 100 if ctrl_mask.any() else 0
    treat_missing = df.loc[treat_mask, metric_col].isna().mean() * 100 if treat_mask.any() else 0
    group_diff = abs(ctrl_missing - treat_missing)

    if overall_missing > 20 or group_diff > 10:
        return QualityCheckItem(
            name="缺失率",
            status="red",
            value=f"整体 {overall_missing:.1f}%（对照组 {ctrl_missing:.1f}% / 实验组 {treat_missing:.1f}%）",
            detail=(
                f"缺失率{'超过 20%' if overall_missing > 20 else f'组间差异 {group_diff:.1f}% 超过 10%'}，"
                "数据质量存疑，建议排查数据采集或清洗流程。"
            ),
            threshold="缺失率>20% 或组间差异>10% 红灯",
        )
    elif overall_missing > 10 or group_diff > 5:
        return QualityCheckItem(
            name="缺失率",
            status="yellow",
            value=f"整体 {overall_missing:.1f}%（对照组 {ctrl_missing:.1f}% / 实验组 {treat_missing:.1f}%）",
            detail="缺失率或组间差异偏高，建议关注。",
            threshold="缺失率 10%~20% 或组间差异 5%~10% 黄灯",
        )
    return QualityCheckItem(
        name="缺失率",
        status="green",
        value=f"整体 {overall_missing:.1f}%（组间差异 {group_diff:.1f}%）",
        detail="缺失率低且组间均衡。",
        threshold="缺失率<10%且组间差异<5% 绿灯",
    )


def _check_extreme_values(
    df: pd.DataFrame,
    metric_col: str,
    version_col: str,
    is_mean_metric: bool,
) -> QualityCheckItem:
    """检查5：极端值（均值指标必检，比率指标可跳过）。"""
    if not is_mean_metric:
        return QualityCheckItem(
            name="极端值",
            status="green",
            value="—",
            detail="比率类指标跳过极端值检查。",
            threshold="仅均值指标执行",
        )

    vals = df[metric_col].dropna().values
    if len(vals) == 0:
        return QualityCheckItem(
            name="极端值",
            status="green",
            value="—",
            detail="无有效数据。",
            threshold="—",
        )

    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if std == 0:
        return QualityCheckItem(
            name="极端值",
            status="green",
            value="标准差为 0",
            detail="数据无变异，不适用极端值检查。",
            threshold="—",
        )

    lower = mean - 5 * std
    upper = mean + 5 * std
    extreme_ratio = ((vals < lower) | (vals > upper)).mean() * 100

    if extreme_ratio >= 5:
        return QualityCheckItem(
            name="极端值",
            status="red",
            value=f"极端值占比 {extreme_ratio:.1f}%",
            detail=(
                f"超出均值 ±5σ（[{lower:.2f}, {upper:.2f}]）的值占 {extreme_ratio:.1f}%。"
                "极端值可能严重扭曲均值检验结果，建议缩尾或剔除后重算。"
            ),
            threshold="占比 >5% 红灯",
        )
    elif extreme_ratio >= 1:
        return QualityCheckItem(
            name="极端值",
            status="yellow",
            value=f"极端值占比 {extreme_ratio:.1f}%",
            detail=f"极端值占比 1%~5%，建议关注。",
            threshold="占比 1%~5% 黄灯",
        )
    return QualityCheckItem(
        name="极端值",
        status="green",
        value=f"极端值占比 {extreme_ratio:.1f}%",
        detail="极端值占比在正常范围内。",
        threshold="占比 <1% 绿灯",
    )


# ═══════════════════════════════════════════
# 一键生成报告
# ═══════════════════════════════════════════

def run_data_quality_check(
    df: pd.DataFrame,
    *,
    metric_col: str = "metric_value",
    version_col: str = "version",
    is_mean_metric: bool = True,
    expected_per_group: Optional[int] = None,
) -> QualityReport:
    """对实验数据执行全部 5 项质量检查。

    Args:
        df: 实验数据
        metric_col: 指标列名
        version_col: 版本列名
        is_mean_metric: True=均值指标（执行极端值检查），False=比率指标（跳过）
        expected_per_group: 预期每组样本量（None 则跳过比对）

    Returns:
        QualityReport
    """
    items = [
        _check_sample_size(df, expected_per_group, version_col),
        _check_traffic_contamination(df, version_col),
        _check_event_anomaly(df, metric_col, version_col),
        _check_missing_rate(df, metric_col, version_col),
        _check_extreme_values(df, metric_col, version_col, is_mean_metric),
    ]

    has_red = any(item.status == "red" for item in items)
    has_yellow = any(item.status == "yellow" for item in items)

    if has_red:
        overall = "red"
        summary = f"{sum(1 for i in items if i.status == 'red')} 项红灯，建议修复后重新分析。"
    elif has_yellow:
        overall = "yellow"
        summary = f"{sum(1 for i in items if i.status == 'yellow')} 项黄灯，分析可继续但请关注。"
    else:
        overall = "green"
        summary = "全部 5 项检查通过，数据质量良好。"

    return QualityReport(
        items=items,
        has_red=has_red,
        has_yellow=has_yellow,
        overall_status=overall,
        summary=summary,
    )


# ═══════════════════════════════════════════
# Streamlit 渲染
# ═══════════════════════════════════════════

_STATUS_ICONS = {"green": "✅", "yellow": "⚠️", "red": "🔴"}
_STATUS_LABELS = {"green": "通过", "yellow": "关注", "red": "阻断"}


def render_quality_report(report: QualityReport) -> None:
    """在 Streamlit 中渲染数据质量报告。"""
    # 顶部总结
    if report.overall_status == "red":
        st.error(f"🔴 **数据质量：存在阻断项** — {report.summary}")
    elif report.overall_status == "yellow":
        st.warning(f"⚠️ **数据质量：建议关注** — {report.summary}")
    else:
        st.success(f"✅ **数据质量：全部通过** — {report.summary}")

    # 明细卡片
    for item in report.items:
        bg = {"green": "#ECFDF3", "yellow": "#FFFAEB", "red": "#FEF3F2"}[item.status]
        border = {"green": "#12B76A", "yellow": "#F79009", "red": "#F04438"}[item.status]
        st.markdown(
            f'<div style="border-left:4px solid {border};background:{bg};'
            f'border-radius:0.5rem;padding:0.65rem 0.85rem;margin:0.35rem 0;">'
            f'<p style="margin:0;font-weight:600;font-size:0.9rem;">'
            f'{_STATUS_ICONS[item.status]} {item.name} · '
            f'<span style="color:{border};">{_STATUS_LABELS[item.status]}</span>'
            f'</p>'
            f'<p style="margin:0.2rem 0 0 0;font-size:0.82rem;color:#475467;">'
            f'{item.detail}</p>'
            f'<p style="margin:0.1rem 0 0 0;font-size:0.78rem;color:#98A2B3;">'
            f'指标值：{item.value}　|　阈值：{item.threshold}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 阻断提示
    if report.blocked:
        st.markdown("---")
        st.error(
            "🚫 **存在红灯阻断项，统计结论可能不可靠。**"
            ' 建议修复数据质量问题后重新分析，或确认已知风险并标记结论为"仅供参考"。'
        )
