"""实验报告：A/B 结果摘要与最终决策。"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from ab_stats import (
    ab_business_metric_start_day_from_session,
    assign_experiment_day,
    assign_experiment_days_cumulative,
    north_star_metric_kind,
    planned_experiment_days,
)
import matplotlib.pyplot as plt
import numpy as np1
import pandas as pd
import streamlit as st


from rollout_simulation import change_type_detail_lines
from plot_style import configure_matplotlib_cjk

FINAL_DECISION_OPTIONS: List[Dict[str, str]] = [
    {
        "id": "full_rollout",
        "title": "推向全量",
        "icon": "🚀",
        "desc": "核心指标显著提升且护栏指标安全，建议全量上线",
        "accent": "#12B76A",
        "bg": "#ECFDF3",
    },
    {
        "id": "observe",
        "title": "继续观察",
        "icon": "👁",
        "desc": "结果不显著或数据波动较大，建议延长实验周期或扩大流量",
        "accent": "#667085",
        "bg": "#F2F4F7",
    },
    {
        "id": "stop",
        "title": "停止实验",
        "icon": "🛑",
        "desc": "护栏指标恶化或核心指标显著负向，建议停止实验并回滚",
        "accent": "#F04438",
        "bg": "#FEF3F2",
    },
]

DECISION_LABELS = {opt["id"]: opt["title"] for opt in FINAL_DECISION_OPTIONS}


def _north_star_name() -> Optional[str]:
    sample = st.session_state.get("sample_result") or {}
    name = st.session_state.get("north_star") or sample.get("north_star")
    if not name:
        return None
    text = str(name).strip()
    return text or None


def _experiment_days_for_trend() -> int:
    sample = st.session_state.get("sample_result") or {}
    if sample.get("experiment_days"):
        return int(sample["experiment_days"])
    hours = float(st.session_state.get("rollout_total_elapsed_hours", 0.0))
    if hours > 0:
        return max(7, int(math.ceil(hours / 24.0)) + 7)
    return int(st.session_state.get("ab_experiment_target_days") or 14)


def _gray_days_for_trend() -> int:
    return ab_business_metric_start_day_from_session(st.session_state)


def _north_star_kind(north_star: str) -> str:
    return north_star_metric_kind(north_star)


def _assign_experiment_day(user_id: Any, experiment_days: int) -> int:
    return assign_experiment_day(user_id, experiment_days)


def _trend_days_cap(experiment_days: int) -> int:
    status = st.session_state.get("ab_experiment_status")
    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    if status == "completed":
        return experiment_days
    if current > 0:
        return min(current, experiment_days)
    return experiment_days


def _resolve_metric_days(df: pd.DataFrame, experiment_days: int) -> pd.Series:
    for col in ("experiment_day", "day", "date", "dt", "timestamp"):
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            return series.fillna(1).astype(int).clip(1, experiment_days)
        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().any():
            origin = parsed.min()
            days = (parsed - origin).dt.days + 1
            return days.fillna(1).astype(int).clip(1, experiment_days)
    id_col = "user_id" if "user_id" in df.columns else "unit_id"
    if id_col not in df.columns:
        return pd.Series([1] * len(df), index=df.index)
    return assign_experiment_days_cumulative(df, experiment_days, id_col=id_col)


def _normalize_metric_group(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    key = str(val).strip().lower()
    if not key:
        return None
    aliases = {
        "对照组": "对照组",
        "control": "对照组",
        "a": "对照组",
        "0": "对照组",
        "实验组": "实验组",
        "treatment": "实验组",
        "b": "实验组",
        "1": "实验组",
    }
    if key in aliases:
        return aliases[key]
    text = str(val).strip()
    if "对照组" in text:
        return "对照组"
    if "实验组" in text:
        return "实验组"
    return aliases.get(key)


def _aggregate_north_star(values: pd.Series, *, kind: str) -> float:
    if values.empty:
        return float("nan")
    if kind == "rate":
        return float(values.mean() * 100.0)
    if kind in ("volume", "user_count"):
        return float(values.sum())
    return float(values.mean())


def _format_north_star_value(value: float, *, kind: str) -> str:
    if kind == "rate":
        return f"{value:.2f}%"
    if kind == "user_count":
        return f"{int(round(value)):,}"
    if kind == "volume":
        return f"{value:,.2f}"
    return f"{value:.2f}"


def _north_star_trend_is_daily(kind: str) -> bool:
    """成交总额等 volume 类按单日进组 GMV 展示，避免累计曲线单调上升。"""
    return kind == "volume"


def compute_north_star_trend_from_data(
    metric_df: pd.DataFrame,
    *,
    north_star: str,
    experiment_days: int,
    gray_days: int,
    value_col: str = "north_star_value",
    max_day: Optional[int] = None,
    version_col: str = "version",
) -> pd.DataFrame:
    """输出对照组/实验组北极星趋势；比例类为累计，GMV 等为单日。"""
    if value_col not in metric_df.columns:
        return pd.DataFrame()
    work = metric_df.dropna(subset=[value_col]).copy()
    if work.empty:
        return pd.DataFrame()

    experiment_days = max(1, experiment_days)
    gray_days = max(0, min(int(gray_days), experiment_days))
    last_day = min(experiment_days, max_day) if max_day else experiment_days
    work["_day"] = _resolve_metric_days(work, experiment_days)
    kind = _north_star_kind(north_star)
    daily_trend = _north_star_trend_is_daily(kind)

    if version_col in work.columns:
        work["_group"] = work[version_col].map(_normalize_metric_group)
        work = work[work["_group"].isin(["对照组", "实验组"])]
        if work.empty:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        for day in range(1, last_day + 1):
            if daily_trend:
                day_slice = work[work["_day"] == day]
            else:
                day_slice = work[work["_day"] <= day]
            if day_slice.empty:
                continue
            for group in ("对照组", "实验组"):
                group_vals = day_slice.loc[day_slice["_group"] == group, value_col]
                if group_vals.empty:
                    continue
                rows.append(
                    {
                        "day": day,
                        "date": f"第 {day} 天",
                        "phase": "灰度验证" if gray_days > 0 and day <= gray_days else "A/B 实验",
                        "group": group,
                        "value": (
                            int(round(_aggregate_north_star(group_vals, kind=kind)))
                            if kind == "user_count"
                            else round(_aggregate_north_star(group_vals, kind=kind), 2)
                        ),
                    }
                )
        return pd.DataFrame(rows)

    # 无分组列时降级：按进组日 cohort 单日合计（非 A/B 对比）
    if kind == "rate":
        daily = work.groupby("_day")[value_col].mean() * 100.0
    elif kind == "volume":
        daily = work.groupby("_day")[value_col].sum()
    else:
        daily = work.groupby("_day")[value_col].mean()

    rows = []
    for day in range(1, last_day + 1):
        if day not in daily.index:
            continue
        rows.append(
            {
                "day": day,
                "date": f"第 {day} 天",
                "phase": "灰度验证" if gray_days > 0 and day <= gray_days else "A/B 实验",
                "group": "全量",
                "value": round(float(daily.loc[day]), 2),
            }
        )
    return pd.DataFrame(rows)


def _north_star_display_unit(north_star: str) -> str:
    kind = _north_star_kind(north_star)
    if kind == "rate":
        return "%"
    if kind == "user_count":
        return " 人"
    return ""


def cache_north_star_trend_from_session() -> None:
    north = _north_star_name()
    metric_df = st.session_state.get("ab_metric_data")
    if not north or metric_df is None or "north_star_value" not in metric_df.columns:
        st.session_state.pop("ab_north_star_trend", None)
        return
    target_days = _experiment_days_for_trend()
    df = compute_north_star_trend_from_data(
        metric_df,
        north_star=north,
        experiment_days=target_days,
        gray_days=_gray_days_for_trend(),
        max_day=_trend_days_cap(target_days),
    )
    if df.empty:
        st.session_state.pop("ab_north_star_trend", None)
        return
    st.session_state.ab_north_star_trend = df.to_dict("records")


def render_north_star_trend_section() -> bool:
    north = _north_star_name()
    if not north:
        return False

    cached = st.session_state.get("ab_north_star_trend")
    if cached:
        trend_df = pd.DataFrame(cached)
    else:
        cache_north_star_trend_from_session()
        trend_df = pd.DataFrame(st.session_state.get("ab_north_star_trend") or [])

    if trend_df.empty:
        st.caption("暂无北极星指标明细，请在上传 CSV 中包含北极星列，或重新生成模拟数据。")
        return False

    unit = _north_star_display_unit(north)
    gray_days = _gray_days_for_trend()
    has_date_col = bool(st.session_state.get("ab_metric_data") is not None) and any(
        c in st.session_state.ab_metric_data.columns
        for c in ("experiment_day", "day", "date", "dt", "timestamp")
    )

    is_ab_trend = "group" in trend_df.columns and set(trend_df["group"].unique()) >= {"对照组", "实验组"}

    st.markdown(f"##### 北极星指标 · {north}")
    kind = _north_star_kind(north)
    daily_trend = _north_star_trend_is_daily(kind)
    user_count_note = (
        " 用户明细为 0/1（当月是否活跃），趋势图为各组累计活跃人数。"
        if kind == "user_count"
        else ""
    )
    volume_note = (
        " GMV/成交总额按**单日**进组用户汇总（非累计），便于观察组间日度差异。"
        if daily_trend
        else ""
    )
    if is_ab_trend:
        trend_scope = (
            "按实验日单日：第 N 天展示当日进组用户的对照组/实验组指标。"
            if daily_trend
            else "按实验日累计：第 N 天展示截至第 N 天已进入实验用户的对照组/实验组指标。"
        )
        gray_note = (
            f"虚线前为灰度期（前 {gray_days} 天）：业务指标不做组间对比，两组基线一致；"
            if gray_days > 0
            else ""
        )
        st.caption(
            trend_scope
            + ("含 CSV 日期列。" if has_date_col else "无日期列时按用户 ID 顺序模拟进组日。")
            + volume_note
            + user_count_note
            + gray_note
            + (" 虚线后为 A/B 实验阶段。" if gray_days > 0 else "")
        )
    else:
        st.caption(
            "数据缺少 version 分组列，暂按进组 cohort 单日聚合展示（非对照/实验对比）。"
            + ("含 CSV 日期列。" if has_date_col else "无日期列时按用户 ID 顺序模拟按日累计进组。")
        )

    configure_matplotlib_cjk()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    max_day = int(trend_df["day"].max())
    if gray_days > 0 and gray_days < max_day:
        ax.axvspan(
            gray_days + 0.5,
            max_day + 0.5,
            color="#EFF8FF",
            alpha=0.7,
            zorder=0,
        )
        ax.axvline(gray_days + 0.5, color="#1570EF", linestyle="--", linewidth=1.2, alpha=0.75)

    if is_ab_trend:
        palette = {"对照组": "#667085", "实验组": "#1570EF"}
        for group in ("对照组", "实验组"):
            sub = trend_df[trend_df["group"] == group].sort_values("day")
            if sub.empty:
                continue
            ax.plot(
                sub["day"],
                sub["value"],
                color=palette[group],
                linewidth=2.2,
                marker="o",
                markersize=4,
                label=group,
                zorder=2,
            )
    else:
        sub = trend_df.sort_values("day")
        ax.plot(
            sub["day"],
            sub["value"],
            color="#1570EF",
            linewidth=2.2,
            marker="o",
            markersize=4,
            label=north,
            zorder=2,
        )

    ax.set_xlabel("实验天数")
    if daily_trend:
        ylabel = f"当日{north}"
    elif unit.strip():
        ylabel = f"{north} ({unit.strip()})"
    else:
        ylabel = north
    ax.set_ylabel(ylabel)
    ax.set_title(f"北极星指标 · {north}", fontsize=11, pad=8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    if gray_days > 0 and gray_days < max_day:
        ax.text(
            gray_days + 0.6,
            trend_df["value"].max(),
            "A/B 阶段",
            fontsize=8,
            color="#175CD3",
            va="top",
        )
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    if is_ab_trend:
        last_day = int(trend_df["day"].max())
        end = trend_df[trend_df["day"] == last_day]
        control_end = float(end.loc[end["group"] == "对照组", "value"].iloc[0]) if (end["group"] == "对照组").any() else float("nan")
        treatment_end = float(end.loc[end["group"] == "实验组", "value"].iloc[0]) if (end["group"] == "实验组").any() else float("nan")
        delta = treatment_end - control_end
        c1, c2, c3 = st.columns(3)
        kind = _north_star_kind(north)
        period_label = "当日" if daily_trend else "累计"
        c1.metric(f"对照组（{period_label}）", _format_north_star_value(control_end, kind=kind))
        c2.metric(f"实验组（{period_label}）", _format_north_star_value(treatment_end, kind=kind))
        sign = "+" if delta >= 0 else "-"
        if kind == "user_count":
            c3.metric("组间差值", f"{sign}{int(round(abs(delta))):,} 人")
        elif kind == "volume":
            c3.metric("组间差值", f"{delta:+,.2f}")
        else:
            c3.metric("组间差值", f"{delta:+.2f}{unit}")
    else:
        sub = trend_df.sort_values("day")
        latest = float(sub["value"].iloc[-1])
        first = float(sub["value"].iloc[0])
        delta = latest - first
        c1, c2, c3 = st.columns(3)
        c1.metric("期初", f"{first:.2f}{unit}")
        c2.metric("期末", f"{latest:.2f}{unit}")
        c3.metric("整体变化", f"{delta:+.2f}{unit}")
    return True


def analysis_result_to_dict(result: Any) -> Dict[str, Any]:
    return {
        "metric_type": result.metric_type,
        "metric_name": result.metric_name,
        "n_control": result.n_control,
        "n_treatment": result.n_treatment,
        "control_value": result.control_value,
        "treatment_value": result.treatment_value,
        "abs_diff": result.abs_diff,
        "rel_diff_pct": result.rel_diff_pct,
        "p_value": result.p_value,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "control_ci_low": result.control_ci_low,
        "control_ci_high": result.control_ci_high,
        "treatment_ci_low": result.treatment_ci_low,
        "treatment_ci_high": result.treatment_ci_high,
        "alpha": result.alpha,
        "significant": result.significant,
        "conclusion": result.conclusion,
        "inference_type": getattr(result, "inference_type", ""),
        "inference_type_label": getattr(result, "inference_type_label", ""),
        "test_method": getattr(result, "test_method", ""),
        "test_method_label": getattr(result, "test_method_label", ""),
        "recommended_method": getattr(result, "recommended_method", ""),
        "recommended_method_label": getattr(result, "recommended_method_label", ""),
        "detection_summary": getattr(result, "detection_summary", ""),
        "test_statistic": getattr(result, "test_statistic", None),
        "test_statistic_label": getattr(result, "test_statistic_label", ""),
        "std_error": getattr(result, "std_error", None),
        "effect_size": getattr(result, "effect_size", None),
        "effect_size_label": getattr(result, "effect_size_label", ""),
    }


def _guardrail_has_icon(rows: List[Dict[str, Any]], icon: str) -> bool:
    for row in rows:
        status = str(row.get("状态", ""))
        if icon in status:
            return True
    return False


def format_diff_ci_range(ci_low: float, ci_high: float, *, is_prop: bool) -> str:
    unit = " pp" if is_prop else ""
    return f"{ci_low:+.2f} ~ {ci_high:+.2f}{unit}"


def _format_diff_ci(analysis: Dict[str, Any]) -> str:
    is_prop = analysis.get("metric_type") == "比例类"
    alpha = float(analysis.get("alpha", 0.05))
    ci_pct = int((1 - alpha) * 100)
    low = float(analysis.get("ci_low", 0.0))
    high = float(analysis.get("ci_high", 0.0))
    return f"差值 {ci_pct}% CI [{format_diff_ci_range(low, high, is_prop=is_prop)}]"


def _group_ci_from_analysis(analysis: Dict[str, Any]) -> Tuple[float, float, float, float] | None:
    """旧 session 无组别 CI 时，基于比例类指标近似补算。"""
    if analysis.get("metric_type") != "比例类":
        return None
    if all(
        analysis.get(k) is not None
        for k in (
            "control_ci_low",
            "control_ci_high",
            "treatment_ci_low",
            "treatment_ci_high",
        )
    ):
        return (
            float(analysis["control_ci_low"]),
            float(analysis["control_ci_high"]),
            float(analysis["treatment_ci_low"]),
            float(analysis["treatment_ci_high"]),
        )
    n_c = int(analysis.get("n_control") or 0)
    n_t = int(analysis.get("n_treatment") or 0)
    if n_c < 1 or n_t < 1:
        return None
    alpha = float(analysis.get("alpha", 0.05))
    z = stats.norm.ppf(1 - alpha / 2)
    p_c = float(analysis.get("control_value", 0.0)) / 100.0
    p_t = float(analysis.get("treatment_value", 0.0)) / 100.0
    se_c = (p_c * (1 - p_c) / n_c) ** 0.5
    se_t = (p_t * (1 - p_t) / n_t) ** 0.5
    return (
        (p_c - z * se_c) * 100,
        (p_c + z * se_c) * 100,
        (p_t - z * se_t) * 100,
        (p_t + z * se_t) * 100,
    )


def recommend_final_decision(
    analysis: Dict[str, Any],
    guardrail_rows: List[Dict[str, Any]],
) -> Tuple[str, str]:
    """返回 (推荐选项 id, 推荐理由)。"""
    p = float(analysis.get("p_value", 1.0))
    alpha = float(analysis.get("alpha", 0.05))
    sig = bool(analysis.get("significant", p < alpha))
    abs_diff = float(analysis.get("abs_diff", 0.0))
    positive = abs_diff > 0
    ci_low = float(analysis.get("ci_low", 0.0))
    ci_high = float(analysis.get("ci_high", 0.0))
    ci_positive = ci_low > 0
    ci_negative = ci_high < 0
    ci_text = _format_diff_ci(analysis)

    guard_fail = _guardrail_has_icon(guardrail_rows, "❌")
    guard_warn = _guardrail_has_icon(guardrail_rows, "⚠️")

    secondary_neg = [
        a for a in (st.session_state.get("ab_core_metrics_analyses") or [])
        if not a.get("is_decision_metric")
        and a.get("significant")
        and float(a.get("abs_diff", 0)) < 0
    ]
    secondary_neg_note = ""
    if secondary_neg:
        names = "、".join(str(a.get("metric_name", "—")) for a in secondary_neg)
        secondary_neg_note = f" 另有核心指标 **{names}** 显著负向，"

    if guard_fail or (sig and not positive) or ci_negative:
        reason = f"护栏指标超限或核心指标显著负向（{ci_text}），建议停止并回滚。"
        return "stop", reason

    if sig and positive and ci_positive and not guard_fail and not guard_warn:
        mde_readout = _design_mde_readout(analysis)
        if mde_readout and not mde_readout.get("meets_mde"):
            reason = (
                f"决策指标统计显著（{ci_text}），但观测效应 {mde_readout['observed_label']} "
                f"低于设计 MDE {mde_readout['mde_label']}，建议继续观察。"
            )
            return "observe", reason
        ns_readout = _north_star_alignment_readout(analysis)
        if ns_readout and not ns_readout.get("missing") and not ns_readout.get("aligned"):
            reason = (
                f"决策指标显著正向（{ci_text}），但北极星 **{ns_readout['north_star']}** "
                f"与决策方向不一致，建议继续观察。"
            )
            return "observe", reason
        if secondary_neg:
            reason = (
                f"决策指标显著正向（{ci_text}），但{secondary_neg_note}"
                "建议继续观察或评估业务影响后再全量。"
            )
            return "observe", reason
        reason = f"p = {p:.4f} < {alpha}，{ci_text} 不含 0，护栏指标正常，建议推向全量。"
        return "full_rollout", reason

    if sig and positive and guard_warn:
        reason = f"核心指标显著正向（{ci_text}），但护栏指标需关注，建议继续观察。"
        return "observe", reason

    if not sig or (ci_low <= 0 <= ci_high):
        reason = f"p = {p:.4f} ≥ {alpha} 或 {ci_text} 含 0，尚无足够证据，建议继续观察。"
        return "observe", reason

    return "observe", f"结果存在冲突信号（{ci_text}），建议继续观察。"


def _decision_card_html(opt: Dict[str, str], *, is_rec: bool, is_sel: bool) -> str:
    classes = "fd-card"
    if is_rec:
        classes += " fd-rec"
    if is_sel:
        classes += " fd-sel"
    rec_label = (
        '<div class="fd-rec-label">系统推荐</div>' if is_rec else ""
    )
    sel_label = (
        '<div class="fd-sel-label">✓ 已选择</div>' if is_sel else ""
    )
    return (
        f'<div class="{classes}" style="background:{opt["bg"]};">'
        f'<div class="fd-icon">{opt["icon"]}</div>'
        f'<div class="fd-title" style="color:{opt["accent"]};">{opt["title"]}</div>'
        f'<div class="fd-desc">{opt["desc"]}</div>'
        f"{rec_label}{sel_label}"
        f"</div>"
    )


def _inject_final_decision_css() -> None:
    st.markdown(
        """
        <style>
        .fd-card {
            border: 2px solid #EAECF0;
            border-radius: 12px;
            padding: 0.85rem 0.75rem 0.75rem;
            text-align: center;
            min-height: 148px;
            pointer-events: none;
            user-select: none;
        }
        .fd-card.fd-rec {
            border-color: #1570EF;
            box-shadow: 0 0 0 3px rgba(21, 112, 239, 0.18);
        }
        .fd-card.fd-sel:not(.fd-rec) {
            border-color: #344054;
            box-shadow: 0 0 0 2px rgba(52, 64, 84, 0.12);
        }
        .fd-icon {
            font-size: 1.6rem;
            line-height: 1;
            margin: 0.2rem 0 0.45rem;
        }
        .fd-title {
            font-weight: 600;
            font-size: 0.95rem;
            margin-bottom: 0.3rem;
        }
        .fd-desc {
            font-size: 0.72rem;
            color: #667085;
            line-height: 1.4;
        }
        .fd-rec-label {
            margin-top: 0.4rem;
            color: #1570EF;
            font-weight: 600;
            font-size: 0.72rem;
        }
        .fd-sel-label {
            margin-top: 0.35rem;
            color: #344054;
            font-weight: 600;
            font-size: 0.72rem;
        }
        [class*="st-key-final_pick_"] {
            margin-top: -148px !important;
            position: relative;
            z-index: 1;
        }
        [class*="st-key-final_pick_"] button {
            min-height: 148px;
            opacity: 0 !important;
            cursor: pointer;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            padding: 0 !important;
        }
        div[data-testid="column"]:has([class*="st-key-final_pick_"] button:hover) .fd-card {
            filter: brightness(0.97);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _core_metric_row_cells(item: Dict[str, Any]) -> Dict[str, str]:
    is_prop = item.get("metric_type") == "比例类"
    unit = "%" if is_prop else ""
    diff_unit = " pp" if is_prop else ""
    alpha = float(item.get("alpha", 0.05))
    ci_pct = int((1 - alpha) * 100)
    ci_low = float(item.get("ci_low", 0.0))
    ci_high = float(item.get("ci_high", 0.0))
    name = str(item.get("metric_name", "—"))
    if item.get("is_decision_metric"):
        name_cell = (
            f'<span style="color:#175CD3;font-weight:600;">{name}</span> '
            f'<span style="background:#EFF8FF;color:#175CD3;padding:1px 6px;'
            f'border-radius:4px;font-size:0.75rem;margin-left:4px;">决策指标</span>'
        )
    else:
        name_cell = name
    method = str(item.get("test_method_label") or "—")
    if (
        method != "—"
        and item.get("test_method")
        and item.get("test_method") == item.get("recommended_method")
    ):
        method = f"{method}（推荐）"
    return {
        "指标": name_cell,
        "对照组": f"{item.get('control_value', 0):.2f}{unit}",
        "实验组": f"{item.get('treatment_value', 0):.2f}{unit}",
        "p 值": f"{item.get('p_value', 0):.4f}",
        "绝对差异": f"{item.get('abs_diff', 0):+.2f}{diff_unit}",
        f"{ci_pct}% 置信区间": format_diff_ci_range(ci_low, ci_high, is_prop=is_prop),
        "检验方法": method,
        "显著": "是" if item.get("significant") else "否",
        "_is_decision": bool(item.get("is_decision_metric")),
    }


def _render_core_metrics_summary_table(analyses: List[Dict[str, Any]]) -> None:
    sorted_items = sorted(
        analyses,
        key=lambda x: (0 if x.get("is_decision_metric") else 1, str(x.get("metric_name", ""))),
    )
    rows = [_core_metric_row_cells(item) for item in sorted_items]
    if not rows:
        return

    ci_col = [k for k in rows[0].keys() if "置信区间" in k][0]
    headers = ["指标", "对照组", "实验组", "p 值", "绝对差异", ci_col, "检验方法", "显著"]

    thead = "".join(f"<th style='padding:8px 10px;border-bottom:1px solid #EAECF0;'>{h}</th>" for h in headers)
    body_rows = []
    for cells in rows:
        is_decision = cells.pop("_is_decision", False)
        row_style = ' style="background:#EFF8FF;"' if is_decision else ""
        tds = "".join(
            f"<td style='padding:8px 10px;border-bottom:1px solid #EAECF0;'>{cells[h]}</td>"
            for h in headers
        )
        body_rows.append(f"<tr{row_style}>{tds}</tr>")

    st.markdown(
        f"""
        <table style="width:100%;border-collapse:collapse;font-size:0.9rem;margin:0.5rem 0;">
        <thead><tr style="background:#F9FAFB;text-align:left;">{thead}</tr></thead>
        <tbody>{"".join(body_rows)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


def _design_mde_readout(analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """对比决策指标观测效应与实验设计 MDE（来自 core_metric）。"""
    core = st.session_state.get("core_metric") or {}
    if not core.get("name") or core.get("name") != analysis.get("metric_name"):
        core = core or {}
    is_prop = analysis.get("metric_type") == "比例类"
    observed = float(analysis.get("abs_diff", 0.0))
    p_val = analysis.get("p_value")
    sig = bool(analysis.get("significant"))
    sig_text = f"p = {p_val:.4f}（{'显著' if sig else '不显著'}）" if p_val is not None else ""
    if is_prop:
        mde = float(core.get("mde_pp") or 0.0)
        if mde <= 0:
            return None
        unit = "pp"
        mde_label = f"{mde:.2f} pp（绝对值）"
        observed_label = f"{observed:+.2f} pp"
        meets = abs(observed) >= mde
    else:
        mde = float(core.get("mde_abs") or 0.0)
        if mde <= 0:
            return None
        unit = ""
        mde_label = f"{mde:.2f}（绝对值）"
        observed_label = f"{observed:+.2f}"
        meets = abs(observed) >= mde

    if meets and sig and observed > 0:
        status, level = "达到设计 MDE 且统计显著", "success"
    elif meets and observed > 0:
        status, level = "效应量达到设计 MDE，但尚未统计显著", "info"
    elif sig and observed > 0:
        status, level = "统计显著，但效应量低于设计 MDE", "warning"
    elif sig and observed <= 0:
        status, level = "统计显著但方向为负", "error"
    else:
        status, level = f"观测效应绝对值未达 MDE（{abs(observed):.2f} < {mde:.2f}）", "warning"

    return {
        "mde_label": mde_label,
        "observed_label": observed_label,
        "meets_mde": meets,
        "status": status,
        "level": level,
        "metric_name": analysis.get("metric_name", "—"),
        "sig_text": sig_text,
    }


def _metric_df_through_current_day() -> pd.DataFrame:
    """与决策检验相同口径：截至当前实验天的累计进组样本。"""
    metric_df = st.session_state.get("ab_metric_data")
    if metric_df is None or getattr(metric_df, "empty", True):
        return pd.DataFrame()
    sample = st.session_state.get("sample_result") or {}
    target_days, _ = planned_experiment_days(sample)
    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    if current <= 0 and st.session_state.get("ab_experiment_status") == "completed":
        current = target_days
    if current <= 0:
        return pd.DataFrame()
    work = metric_df.copy()
    if "experiment_day" not in work.columns:
        work = work.assign(
            experiment_day=assign_experiment_days_cumulative(work, target_days)
        )
    return work[work["experiment_day"] <= current].copy()


def _north_star_alignment_readout(analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """对比决策指标与北极星（全实验累计样本、与决策同期）变化方向是否一致。"""
    north = _north_star_name()
    if not north:
        return None

    work = _metric_df_through_current_day()
    if work.empty or "north_star_value" not in work.columns:
        return {"north_star": north, "missing": True}

    if "version" not in work.columns:
        return {"north_star": north, "missing": True}

    work = work.dropna(subset=["north_star_value"]).copy()
    work["_group"] = work["version"].map(_normalize_metric_group)
    work = work[work["_group"].isin(["对照组", "实验组"])]
    if work.empty:
        return {"north_star": north, "missing": True}

    kind = _north_star_kind(north)
    c_vals = work.loc[work["_group"] == "对照组", "north_star_value"]
    t_vals = work.loc[work["_group"] == "实验组", "north_star_value"]
    if c_vals.empty or t_vals.empty:
        return {"north_star": north, "missing": True}

    control_v = _aggregate_north_star(c_vals, kind=kind)
    treatment_v = _aggregate_north_star(t_vals, kind=kind)
    ns_delta = treatment_v - control_v
    decision_delta = float(analysis.get("abs_diff", 0.0))

    if kind == "rate":
        delta_label = f"{ns_delta:+.2f} pp"
        c_label = _format_north_star_value(control_v, kind=kind)
        t_label = _format_north_star_value(treatment_v, kind=kind)
    elif kind == "user_count":
        delta_label = f"{int(round(ns_delta)):+,} 人"
        c_label = _format_north_star_value(control_v, kind=kind)
        t_label = _format_north_star_value(treatment_v, kind=kind)
    elif kind == "volume":
        delta_label = f"{ns_delta:+,.2f}"
        c_label = _format_north_star_value(control_v, kind=kind)
        t_label = _format_north_star_value(treatment_v, kind=kind)
    else:
        delta_label = f"{ns_delta:+.2f}"
        c_label = f"{control_v:.2f}"
        t_label = f"{treatment_v:.2f}"

    if ns_delta == 0 and decision_delta == 0:
        aligned = True
        status = "组间差均为 0"
        level = "info"
    elif ns_delta == 0 or decision_delta == 0:
        aligned = False
        status = "一方无组间差，方向无法对齐"
        level = "warning"
    else:
        aligned = (ns_delta > 0) == (decision_delta > 0)
        if aligned:
            status = "与决策指标同向（全样本组间差方向一致）"
            level = "success"
        else:
            status = "与决策指标反向，需评估业务整体影响"
            level = "warning"

    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    n_rows = len(work)
    period = f"截至第 {current} 天累计样本（n={n_rows:,}，与决策指标同期）"
    # 相对变化百分比
    rel_pct = (ns_delta / control_v * 100) if control_v and control_v != 0 else None
    rel_delta_label = f"{rel_pct:+.2f}%" if rel_pct is not None else None
    return {
        "north_star": north,
        "missing": False,
        "period": period,
        "control_label": c_label,
        "treatment_label": t_label,
        "delta_label": delta_label,
        "rel_delta_label": rel_delta_label,
        "aligned": aligned,
        "status": status,
        "level": level,
    }


def _render_mde_and_north_star_readout(analysis: Dict[str, Any]) -> None:
    mde = _design_mde_readout(analysis)
    ns = _north_star_alignment_readout(analysis)
    if not mde and (not ns or ns.get("missing")):
        return

    st.markdown("##### 效应 vs 设计 · 北极星同向")

    card_style = (
        "background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;"
        "padding:0.75rem 1rem;margin-bottom:0.75rem;"
    )

    # 卡片 1：决策指标 vs 设计 MDE
    if mde:
        mde_html = (
            f"<div style='{card_style}'>"
            f"<p style='margin:0 0 0.4rem;font-weight:600;color:#1E293B;'>"
            f"📋 决策指标 vs 设计 MDE</p>"
            f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
            f"设计 MDE：<b>{mde['mde_label']}</b></p>"
            f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
            f"观测效应：<b>{mde['observed_label']}</b></p>"
        )
        if mde.get("sig_text"):
            mde_html += (
                f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
                f"统计显著性：{mde['sig_text']}</p>"
            )
        mde_html += (
            f"<p style='margin:0;font-size:0.875rem;'>"
            f"判定：<b>{mde['status']}</b></p></div>"
        )
        st.markdown(mde_html, unsafe_allow_html=True)

    # 卡片 2：北极星同向检查
    if ns and not ns.get("missing"):
        ns_html = (
            f"<div style='{card_style}'>"
            f"<p style='margin:0 0 0.4rem;font-weight:600;color:#1E293B;'>"
            f"🧭 北极星同向检查</p>"
            f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
            f"北极星：<b>{ns['north_star']}</b>（{ns['period']}）</p>"
            f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
            f"对照组 {ns['control_label']} → 实验组 {ns['treatment_label']}</p>"
        )
        if ns.get("rel_delta_label"):
            ns_html += (
                f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
                f"组间差：<b>{ns['delta_label']}（{ns['rel_delta_label']}）</b></p>"
            )
        else:
            ns_html += (
                f"<p style='margin:0 0 0.15rem;font-size:0.875rem;color:#374151;'>"
                f"组间差：<b>{ns['delta_label']}</b></p>"
            )
        ns_icon = "✅" if ns["level"] == "success" else ("⚠️" if ns["level"] == "warning" else "ℹ️")
        ns_html += (
            f"<p style='margin:0;font-size:0.875rem;'>{ns_icon} {ns['status']}</p></div>"
        )
        st.markdown(ns_html, unsafe_allow_html=True)
    elif ns and ns.get("missing"):
        st.caption(f"暂无 **{ns['north_star']}** 趋势数据，请确保实验数据含北极星列。")

    # 卡片 3：线上实验 readout 惯例（脚注）
    st.markdown(
        f"<div style='{card_style}'>"
        "<small style='color:#6B7280;'>"
        "📊 <b>线上实验 readout 惯例</b><br>"
        "· <b>效应量级检查</b>：除 p 值外，需确认<b>观测效应</b>是否达到事前 <b>MDE</b>（最小可检测效应）。<br>"
        "· <b>北极星方向检查</b>：使用与决策指标<b>相同的累计样本</b>（非趋势图单日），避免日度波动误判。"
        "</small></div>",
        unsafe_allow_html=True,
    )


def _secondary_core_metrics_notes(analyses: List[Dict[str, Any]]) -> List[str]:
    """根据非决策核心指标检验结果生成解读说明。"""
    notes: List[str] = []
    alpha = 0.05
    for item in analyses:
        if item.get("is_decision_metric"):
            continue
        name = str(item.get("metric_name", "—"))
        sig = bool(item.get("significant"))
        diff = float(item.get("abs_diff", 0.0))
        p = float(item.get("p_value", 1.0))
        if not sig:
            notes.append(
                f"**{name}** 不显著（p = {p:.4f}）：暂无证据表明实验组与对照组不同，"
                "通常**不单独作为否决理由**；以决策指标与护栏为准。"
            )
        elif diff < 0:
            notes.append(
                f"**{name}** 显著负向（p = {p:.4f}，实验组低于对照组）："
                "需结合业务判断是否与决策指标冲突，必要时**继续观察**或评估是否停止。"
            )
        else:
            notes.append(
                f"**{name}** 显著正向（p = {p:.4f}）：与决策方向一致，可作为辅助支持证据。"
            )
    return notes


def _format_test_number(
    value: Any, *, fmt: str = ".4f", signed: bool = False
) -> str:
    if value is None:
        return "—"
    num = float(value)
    if signed:
        return format(num, fmt if fmt.startswith("+") else f"+{fmt}")
    return format(num, fmt)


def _render_test_flow_card_body(analysis: Dict[str, Any]) -> None:
    is_prop = analysis.get("metric_type") == "比例类"
    is_decision = bool(analysis.get("is_decision_metric"))
    name = str(analysis.get("metric_name", "—"))
    if is_decision:
        st.markdown(
            f'**{name}** '
            f'<span style="background:#EFF8FF;color:#175CD3;padding:1px 6px;'
            f'border-radius:4px;font-size:0.75rem;margin-left:4px;">决策指标</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f"**{name}**")

    method = str(analysis.get("test_method_label") or "—")
    rec_tag = ""
    if (
        analysis.get("test_method")
        and analysis.get("test_method") == analysis.get("recommended_method")
    ):
        rec_tag = "（推荐）"
    st.caption(
        f"推断类型：**{analysis.get('inference_type_label', '—')}** · "
        f"检验方法：**{method}**{rec_tag} · 来源：**指标配置**"
    )
    if analysis.get("detection_summary"):
        st.caption(analysis.get("detection_summary"))

    stat_label = str(analysis.get("test_statistic_label") or "检验统计量")
    effect_label = str(analysis.get("effect_size_label") or "效应量")
    effect_fmt = "+.3f" if is_prop else "+.4f"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(stat_label, _format_test_number(analysis.get("test_statistic")))
    c2.metric("p 值", _format_test_number(analysis.get("p_value")))
    c3.metric(
        effect_label,
        _format_test_number(analysis.get("effect_size"), fmt=effect_fmt, signed=True),
    )
    sig = bool(analysis.get("significant"))
    c4.metric("结论", "显著" if sig else "不显著")

    if sig:
        st.success(f"**解读：** {analysis.get('conclusion', '')}")
    else:
        st.info(f"**解读：** {analysis.get('conclusion', '')}")

    alpha = float(analysis.get("alpha", 0.05))
    ci_pct = int((1 - alpha) * 100)
    unit = "%" if is_prop else ""
    diff_unit = " pp" if is_prop else ""
    with st.expander("检验细节", expanded=False):
        detail_rows = [
            ("对照组样本量", f"{int(analysis.get('n_control', 0)):,}"),
            ("实验组样本量", f"{int(analysis.get('n_treatment', 0)):,}"),
            ("对照组观测值", f"{float(analysis.get('control_value', 0)):.2f}{unit}"),
            ("实验组观测值", f"{float(analysis.get('treatment_value', 0)):.2f}{unit}"),
            ("绝对差异", f"{float(analysis.get('abs_diff', 0)):+.2f}{diff_unit}"),
            ("相对差异", f"{float(analysis.get('rel_diff_pct', 0)):+.2f}%"),
            ("标准误", _format_test_number(analysis.get("std_error"), fmt=".6f")),
            (
                f"{ci_pct}% 置信区间（差值）",
                format_diff_ci_range(
                    float(analysis.get("ci_low", 0)),
                    float(analysis.get("ci_high", 0)),
                    is_prop=is_prop,
                ),
            ),
            ("显著性水平 α", f"{alpha:.2f}"),
        ]
        st.table(
            pd.DataFrame(detail_rows, columns=["项目", "数值"]).set_index("项目")
        )


def render_statistical_test_flow_section(analyses: List[Dict[str, Any]]) -> None:
    if not analyses:
        return

    st.markdown("##### 统计检验流程")
    st.caption(
        "检验方法自 **指标配置** 同步；下方展示各核心指标的统计量、效应量与结论。"
    )

    ordered = sorted(
        analyses,
        key=lambda x: (0 if x.get("is_decision_metric") else 1, str(x.get("metric_name", ""))),
    )

    for item in ordered:
        with st.container(border=True):
            _render_test_flow_card_body(item)

def render_statistical_analysis_sections(analysis: Dict[str, Any]) -> None:
    """统计检验步骤：检验流程卡片（摘要表在报告导出页）。"""
    analyses = st.session_state.get("ab_core_metrics_analyses") or [analysis]
    if not any(a.get("is_decision_metric") for a in analyses):
        analyses = [{**analysis, "is_decision_metric": True}]

    render_statistical_test_flow_section(analyses)


def _render_data_quality_section(analysis: Dict[str, Any], metric_df: pd.DataFrame) -> None:
    """统计检验页开头：数据质量检查。"""
    from data_quality import QualityReport, run_data_quality_check, render_quality_report

    core = st.session_state.get("core_metric") or {}
    core_type = core.get("type") or "比例类"
    is_mean = core_type != "比例类"

    sample = st.session_state.get("sample_result") or {}
    n_per_group = sample.get("n")

    st.markdown("##### 📋 数据质量检查")
    report = run_data_quality_check(
        metric_df,
        metric_col="metric_value",
        version_col="version" if "version" in metric_df.columns else "version",
        is_mean_metric=is_mean,
        expected_per_group=n_per_group,
    )
    render_quality_report(report)

    # 阻断逻辑：红灯时阻止直接导出，强制提示
    if report.blocked:
        st.session_state._data_quality_blocked = True
    else:
        st.session_state.pop("_data_quality_blocked", None)

    st.markdown("---")


def _render_simpson_paradox_section(analysis: Dict[str, Any], metric_df: pd.DataFrame) -> None:
    """统计检验页：辛普森悖论检测区块。"""
    from simpson_paradox import run_simpson_paradox_check, render_simpson_paradox_section
    from ab_inference import detect_inference_type, recommend_method

    core = st.session_state.get("core_metric") or {}
    core_type = core.get("type") or "比例类"
    is_prop = core_type == "比例类"
    metric_name = core.get("name") or analysis.get("metric_name") or "决策指标"

    # 确定推断类型和检验方法
    metric_col = "metric_value"
    all_vals = metric_df[metric_col].dropna().values if metric_col in metric_df.columns else np.array([])
    if len(all_vals) > 0:
        eff_type, _ = detect_inference_type(all_vals, metric_name, core_type_hint=core_type)
    else:
        eff_type = "proportion" if is_prop else "continuous_normal"
    eff_method = recommend_method(eff_type)

    check = run_simpson_paradox_check(
        metric_df,
        metric_col=metric_col,
        version_col="version" if "version" in metric_df.columns else "version",
        is_proportion=is_prop,
        inference_type=eff_type,
        test_method=eff_method,
    )

    st.markdown("---")
    st.markdown("##### 🔍 辛普森悖论检测")
    st.caption(
        "将数据按分组维度切分后逐组检验，检查各分组效应方向是否与整体一致。"
        " 若存在方向反转，提示可能存在辛普森悖论。"
    )
    render_simpson_paradox_section(check, metric_name=metric_name)


def render_statistical_analysis_page() -> bool:
    """统计检验独立步骤入口。"""
    analysis = st.session_state.get("ab_analysis_result")
    if not analysis:
        st.info(
            "请先在 **开启 A/B 实验** 中完成实验、推进累计样本并完成分析，"
            "再在本页查看统计检验流程。"
        )
        return False

    # ---- 数据质量检查（在统计分析之前）----
    metric_df = st.session_state.get("ab_metric_data")
    if metric_df is not None and not metric_df.empty:
        _render_data_quality_section(analysis, metric_df)

    st.caption(
        "本页展示各核心指标的统计检验流程与细节；"
        " **A/B 检验摘要表** 见 **报告导出**。"
    )
    render_statistical_analysis_sections(analysis)

    # 辛普森悖论检测
    metric_df = st.session_state.get("ab_metric_data")
    if metric_df is not None and not metric_df.empty:
        _render_simpson_paradox_section(analysis, metric_df)

    return True


def render_report_business_summary(analysis: Dict[str, Any]) -> None:
    """报告导出：A/B 检验摘要表 + 业务结论读数。"""
    analyses = st.session_state.get("ab_core_metrics_analyses") or [analysis]
    if not any(a.get("is_decision_metric") for a in analyses):
        analyses = [{**analysis, "is_decision_metric": True}]
    decision = next((a for a in analyses if a.get("is_decision_metric")), analysis)
    secondary = [a for a in analyses if not a.get("is_decision_metric")]

    st.markdown("##### A/B 检验摘要")
    st.markdown(
        "<small style='color:#9CA3AF;'>"
        "🔵 蓝色 = 决策指标  |  检验方法见指标配置  |  详细流程："
        "<span style='color:#2563EB;cursor:pointer;'>统计检验步骤</span>"
        "</small>",
        unsafe_allow_html=True,
    )
    _render_core_metrics_summary_table(analyses)

    sig = decision.get("significant")
    sig_text = "显著" if sig else "不显著"
    sig_icon = "✅" if sig else "⚠️"
    sig_color = "#16A34A" if sig else "#D97706"
    name = decision.get("metric_name", "—")
    ci_low = float(decision.get("ci_low", 0)) if decision.get("ci_low") is not None else None
    ci_high = float(decision.get("ci_high", 0)) if decision.get("ci_high") is not None else None
    p_val = decision.get("p_value")
    p_str = f"p = {p_val:.4f}" if p_val is not None else ""
    alpha = float((st.session_state.get("sample_result") or {}).get("alpha", 0.05))
    is_prop = decision.get("metric_type") == "比例类"
    ci_unit = " pp" if is_prop else ""
    ci_str = f"[{ci_low:+.2f}, {ci_high:+.2f}]{ci_unit}" if ci_low is not None and ci_high is not None else "—"
    ci_crosses_zero = ci_low is not None and ci_high is not None and ci_low <= 0 <= ci_high
    if ci_crosses_zero and not sig:
        interpret = "区间包含 0，无足够证据表明实验组与对照组不同。"
    else:
        interpret = decision.get("conclusion", "")

    st.markdown(
        f"<div style='background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:1rem;'>"
        f"<p style='margin:0 0 0.5rem;font-weight:700;color:#1E293B;'>"
        f"🔵 决策指标：{name}</p>"
        f"<p style='margin:0 0 0.25rem;'>"
        f"{sig_icon} 结论：<b style='color:{sig_color};'>{sig_text}</b>"
        f"<span style='color:#5B6E8C;'>（{p_str}，α = {alpha:.2f}）</span></p>"
        f"<p style='margin:0 0 0.25rem;color:#5B6E8C;'>"
        f"{int((1 - alpha) * 100)}% 置信区间：{ci_str}</p>"
        f"<p style='margin:0;color:#374151;'>解读：{interpret}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<hr style='margin:1.5rem 0 1rem;border:none;border-top:1px solid #E5E7EB;'>",
        unsafe_allow_html=True,
    )
    _render_mde_and_north_star_readout(decision)

    if secondary:
        notes = _secondary_core_metrics_notes(analyses)
        if notes:
            with st.expander("其余核心指标怎么解读？", expanded=any(
                a.get("significant") and float(a.get("abs_diff", 0)) < 0
                for a in secondary
            )):
                for note in notes:
                    st.markdown(f"- {note}")
                st.caption(
                    "行业惯例：样本量与正式结论以 **1 个决策指标** 为主，避免多指标同时做主检验带来的假阳性；"
                    "其余核心指标用于交叉验证，不显著一般可接受，显著负向需额外评估。"
                )


def render_ab_results_summary(analysis: Dict[str, Any]) -> None:
    """兼容旧调用：等同统计检验步骤内容。"""
    render_statistical_analysis_sections(analysis)


@st.dialog("确认最终决策")
def _confirm_final_decision_dialog(choice_id: str) -> None:
    label = DECISION_LABELS.get(choice_id, choice_id)
    st.markdown(f"确认选择 **{label}** 吗？确认后将记录到实验报告，便于后续追溯。")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("确认", type="primary", key="final_decision_dialog_ok"):
            record = {
                "choice": choice_id,
                "label": label,
                "confirmed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "recommendation": st.session_state.get("final_decision_recommendation"),
            }
            st.session_state.final_decision_confirmed = record
            history = list(st.session_state.get("final_decision_history") or [])
            history.append(record)
            st.session_state.final_decision_history = history
            st.rerun()
    with c2:
        if st.button("取消", key="final_decision_dialog_cancel"):
            st.rerun()


def render_final_decision_section(
    analysis: Dict[str, Any],
    guardrail_rows: List[Dict[str, Any]],
) -> None:
    recommended, reason = recommend_final_decision(analysis, guardrail_rows)
    st.session_state.final_decision_recommendation = recommended

    st.markdown("##### 最终决策")
    st.info(f"**系统推荐：{DECISION_LABELS.get(recommended, recommended)}** — {reason}")

    if st.session_state.get("final_decision_confirmed"):
        rec = st.session_state.final_decision_confirmed
        st.success(
            f"已确认决策：**{rec.get('label', '—')}**（{rec.get('confirmed_at', '—')}）"
        )

    ids = [opt["id"] for opt in FINAL_DECISION_OPTIONS]
    if st.session_state.get("final_decision_choice") not in ids:
        st.session_state.final_decision_choice = recommended
    choice = st.session_state.final_decision_choice

    card_states = [
        (opt, opt["id"] == recommended, opt["id"] == choice)
        for opt in FINAL_DECISION_OPTIONS
    ]
    _inject_final_decision_css()

    cols = st.columns(3)
    for col, (opt, is_rec, is_sel) in zip(cols, card_states):
        with col:
            st.html(_decision_card_html(opt, is_rec=is_rec, is_sel=is_sel))
            if st.button(
                opt["title"],
                key=f"final_pick_{opt['id']}",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state.final_decision_choice = opt["id"]
                st.rerun()

    if st.button("确认并记录决策", type="primary", key="final_decision_confirm_btn"):
        _confirm_final_decision_dialog(choice)


def render_experiment_basic_info_section() -> None:
    """报告：实验基本信息与改动类型。"""
    exp_design = st.session_state.get("exp_design_final") or "标准 AB 实验"
    labels = st.session_state.get("experiment_basic_variant_labels") or []
    configs = st.session_state.get("experiment_basic_treatment_configs") or []
    indexed = {int(c.get("variant_index", -1)): c for c in configs}

    st.markdown("##### 实验基本信息")
    st.caption(f"实验类型：{exp_design}")
    if labels and configs:
        from rollout_simulation import get_score_config
        table_rows = []
        for i, label in enumerate(labels):
            prefix = "🔵" if i == 0 else "🟢"
            bg = "" if i == 0 else ' style="background:#F0FDF4;"'
            if i == 0:
                table_rows.append((f"{prefix} {label}", "无改动（对照组）", bg))
                continue
            item = indexed.get(i, {})
            ct = item.get("change_type", "—")
            cq = item.get("code_quality", "—")
            definition, example = change_type_detail_lines(str(ct))
            sc = get_score_config(str(ct)) if ct != "—" else {}
            meaning = sc.get('meaning', '—')
            # 截断过长的说明文字
            if len(meaning) > 16:
                meaning = meaning[:16] + "…"
            detail_html = (
                f"<ul style='margin:0;padding-left:1.2em;'>"
                f"<li><b>改动类型</b>：{ct}</li>"
                f"<li><b>{sc.get('label', '代码质量')}</b>："
                f"<b style='color:#15803D;'>{cq}/100</b>（{meaning}）</li>"
            )
            if definition:
                detail_html += f"<li><b>修改内容</b>：{definition}</li>"
            if example:
                detail_html += f"<li>示例：{example}</li>"
            detail_html += "</ul>"
            table_rows.append((f"{prefix} {label}", detail_html, bg))
        md = "| 版本 | 详情 |\n|------|------|\n"
        for ver, detail, bg in table_rows:
            md += f"| {ver} | <div{bg}>{detail}</div> |\n"
        st.markdown(md, unsafe_allow_html=True)
    else:
        st.caption("改动类型未配置，请先在 **实验基础配置** 中填写。")

def render_experiment_report_sections() -> bool:
    """渲染报告中的 A/B 结果与最终决策，返回是否有内容。"""
    analysis = st.session_state.get("ab_analysis_result")
    if not analysis:
        return False

    render_experiment_basic_info_section()
    st.markdown("---")
    render_north_star_trend_section()
    st.markdown("---")
    render_report_business_summary(analysis)

    guard_rows = st.session_state.get("ab_guardrail_display_rows") or []
    if guard_rows:
        st.markdown("##### 护栏指标")
        st.dataframe(
            pd.DataFrame(guard_rows),
            use_container_width=True,
            hide_index=True,
        )

    render_final_decision_section(analysis, guard_rows)
    return True
