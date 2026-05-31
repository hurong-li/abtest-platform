"""实验报告：A/B 结果摘要与最终决策。"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from ab_stats import assign_experiment_day, assign_experiment_days_cumulative
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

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
    hours = float(st.session_state.get("rollout_total_elapsed_hours", 0.0))
    if hours > 0:
        return max(1, int(math.ceil(hours / 24.0)))
    gv = (st.session_state.get("experiment_launch_config") or {}).get("gray_validation_stage") or {}
    return max(1, int(math.ceil(float(gv.get("hours", 6)) / 24.0)))


def _north_star_kind(north_star: str) -> str:
    if any(k in north_star for k in ("率", "转化", "留存")):
        return "rate"
    if any(k in north_star for k in ("总额", "成交", "GMV", "gmv")):
        return "volume"
    return "count"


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


def compute_north_star_trend_from_data(
    metric_df: pd.DataFrame,
    *,
    north_star: str,
    experiment_days: int,
    gray_days: int,
    value_col: str = "north_star_value",
    max_day: Optional[int] = None,
) -> pd.DataFrame:
    """从实验明细数据按日聚合北极星指标。"""
    if value_col not in metric_df.columns:
        return pd.DataFrame()
    work = metric_df.dropna(subset=[value_col]).copy()
    if work.empty:
        return pd.DataFrame()

    experiment_days = max(1, experiment_days)
    gray_days = max(1, min(gray_days, experiment_days))
    last_day = min(experiment_days, max_day) if max_day else experiment_days
    work["_day"] = _resolve_metric_days(work, experiment_days)
    kind = _north_star_kind(north_star)

    if kind == "rate":
        daily = work.groupby("_day")[value_col].mean() * 100.0
    else:
        daily = work.groupby("_day")[value_col].sum()

    rows: List[Dict[str, Any]] = []
    for day in range(1, last_day + 1):
        if day not in daily.index:
            continue
        rows.append(
            {
                "day": day,
                "date": f"第 {day} 天",
                "phase": "灰度验证" if day <= gray_days else "A/B 实验",
                "value": round(float(daily.loc[day]), 2),
            }
        )
    return pd.DataFrame(rows)


def _north_star_display_unit(north_star: str) -> str:
    return "%" if _north_star_kind(north_star) == "rate" else ""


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

    st.markdown(f"##### 北极星指标 · {north}")
    st.caption(
        "根据实验明细数据按日聚合计算。"
        + ("含 CSV 日期列。" if has_date_col else "无日期列时按用户 ID 顺序模拟按日累计进组。")
        + " 虚线后为 A/B 实验阶段。"
    )

    fig, ax = plt.subplots(figsize=(9, 3.6))
    if gray_days < len(trend_df):
        ax.axvspan(
            gray_days + 0.5,
            trend_df["day"].max() + 0.5,
            color="#EFF8FF",
            alpha=0.7,
            zorder=0,
        )
        ax.axvline(gray_days + 0.5, color="#1570EF", linestyle="--", linewidth=1.2, alpha=0.75)

    ax.plot(
        trend_df["day"],
        trend_df["value"],
        color="#1570EF",
        linewidth=2.2,
        marker="o",
        markersize=4,
        label=north,
        zorder=2,
    )
    ax.set_xlabel("实验天数")
    ylabel = f"{north} ({unit})" if unit else north
    ax.set_ylabel(ylabel)
    ax.set_title(f"北极星指标 · {north}", fontsize=11, pad=8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    if gray_days < len(trend_df):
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

    latest = float(trend_df["value"].iloc[-1])
    first = float(trend_df["value"].iloc[0])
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
    z = 1.959963984540054 if alpha == 0.05 else 1.96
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

    if guard_fail or (sig and not positive) or ci_negative:
        reason = f"护栏指标超限或核心指标显著负向（{ci_text}），建议停止并回滚。"
        return "stop", reason

    if sig and positive and ci_positive and not guard_fail and not guard_warn:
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


def render_ab_results_summary(analysis: Dict[str, Any]) -> None:
    st.markdown("##### A/B 检验摘要")
    is_prop = analysis.get("metric_type") == "比例类"
    unit = "%" if is_prop else ""
    diff_unit = " pp" if is_prop else ""
    alpha = float(analysis.get("alpha", 0.05))
    ci_pct = int((1 - alpha) * 100)
    ci_low = float(analysis.get("ci_low", 0.0))
    ci_high = float(analysis.get("ci_high", 0.0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("对照组", f"{analysis.get('control_value', 0):.2f}{unit}")
    c2.metric("实验组", f"{analysis.get('treatment_value', 0):.2f}{unit}")
    c3.metric("p 值", f"{analysis.get('p_value', 0):.4f}")
    c4.metric("绝对差异", f"{analysis.get('abs_diff', 0):+.2f}{diff_unit}")
    ci_col, _ = st.columns([2, 3])
    ci_col.metric(
        f"{ci_pct}% 置信区间（差值）",
        format_diff_ci_range(ci_low, ci_high, is_prop=is_prop),
    )

    control_ci = _group_ci_from_analysis(analysis)
    if control_ci is not None:
        c_lo, c_hi, t_lo, t_hi = control_ci
        st.caption(
            f"对照组 {ci_pct}% CI：{c_lo:.2f}{unit} ~ {c_hi:.2f}{unit} · "
            f"实验组 {ci_pct}% CI：{t_lo:.2f}{unit} ~ {t_hi:.2f}{unit}"
        )

    sig_text = "显著" if analysis.get("significant") else "不显著"
    st.caption(
        f"决策指标 **{analysis.get('metric_name', '—')}** · "
        f"结论：**{sig_text}** · {analysis.get('conclusion', '')}"
    )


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


def render_experiment_report_sections() -> bool:
    """渲染报告中的 A/B 结果与最终决策，返回是否有内容。"""
    analysis = st.session_state.get("ab_analysis_result")
    if not analysis:
        return False

    render_north_star_trend_section()
    st.markdown("---")
    render_ab_results_summary(analysis)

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
