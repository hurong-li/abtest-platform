"""A/B 实验模拟：上传或生成数据后自动检验核心指标。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from ab_inference import auto_inference_and_test, resolve_inference_settings
from ab_transition import expand_seamless_ab_traffic
from data_source import DataSource, resolve_data_source
from guardrail_config import (
    default_rule_for_metric,
    enrich_guardrail_row,
    ensure_guardrail_rules,
)
from ab_stats import (
    ab_business_metric_start_day_from_session,
    assign_experiment_day_by_rank,
    assign_experiment_days_cumulative,
    core_metric_column,
    north_star_metric_kind,
    planned_experiment_days,
    planned_total_sample,
)
from experiment_report import analysis_result_to_dict, cache_north_star_trend_from_session, format_diff_ci_range


def _deterministic_hash(key: str) -> int:
    """使用 MD5 生成跨进程可复现的整数哈希（替代 Python 内置 hash）。"""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


VERSION_ALIASES = {
    "对照组": "对照组",
    "control": "对照组",
    "a": "对照组",
    "0": "对照组",
    "实验组": "实验组",
    "treatment": "实验组",
    "b": "实验组",
    "1": "实验组",
}

CORE_METRIC_BASELINES = {
    "搜索使用率": 0.35,
    "点击率": 0.12,
    "筛选使用率": 0.18,
    "分享率": 0.05,
    "点赞率": 0.20,
    "收藏率": 0.08,
}


def _infer_core_metric_type(metric_name: str, decision_type: str) -> str:
    if metric_name in CORE_METRIC_BASELINES or "率" in metric_name:
        return "比例类"
    return decision_type


def _draw_user_binary(seed: int, uid: Any, metric_name: str, prob: float) -> int:
    h = _deterministic_hash(f"{uid}|{metric_name}")
    rng = np.random.default_rng(int(seed) + h)
    return int(rng.random() < float(prob))


def _ensure_experiment_day_column(
    df: pd.DataFrame, experiment_days: int, *, reassign: bool = False
) -> pd.DataFrame:
    out = df.copy()
    if "experiment_day" in out.columns and not reassign:
        return out
    id_col = "user_id" if "user_id" in out.columns else "unit_id"
    if id_col not in out.columns:
        n = len(out)
        days = max(1, int(experiment_days))
        out["experiment_day"] = [
            min(days, (i * days) // max(n, 1) + 1) for i in range(n)
        ]
        return out
    out["experiment_day"] = assign_experiment_days_cumulative(
        out, experiment_days, id_col=id_col
    )
    return out


def _filter_metric_by_current_day(
    df: pd.DataFrame, *, current_day: int, experiment_days: int
) -> pd.DataFrame:
    if current_day <= 0:
        return df.iloc[0:0].copy()
    work = _ensure_experiment_day_column(df, experiment_days)
    return work[work["experiment_day"] <= current_day].copy()


def _sync_ab_experiment_runtime(target_days: int) -> int:
    """同步实验周期与当前运行天数，返回有效的 current_day。"""
    target_days = max(1, int(target_days))
    prev_target = st.session_state.get("ab_experiment_target_days")
    if prev_target != target_days:
        st.session_state.ab_experiment_target_days = target_days
        metric_df = st.session_state.get("ab_metric_data")
        if metric_df is not None and not getattr(metric_df, "empty", True):
            st.session_state.ab_metric_data = _ensure_experiment_day_column(
                metric_df, target_days, reassign=True
            )
            _invalidate_experiment_decision()

    if "ab_experiment_current_day" not in st.session_state:
        st.session_state.ab_experiment_current_day = 0
    if "ab_experiment_status" not in st.session_state:
        st.session_state.ab_experiment_status = "ready"

    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    return current


def _init_ab_experiment_runtime(target_days: int) -> None:
    _sync_ab_experiment_runtime(target_days)


def _invalidate_experiment_decision() -> None:
    """数据或流量变更后，需重新确认决策。"""
    if st.session_state.get("ab_experiment_status") == "completed":
        st.session_state.ab_experiment_status = "running"
    st.session_state.pop("ab_north_star_trend", None)
    st.session_state.pop("ab_analysis_completed", None)
    st.session_state.pop("ab_analysis_result", None)
    st.session_state.pop("ab_core_metrics_analyses", None)
    st.session_state.pop("ab_inference_overrides", None)
    st.session_state.pop("ab_analysis_error", None)


def _current_ab_experiment(fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return st.session_state.get("ab_experiment") or fallback or {}


def _traffic_runtime_label(ab_experiment: Optional[Dict[str, Any]]) -> str:
    if not ab_experiment:
        return ""
    plan = ab_experiment.get("traffic_plan") or {}
    mode = ab_experiment.get("mode")
    if mode == "seamless":
        t = int(round(float(plan.get("treatment_pct", 20))))
        c = int(round(float(plan.get("control_pct", 20))))
        return f"流量 {c}% vs {t}%"
    t = float(plan.get("treatment_pct", 50))
    c = float(plan.get("control_pct", 50))
    return f"流量 {c:.0f}% vs {t:.0f}%"


def _render_experiment_runtime_panel(
    *,
    target_days: int,
    configured: bool,
    has_data: bool,
    can_finish: bool,
    ab_experiment: Optional[Dict[str, Any]] = None,
    ensure_data: Optional[Any] = None,
) -> None:
    ab_experiment = _current_ab_experiment(ab_experiment)
    _sync_ab_experiment_runtime(target_days)
    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    status = st.session_state.get("ab_experiment_status", "ready")
    progress = min(1.0, current / target_days) if target_days else 0.0
    traffic_label = _traffic_runtime_label(ab_experiment)

    st.markdown("##### 实验运行")
    if not configured:
        st.warning(
            "尚未在 **样本量计算** 中设定实验周期（需填写日均流量并点击「计算实验周期」）。"
            f" 当前暂按 **{target_days}** 天演示。"
        )
    else:
        st.caption(
            f"已读取样本量计算结果：建议实验周期 **{target_days}** 天"
            f"（总样本 ÷ 日均流量，且不少于 7 天）。"
            " 推进实验天即模拟按日累计进组；**中途放量不会重置或延长实验日历**。"
        )

    expand_flash = st.session_state.pop("ab_traffic_expand_flash", None)
    if expand_flash and has_data:
        st.success(
            f"已扩大流量至 **{int(expand_flash['control_pct'])}%/"
            f"{int(expand_flash['treatment_pct'])}%** · "
            "状态已重置，请点击 **「推进一天」** 开始新流量下的实验。"
        )

    if not has_data and ensure_data is None:
        st.info("请先在上方 **上传 CSV**，再推进实验天数。")

    status_label = {
        "ready": "待开始",
        "running": "实验运行中",
        "completed": "已结束，可决策",
    }.get(status, status)
    c1, c2 = st.columns([3, 1])
    with c1:
        day_text = f"**状态：{status_label}** · 第 **{current}** 天 / 至少 **{target_days}** 天"
        if traffic_label:
            day_text += f" · **{traffic_label}**"
        st.markdown(day_text)
    with c2:
        st.markdown(f"**{progress * 100:.0f}%**")

    st.progress(progress)

    can_start = has_data or ensure_data is not None
    b1, b2, b3 = st.columns(3)
    with b1:
        advance = st.button(
            "推进一天",
            type="primary",
            key="ab_advance_one_day",
            disabled=status == "completed" or not can_start,
        )
    with b2:
        auto_run = st.button(
            "自动运行至周期结束",
            key="ab_auto_run_period",
            disabled=status == "completed" or not can_start,
        )
    with b3:
        finish = st.button(
            "结束实验开始决策",
            key="ab_finish_experiment",
            disabled=status == "completed" or current < target_days or not can_finish,
        )

    if advance:
        if not has_data and ensure_data is not None and not ensure_data():
            st.rerun()
        else:
            st.session_state.ab_experiment_current_day = min(current + 1, target_days)
            st.session_state.ab_experiment_status = "running"
            st.session_state.pop("ab_north_star_trend", None)
            st.session_state.pop("ab_traffic_expand_flash", None)
            st.rerun()
    if auto_run:
        if not has_data and ensure_data is not None and not ensure_data():
            st.rerun()
        else:
            st.session_state.ab_experiment_current_day = target_days
            st.session_state.ab_experiment_status = "running"
            st.session_state.pop("ab_north_star_trend", None)
            st.session_state.pop("ab_traffic_expand_flash", None)
            st.rerun()
    if finish:
        st.session_state.ab_experiment_current_day = target_days
        st.session_state.ab_experiment_status = "completed"
        st.session_state.pop("ab_north_star_trend", None)
        st.rerun()

    if status == "completed":
        st.success(
            "实验已结束。请确认下方 **检验结果**，"
            "再通过页面底部 **「进入下一步：报告导出」** 查看决策报告。"
        )
    elif not has_data:
        pass
    elif current <= 0:
        st.info("请点击 **「推进一天」** 开始累计样本；模拟模式下将自动生成实验明细并刷新检验结果。")
    elif current < target_days:
        st.caption("实验尚未达到建议周期，可继续推进或扩大流量后重新分析。")
    elif not can_finish:
        st.warning("已达到实验周期，但累计分析未成功，请检查下方检验结果中的报错。")
    else:
        st.success("已达到建议周期且分析完成，可点击 **「结束实验开始决策」** 锁定结果，或选择 **扩量** 增加样本量后再看。")

    st.markdown("---")


@dataclass
class AbAnalysisResult:
    metric_type: str
    metric_name: str
    n_control: int
    n_treatment: int
    control_value: float
    treatment_value: float
    abs_diff: float
    rel_diff_pct: float
    p_value: float
    ci_low: float
    ci_high: float
    control_ci_low: float
    control_ci_high: float
    treatment_ci_low: float
    treatment_ci_high: float
    alpha: float
    significant: bool
    inference_type: str = ""
    inference_type_label: str = ""
    test_method: str = ""
    test_method_label: str = ""
    recommended_method: str = ""
    recommended_method_label: str = ""
    detection_summary: str = ""
    test_statistic: Optional[float] = None
    test_statistic_label: str = ""
    std_error: Optional[float] = None
    effect_size: Optional[float] = None
    effect_size_label: str = ""

    @property
    def conclusion(self) -> str:
        is_prop = self.metric_type == "比例类"
        ci_text = (
            f"差值 {int((1 - self.alpha) * 100)}% 置信区间 "
            f"[{format_diff_ci_range(self.ci_low, self.ci_high, is_prop=is_prop)}]。"
        )
        if self.significant:
            direction = "高于" if self.abs_diff > 0 else "低于"
            return f"在 α = {self.alpha} 下差异显著：实验组 {direction} 对照组。{ci_text}"
        return f"在 α = {self.alpha} 下差异不显著，尚无足够证据表明两组不同。{ci_text}"


def _normalize_version(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    key = str(val).strip().lower()
    if not key:
        return None
    if key in VERSION_ALIASES:
        return VERSION_ALIASES[key]
    text = str(val).strip()
    if "对照组" in text:
        return "对照组"
    if "实验组" in text:
        return "实验组"
    return VERSION_ALIASES.get(key)


def analyze_proportion(c: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float, float]:
    n_c, n_t = len(c), len(t)
    p_c = float(c.mean()) if n_c else 0.0
    p_t = float(t.mean()) if n_t else 0.0
    conv_c, conv_t = int(c.sum()), int(t.sum())
    table = [[conv_c, n_c - conv_c], [conv_t, n_t - conv_t]]
    _, p_value = stats.chi2_contingency(table)[:2]

    se_diff = np.sqrt(p_c * (1 - p_c) / max(n_c, 1) + p_t * (1 - p_t) / max(n_t, 1))
    diff = p_t - p_c
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_low = diff - z_crit * se_diff
    ci_high = diff + z_crit * se_diff
    return p_value, p_c, p_t, ci_low, ci_high


def analyze_mean(c: np.ndarray, t: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float, float]:
    n_c, n_t = len(c), len(t)
    m_c, m_t = float(c.mean()), float(t.mean())
    s_c, s_t = float(c.std(ddof=1)), float(t.std(ddof=1))
    _, p_value = stats.ttest_ind(c, t, equal_var=False)

    se_diff = np.sqrt(s_c**2 / max(n_c, 1) + s_t**2 / max(n_t, 1))
    num = (s_c**2 / n_c + s_t**2 / n_t) ** 2
    den = (s_c**2 / n_c) ** 2 / max(n_c - 1, 1) + (s_t**2 / n_t) ** 2 / max(n_t - 1, 1)
    df_w = num / den if den > 0 else max(n_c + n_t - 2, 1)
    t_crit = stats.t.ppf(1 - alpha / 2, df_w)
    diff = m_t - m_c
    ci_low = diff - t_crit * se_diff
    ci_high = diff + t_crit * se_diff
    return float(p_value), m_c, m_t, ci_low, ci_high


def run_ab_analysis(
    df: pd.DataFrame,
    *,
    metric_col: str,
    version_col: str = "version",
    core_type: str,
    metric_name: str,
    alpha: float = 0.05,
    inference_type: Optional[str] = None,
    test_method: Optional[str] = None,
) -> AbAnalysisResult:
    work = df.copy()
    work["_group"] = work[version_col].map(_normalize_version)
    work = work[work["_group"].isin(["对照组", "实验组"])].dropna(subset=[metric_col])
    c_vals = work.loc[work["_group"] == "对照组", metric_col].astype(float).values
    t_vals = work.loc[work["_group"] == "实验组", metric_col].astype(float).values

    if len(c_vals) < 2 or len(t_vals) < 2:
        raise ValueError("对照组或实验组有效样本不足（至少各 2 条）。")

    inf = auto_inference_and_test(
        c_vals,
        t_vals,
        metric_name=metric_name,
        core_type_hint=core_type,
        alpha=alpha,
        inference_type=inference_type,
        test_method=test_method,
    )

    if inf.is_proportion:
        abs_diff = inf.treatment_value - inf.control_value
        rel_diff = abs_diff / inf.control_value * 100 if inf.control_value else 0.0
        metric_type = "比例类"
    else:
        abs_diff = inf.treatment_value - inf.control_value
        rel_diff = abs_diff / inf.control_value * 100 if inf.control_value else 0.0
        metric_type = "均值类"

    return AbAnalysisResult(
        metric_type=metric_type,
        metric_name=metric_name,
        n_control=len(c_vals),
        n_treatment=len(t_vals),
        control_value=inf.control_value,
        treatment_value=inf.treatment_value,
        abs_diff=abs_diff,
        rel_diff_pct=rel_diff,
        p_value=float(inf.p_value),
        ci_low=inf.ci_low,
        ci_high=inf.ci_high,
        control_ci_low=inf.control_ci_low,
        control_ci_high=inf.control_ci_high,
        treatment_ci_low=inf.treatment_ci_low,
        treatment_ci_high=inf.treatment_ci_high,
        alpha=alpha,
        significant=float(inf.p_value) < alpha,
        inference_type=inf.inference_type,
        inference_type_label=inf.inference_type_label,
        test_method=inf.test_method,
        test_method_label=inf.test_method_label,
        recommended_method=inf.recommended_method,
        recommended_method_label=inf.recommended_method_label,
        detection_summary=inf.detection_summary,
        test_statistic=inf.test_statistic,
        test_statistic_label=inf.test_statistic_label,
        std_error=inf.std_error,
        effect_size=inf.effect_size,
        effect_size_label=inf.effect_size_label,
    )


def _split_experiment_rows(split_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将分流结果规范为对照组/实验组（兼容 A 对照组、B 实验组等命名）。"""
    out: List[Dict[str, Any]] = []
    for r in split_rows:
        grp = _normalize_version(r.get("version"))
        if grp not in ("对照组", "实验组"):
            continue
        row = dict(r)
        row["version"] = grp
        out.append(row)
    return out



def _sample_rows(rows: List[Dict[str, Any]], n: int, seed: int, tag: str) -> List[Dict[str, Any]]:
    """确定性随机抽样 n 行，不同 tag 使用不同 seed 偏移。"""
    if len(rows) <= n:
        return rows
    offset = hash(tag) & 0xFFFF
    rng = np.random.default_rng(int(seed) + offset)
    indices = rng.choice(len(rows), size=n, replace=False)
    return [rows[i] for i in sorted(indices)]

def generate_metric_dataset(
    split_rows: List[Dict[str, Any]],
    *,
    core: Dict[str, Any],
    core_type: str,
    seed: int = 42,
    north_star: Optional[str] = None,
    experiment_days: int = 14,
    ab_start_day: int = 0,
    core_metrics_list: Optional[List[str]] = None,
    decision_metric: Optional[str] = None,
) -> pd.DataFrame:
    """基于分流结果生成模拟指标数据（随机效应，不由用户指定提升幅度）。"""
    rng = np.random.default_rng(seed)
    exp_rows = _split_experiment_rows(split_rows)
    if not exp_rows:
        raise ValueError("分流结果中无对照组/实验组用户。")

    # ---- 限制每组用户数 = 统计要求的样本量（不受流量比例影响） ----
    sample = st.session_state.get("sample_result") or {}
    n_per_group = sample.get("n")
    if n_per_group:
        n_pg = int(n_per_group)
        ctrl_rows = [r for r in exp_rows if r["version"] == "对照组"]
        treat_rows = [r for r in exp_rows if r["version"] == "实验组"]
        # 随机抽样而非取前 n 个——否则不同流量下总是同一批用户
        ctrl_rows = _sample_rows(ctrl_rows, n_pg, seed, "ctrl")
        treat_rows = _sample_rows(treat_rows, n_pg, seed, "treat")
        exp_rows = ctrl_rows + treat_rows

    ab_start_day = max(0, int(ab_start_day))

    # 随机生成实验效应（正态分布，更接近真实：大部分实验效果温和）
    if core_type == "比例类":
        base = float(core.get("baseline_pct", 20.0)) / 100.0
        mde = float(core.get("mde_pp", 2.0)) / 100.0
        # 正态分布，均值在 mde/3（轻微正向），裁剪到 ±mde
        effect = float(np.random.normal(mde / 3, mde / 2))
        effect = max(-mde, min(mde, effect))
        p_control, p_treatment = base, max(0.001, min(0.999, base + effect))
    else:
        base = float(core.get("baseline_mean", 100.0))
        std = float(core.get("std", 15.0))
        mde_abs = float(core.get("mde_abs", 5.0))
        mde_pct = mde_abs / max(base, 1e-6)
        # 正态分布，均值在 mde_pct/3，裁剪到 ±mde_pct
        effect_pct = float(np.random.normal(mde_pct / 3, mde_pct / 2))
        effect_pct = max(-mde_pct, min(mde_pct, effect_pct))
        p_control, p_treatment = base, base * (1 + effect_pct)
    # 统一用相对提升（百分比）
    treatment_lift = (p_treatment - p_control) / max(p_control, 1e-6)

    decision_name = decision_metric or core.get("name") or ""
    metrics_to_sim = list(core_metrics_list or [])
    if decision_name and decision_name not in metrics_to_sim:
        metrics_to_sim.insert(0, decision_name)
    if not metrics_to_sim and decision_name:
        metrics_to_sim = [decision_name]

    metric_params: Dict[str, Tuple[float, float, str, bool]] = {}
    for mi, name in enumerate(metrics_to_sim):
        if name == decision_name:
            if core_type == "比例类":
                metric_params[name] = (p_control, p_treatment, core_type, True)
            else:
                metric_params[name] = (p_control, p_treatment, core_type, True)
        else:
            rng_m = np.random.default_rng(seed + 401 + mi * 53)
            base = float(CORE_METRIC_BASELINES.get(name, 0.20))
            drift = float(rng_m.uniform(-0.04, 0.06))
            p_c = base
            p_t = float(np.clip(base + drift, 0.001, 0.999))
            metric_params[name] = (p_c, p_t, _infer_core_metric_type(name, core_type), False)

    records = []
    exp_rows = sorted(
        exp_rows,
        key=lambda r: str(r.get("user_id") or r.get("unit_id") or ""),
    )
    n_exp = len(exp_rows)
    decision_val = None  # 将在循环中赋值
    for rank, r in enumerate(exp_rows):
        grp = r["version"]
        uid = r.get("user_id") or r.get("unit_id")
        entry_day = assign_experiment_day_by_rank(rank, n_exp, experiment_days)
        in_ab_phase = entry_day > ab_start_day
        row: Dict[str, Any] = {
            "user_id": uid,
            "version": grp,
            "experiment_day": entry_day,
        }
        for name, (pc, pt, mtype, is_decision) in metric_params.items():
            if mtype == "比例类":
                prob = pt if grp == "实验组" and in_ab_phase else pc
                if is_decision:
                    val: Any = int(rng.random() < prob)
                else:
                    val = _draw_user_binary(seed, uid, name, prob)
            else:
                mu = pt if grp == "实验组" and in_ab_phase else pc
                if is_decision:
                    val = float(rng.normal(mu, std))
                else:
                    h = _deterministic_hash(f"{uid}|{name}") & 0xFFFFFFFF
                    val = float(np.random.default_rng(int(seed) + h).normal(mu, std))
            col = "metric_value" if is_decision else core_metric_column(name)
            row[col] = val
            if is_decision:
                decision_val = val
        if north_star:
            row["north_star_value"] = _simulate_north_star_value(
                rng,
                north_star,
                is_treatment=(grp == "实验组" and in_ab_phase),
                treatment_lift=float(treatment_lift),
            )
        # CUPED：实验前指标 = 决策指标值 + 噪声（保证相关性）
        if decision_val is not None:
            if core_type == "比例类":
                if rng.random() < 0.7:
                    row["pre_metric_value"] = int(decision_val)
                else:
                    row["pre_metric_value"] = int(rng.random() < base)
            else:
                row["pre_metric_value"] = float(decision_val + rng.normal(0, std * 0.15))
        records.append(row)

    return pd.DataFrame(records)


def _north_star_kind(north_star: str) -> str:
    return north_star_metric_kind(north_star)


def _simulate_north_star_value(
    rng: np.random.Generator,
    north_star: str,
    *,
    is_treatment: bool,
    treatment_lift: float,
) -> float:
    """模拟用户级北极星指标。

    北极星提升 = 核心指标相对提升 × 随机折扣（0.3~0.8），
    通常小于核心指标提升，更符合真实情况。
    """
    kind = _north_star_kind(north_star)
    # 北极星相对提升 = 核心相对提升 × 噪声折扣
    polaris_relative_lift = treatment_lift * rng.uniform(0.3, 0.8) if is_treatment else 0.0

    if kind == "rate":
        # 率类：Beta 分布模拟用户个体概率，加提升后裁剪
        defaults = {"下单转化率": 0.15, "留存率": 0.42}
        base = defaults.get(north_star, 0.24)
        alpha = max(1, base * 20)
        beta_param = max(1, (1 - base) * 20)
        p_control = float(rng.beta(alpha, beta_param))
        p_treatment = float(np.clip(p_control * (1 + polaris_relative_lift), 0.001, 0.999))
        return int(rng.random() < p_treatment)

    if kind == "user_count":
        base = 0.42
        p_control = float(rng.beta(max(1, base * 20), max(1, (1 - base) * 20)))
        p_treatment = float(np.clip(p_control * (1 + polaris_relative_lift), 0.001, 0.999))
        return int(rng.random() < p_treatment)

    if kind == "volume":
        # 财务类：lognormal，正偏态，降低方差避免日间剧烈波动
        base = 680.0
        sigma = 0.20
        mu_treatment = base * (1 + polaris_relative_lift)
        return float(rng.lognormal(mean=np.log(max(1, mu_treatment)), sigma=sigma))

    # count 类
    defaults = {"页面浏览量": 95.0, "核心功能使用次数": 7.0}
    base = defaults.get(north_star, 10.0)
    mu_treatment = base * (1 + polaris_relative_lift)
    return float(max(0.0, rng.normal(mu_treatment, mu_treatment * 0.15)))


def generate_guardrail_summaries(
    split_rows: List[Dict[str, Any]],
    guard_names: List[str],
    *,
    seed: int,
    traffic_pct: int,
) -> List[Dict[str, str]]:
    """基于当前分流用户与流量档位，逐用户模拟护栏指标并聚合。"""
    exp_rows = _split_experiment_rows(split_rows)
    if not exp_rows or not guard_names:
        return []

    rows_out: List[Dict[str, str]] = []
    for gi, name in enumerate(guard_names):
        rng = np.random.default_rng(seed + 1000 + gi * 31 + int(traffic_pct) * 7)
        # 护栏基线：1%-5%（错误率/崩溃率通常很低）
        base = float(rng.uniform(0.01, 0.05))
        # 漂移：正态分布、均值微负（实验倾向于略好），裁剪到 [-3%, +8%]
        drift = float(rng.normal(-0.005, 0.02))
        drift = max(-0.03, min(0.08, drift))
        p_control = base
        p_treatment = float(np.clip(base + drift, 0.001, 0.999))

        c_vals: List[int] = []
        t_vals: List[int] = []
        for r in exp_rows:
            grp = r["version"]
            val = int(rng.random() < (p_treatment if grp == "实验组" else p_control))
            if grp == "对照组":
                c_vals.append(val)
            else:
                t_vals.append(val)

        bc = float(np.mean(c_vals)) if c_vals else 0.0
        bt = float(np.mean(t_vals)) if t_vals else 0.0
        rows_out.append(
            {
                "护栏指标": name,
                "对照组": f"{bc * 100:.2f}%",
                "实验组": f"{bt * 100:.2f}%",
                "绝对差异": f"{(bt - bc) * 100:+.2f} pp",
                "相对差异": f"{(bt - bc) / bc * 100:+.2f}%" if bc else "—",
                "_n_control": len(c_vals),
                "_n_treatment": len(t_vals),
            }
        )
    return rows_out


def _traffic_pct_from_experiment(ab_experiment: Dict[str, Any]) -> int:
    plan = ab_experiment.get("traffic_plan", {})
    treatment = int(round(float(plan.get("treatment_pct", 20))))
    control = int(round(float(plan.get("control_pct", 20))))
    return max(treatment, control)


def _run_full_simulation(
    split_rows: List[Dict[str, Any]],
    *,
    core: Dict[str, Any],
    core_type: str,
    seed: int,
    guard_names: List[str],
    traffic_pct: int,
) -> pd.DataFrame:
    metric_df = _generate_simulated_metric_data(
        split_rows,
        core=core,
        core_type=core_type,
        seed=seed,
    )
    if guard_names:
        summaries = generate_guardrail_summaries(
            split_rows,
            guard_names,
            seed=seed,
            traffic_pct=traffic_pct,
        )
        st.session_state.ab_guardrail_summaries = summaries
    else:
        st.session_state.pop("ab_guardrail_summaries", None)
    _persist_simulated_metric_data(metric_df)
    return metric_df


def _generate_simulated_metric_data(
    split_rows: List[Dict[str, Any]],
    *,
    core: Dict[str, Any],
    core_type: str,
    seed: int,
) -> pd.DataFrame:
    sample = st.session_state.get("sample_result") or {}
    north_star = st.session_state.get("north_star") or sample.get("north_star")
    target_days, _ = planned_experiment_days(sample)
    ab_start_day = ab_business_metric_start_day_from_session(st.session_state)
    core_list = st.session_state.get("core_metrics_list") or []
    decision_name = str(core.get("name") or "").strip()
    return generate_metric_dataset(
        split_rows,
        core=core,
        core_type=core_type,
        seed=seed,
        north_star=str(north_star).strip() or None,
        experiment_days=target_days,
        ab_start_day=ab_start_day,
        core_metrics_list=core_list,
        decision_metric=decision_name or None,
    )


def _persist_simulated_metric_data(metric_df: pd.DataFrame) -> None:
    sample = st.session_state.get("sample_result") or {}
    target_days, _ = planned_experiment_days(sample)
    st.session_state.ab_metric_data = _ensure_experiment_day_column(
        metric_df, target_days, reassign=True
    )
    _invalidate_experiment_decision()
    st.session_state.pop("ab_decision", None)
    st.session_state.pop("ab_full_rollout", None)


def _expand_traffic_and_simulate(
    ab_experiment: Dict[str, Any],
    target: int,
    *,
    core: Dict[str, Any],
    core_type: str,
    seed: int,
) -> Dict[str, Any]:
    """扩量：保留老用户数据，从 holdout 追加新用户。"""
    # ---- 扩量前快照 ----
    _snapshot_expansion_result(ab_experiment)

    # 保存老用户的组别和指标值
    old_df = st.session_state.get("ab_metric_data")
    old_split = ab_experiment.get("split_result", {}).get("rows", [])
    old_user_version = {
        str(r.get("user_id", r.get("unit_id", ""))): r.get("version", "")
        for r in old_split
        if r.get("version") in ("对照组", "实验组")
    }

    # 新流量 split
    updated = expand_seamless_ab_traffic(
        ab_experiment,
        treatment_pct=float(target),
        control_pct=float(target),
    )
    new_split_rows = updated["split_result"]["rows"]
    for r in new_split_rows:
        uid = str(r.get("user_id", r.get("unit_id", "")))
        old_ver = old_user_version.get(uid)
        if old_ver:
            r["version"] = old_ver
            r["ab_role"] = old_ver
            r["in_experiment"] = old_ver in ("对照组", "实验组")
    updated["split_result"]["rows"] = new_split_rows
    updated["split_result"]["in_experiment_only"] = [
        r for r in new_split_rows if r.get("in_experiment")
    ]

    # 按新流量生成完整数据
    new_full_df = _generate_simulated_metric_data(
        new_split_rows, core=core, core_type=core_type, seed=seed,
    )
    sample = st.session_state.get("sample_result") or {}
    target_days, _ = planned_experiment_days(sample)
    new_full_df = _ensure_experiment_day_column(new_full_df, target_days, reassign=True)

    # 保留历史数据：老用户保持原值，仅追加新用户
    n_per_group = sample.get("n")
    if old_df is not None and not old_df.empty:
        id_col = "user_id" if "user_id" in old_df.columns else "unit_id"
        old_users = set(old_df[id_col].astype(str).unique())
        new_only = new_full_df[~new_full_df[id_col].astype(str).isin(old_users)]
        combined = pd.concat([old_df, new_only], ignore_index=True)
        # 截断到每组 n_per_group（统计要求的样本量），随机抽样
        if n_per_group:
            n_pg = int(n_per_group)
            import numpy as np
            ctrl_mask = combined["version"].apply(lambda v: "对照组" in str(v))
            treat_mask = combined["version"].apply(lambda v: "实验组" in str(v))
            ctrl_all = combined[ctrl_mask]
            treat_all = combined[treat_mask]
            rng = np.random.default_rng(seed)
            if len(ctrl_all) > n_pg:
                ctrl_all = ctrl_all.iloc[sorted(rng.choice(len(ctrl_all), n_pg, replace=False))]
            if len(treat_all) > n_pg:
                treat_all = treat_all.iloc[sorted(rng.choice(len(treat_all), n_pg, replace=False))]
            combined = pd.concat([ctrl_all, treat_all], ignore_index=True)
        metric_df = combined
    else:
        metric_df = new_full_df

    st.session_state.ab_metric_data = _ensure_experiment_day_column(
        metric_df, target_days, reassign=False if old_df is not None and not old_df.empty else True
    )
    _invalidate_experiment_decision()
    st.session_state.pop("ab_decision", None)
    st.session_state.pop("ab_full_rollout", None)

    # 护栏
    guard_names = st.session_state.get("guardrail_metrics_list") or []
    if guard_names:
        st.session_state.ab_guardrail_summaries = generate_guardrail_summaries(
            new_split_rows, guard_names, seed=seed, traffic_pct=target,
        )

    # 状态清零：从第 0 天重新开始
    st.session_state.ab_experiment_current_day = 0
    st.session_state.ab_experiment_status = "ready"
    st.session_state.pop("ab_analysis_result", None)
    st.session_state.pop("ab_analysis_completed", None)
    st.session_state.ab_experiment = updated
    st.session_state.ab_traffic_expand_flash = {
        "treatment_pct": float(target),
        "control_pct": float(target),
    }
    return updated


def _snapshot_expansion_result(ab_experiment: Dict[str, Any]) -> None:
    """扩量前保存当前流量下的分析结果到历史记录。"""
    result = st.session_state.get("ab_analysis_result")
    if not result:
        return
    plan = ab_experiment.get("traffic_plan", {})
    ctrl = int(round(float(plan.get("control_pct", 0))))
    treat = int(round(float(plan.get("treatment_pct", 0))))
    current = int(st.session_state.get("ab_experiment_current_day") or 0)
    # 使用实际显示的天数（已按流量调整），而非原始存储值
    target = int(st.session_state.get("ab_experiment_target_days") or 0)
    if target <= 0:
        target, _ = planned_experiment_days(st.session_state.get("sample_result"))

    history = list(st.session_state.get("ab_expansion_history") or [])
    history.append({
        "traffic_label": f"{ctrl}% vs {treat}%",
        "days_completed": current,
        "target_days": target,
        "p_value": result.get("p_value"),
        "significant": result.get("significant"),
        "abs_diff": result.get("abs_diff"),
        "rel_diff_pct": result.get("rel_diff_pct"),
        "metric_name": result.get("metric_name", "决策指标"),
    })
    st.session_state.ab_expansion_history = history


def _render_expansion_history() -> None:
    """渲染扩量历史记录。"""
    history = st.session_state.get("ab_expansion_history") or []
    if not history:
        return
    with st.expander(f"📊 扩量记录（{len(history)} 次）", expanded=True):
        for i, h in enumerate(history):
            sig = "✅ 显著" if h.get("significant") else "❌ 不显著"
            diff = h.get("abs_diff")
            rel = h.get("rel_diff_pct")
            diff_str = f"{diff:+.4f}" if isinstance(diff, (int, float)) else str(diff)
            rel_str = f"{rel:+.2f}%" if isinstance(rel, (int, float)) else str(rel)
            st.caption(
                f"{'🔵' if i == len(history) - 1 else '⚪'} "
                f"**{h['traffic_label']}** · {h['days_completed']}/{h['target_days']} 天 · "
                f"p={h.get('p_value', '—')} · 效应 {diff_str} ({rel_str}) · {sig}"
            )




def _merge_upload_with_split(df: pd.DataFrame, split_rows: List[Dict[str, Any]], id_col: str) -> pd.DataFrame:
    split_df = pd.DataFrame(split_rows)
    if "version" not in split_df.columns:
        raise ValueError("分流结果缺少 version 列。")
    key = "user_id" if "user_id" in split_df.columns else "unit_id"
    merged = df.merge(split_df[[key, "version"]], left_on=id_col, right_on=key, how="inner", suffixes=("", "_split"))
    if "version_split" in merged.columns:
        merged["version"] = merged["version_split"]
    return merged



def _render_robustness_check(result: AbAnalysisResult) -> None:
    """Bootstrap 稳健性检查：对比参数检验与 Bootstrap 结论。"""
    from ab_inference import check_robustness
    metric_df = st.session_state.get("ab_metric_data")
    if metric_df is None or metric_df.empty:
        return
    version_col = "version" if "version" in metric_df.columns else None
    metric_col = "metric_value" if "metric_value" in metric_df.columns else None
    if not version_col or not metric_col:
        return
    ctrl = metric_df[metric_df[version_col].apply(
        lambda v: "对照组" in str(v)
    )][metric_col].dropna().values
    treat = metric_df[metric_df[version_col].apply(
        lambda v: "实验组" in str(v)
    )][metric_col].dropna().values
    if len(ctrl) < 5 or len(treat) < 5:
        return

    # 构造 InferenceResult 供 check_robustness 使用
    from ab_inference import InferenceResult
    primary = InferenceResult(
        p_value=result.p_value,
        control_value=result.control_value,
        treatment_value=result.treatment_value,
        ci_low=result.ci_low,
        ci_high=result.ci_high,
        is_proportion=result.metric_type == "比例类",
        inference_type=result.inference_type or "",
        inference_type_label=result.inference_type_label or "",
        test_method=result.test_method or "",
        test_method_label=result.test_method_label or "",
        recommended_method=result.recommended_method or "",
        recommended_method_label=result.recommended_method_label or "",
        detection_summary=result.detection_summary or "",
        control_ci_low=result.control_ci_low,
        control_ci_high=result.control_ci_high,
        treatment_ci_low=result.treatment_ci_low,
        treatment_ci_high=result.treatment_ci_high,
    )
    status, msg = check_robustness(ctrl, treat, primary)
    if status == "通过":
        st.caption(f"🟢 稳健性检查：{msg}")
    else:
        st.warning(f"🟡 稳健性检查：{msg}")




def _render_cuped_result(result: AbAnalysisResult) -> None:
    """CUPED 方差缩减结果展示。"""
    from ab_inference import cuped_adjust, cuped_equivalent_sample, _welch_t, _proportion_z_test
    metric_df = st.session_state.get("ab_metric_data")
    if metric_df is None or metric_df.empty:
        return
    if "pre_metric_value" not in metric_df.columns:
        return
    # CUPED 仅对连续指标有效；比例类（0/1）协方差太小，跳过
    if result.metric_type == "比例类":
        return
    version_col = "version" if "version" in metric_df.columns else None
    if not version_col:
        return

    ctrl_mask = metric_df[version_col].apply(lambda v: "对照组" in str(v))
    treat_mask = metric_df[version_col].apply(lambda v: "实验组" in str(v))
    ctrl_y = metric_df.loc[ctrl_mask, "metric_value"].dropna().values
    treat_y = metric_df.loc[treat_mask, "metric_value"].dropna().values
    ctrl_pre = metric_df.loc[ctrl_mask, "pre_metric_value"].dropna().values
    treat_pre = metric_df.loc[treat_mask, "pre_metric_value"].dropna().values

    min_len = min(len(ctrl_y), len(ctrl_pre))
    ctrl_y, ctrl_pre = ctrl_y[:min_len], ctrl_pre[:min_len]
    min_len = min(len(treat_y), len(treat_pre))
    treat_y, treat_pre = treat_y[:min_len], treat_pre[:min_len]
    if min_len < 10:
        return

    ctrl_adj, treat_adj, reduction = cuped_adjust(ctrl_y, treat_y, ctrl_pre, treat_pre)

    is_prop = result.metric_type == "比例类"
    # CUPED 调整后的值是连续型，统一用 Welch's t
    p_c, vc, vt, ci_lo, ci_hi = _welch_t(ctrl_adj, treat_adj, result.alpha)

    eq_n = cuped_equivalent_sample(len(ctrl_y), reduction)
    diff_unit = " pp" if is_prop else ""

    st.markdown("---")
    st.caption(f"**CUPED 调整后**（方差缩减 {reduction:.0f}%）")
    c1, c2, c3 = st.columns(3)
    # 调整后的值是连续型，展示差值而非原始尺度
    c1.metric("调整后差值", f"{float(np.mean(treat_adj) - np.mean(ctrl_adj)):+.4f}")
    c2.metric("p 值", f"{p_c:.4f}")
    c3.metric("方差缩减", f"{reduction:.0f}%")
    ci_col, _ = st.columns([2, 3])
    ci_col.metric("95% CI（差值）", f"[{ci_lo:+.4f} ~ {ci_hi:+.4f}]")
    st.caption(
        f"💡 等效样本量约 {eq_n:,} 人/组（实际 {len(ctrl_y):,} 人，精度相当于多了 {eq_n - len(ctrl_y):,} 人）"
    )



def _render_analysis_results(result: AbAnalysisResult):
    is_prop = result.metric_type == "比例类"
    unit = "%" if is_prop else ""
    diff_unit = " pp" if is_prop else ""

    if "ab_cuped_enabled" not in st.session_state:
        st.session_state.ab_cuped_enabled = True

    ci_pct = int((1 - result.alpha) * 100)
    ci_label = format_diff_ci_range(result.ci_low, result.ci_high, is_prop=is_prop)
    rows = [
        {"指标": f"对照组 · {result.metric_name}", "值": f"{result.control_value:.2f}{unit}"},
        {"指标": f"实验组 · {result.metric_name}", "值": f"{result.treatment_value:.2f}{unit}"},
        {"指标": "样本量", "值": f"{result.n_control:,} / {result.n_treatment:,}"},
        {"指标": "绝对差异", "值": f"{result.abs_diff:+.2f}{diff_unit}"},
        {"指标": "相对差异", "值": f"{result.rel_diff_pct:+.2f}%"},
        {"指标": "p 值", "值": f"{result.p_value:.4f}"},
        {"指标": f"{ci_pct}% 置信区间（差值）", "值": ci_label},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        f"对照组 {ci_pct}% CI：{result.control_ci_low:.2f}{unit} ~ {result.control_ci_high:.2f}{unit} · "
        f"实验组 {ci_pct}% CI：{result.treatment_ci_low:.2f}{unit} ~ {result.treatment_ci_high:.2f}{unit}"
    )

    if result.significant:
        st.success(f"**结论：** {result.conclusion}")
    else:
        st.info(f"**结论：** {result.conclusion}")

    # CUPED 方差缩减（在稳健性检查之前）
    if st.session_state.get("ab_cuped_enabled", True):
        _render_cuped_result(result)

    # 稳健性检查
    _render_robustness_check(result)

    # 扩量记录（仅在第一个指标下方显示一次）
    if not st.session_state.get("_expansion_history_shown"):
        _render_expansion_history()
        st.session_state._expansion_history_shown = True

    fig, ax = plt.subplots(figsize=(7, 4))
    vals = [result.control_value, result.treatment_value]
    ax.bar(["对照组", "实验组"], vals, color=["#4C78A8", "#F58518"])
    ax.set_ylabel(f"{result.metric_name} ({'%' if is_prop else ''})")
    ax.set_title(result.metric_name)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _get_inference_override(metric_name: str) -> Tuple[Optional[str], Optional[str]]:
    cfg = st.session_state.get("core_metric_inference_config") or {}
    legacy = st.session_state.get("ab_inference_overrides") or {}
    item = cfg.get(metric_name) or legacy.get(metric_name) or {}
    return resolve_inference_settings(item)


def _compute_ab_cumulative_analysis(
    *,
    metric_df: pd.DataFrame,
    current_day: int,
    target_days: int,
    ab_experiment: Dict[str, Any],
    sample: Dict[str, Any],
    core_type: str,
    core_name: str,
    alpha: float,
    split_rows: List[Dict[str, Any]],
    data_source: str,
) -> bool:
    """按当前运行天数做累计分析并写入 session；成功返回 True。"""
    if current_day <= 0:
        st.session_state.pop("ab_analysis_completed", None)
        return False

    analysis_df = _filter_metric_by_current_day(
        metric_df, current_day=current_day, experiment_days=target_days
    )
    if analysis_df.empty:
        st.session_state.pop("ab_analysis_completed", None)
        return False

    version_col = "version" if "version" in analysis_df.columns else None
    if version_col is None:
        st.session_state.pop("ab_analysis_completed", None)
        st.session_state.ab_analysis_error = "数据中缺少分组信息（version 列或与分流合并失败）。"
        return False

    try:
        core_list = st.session_state.get("core_metrics_list") or [core_name]
        if core_name not in core_list:
            core_list = [core_name] + list(core_list)

        all_analyses: List[Dict[str, Any]] = []
        primary: Optional[Dict[str, Any]] = None
        for name in core_list:
            col = "metric_value" if name == core_name else core_metric_column(name)
            if col not in analysis_df.columns:
                continue
            mtype = core_type if name == core_name else _infer_core_metric_type(name, core_type)
            inf_type, test_m = _get_inference_override(name)
            result = run_ab_analysis(
                analysis_df,
                metric_col=col,
                version_col=version_col,
                core_type=mtype,
                metric_name=name,
                alpha=alpha,
                inference_type=inf_type,
                test_method=test_m,
            )
            row = analysis_result_to_dict(result)
            row["is_decision_metric"] = name == core_name
            all_analyses.append(row)
            if name == core_name:
                primary = row

        if not primary:
            inf_type, test_m = _get_inference_override(core_name)
            result = run_ab_analysis(
                analysis_df,
                metric_col="metric_value",
                version_col=version_col,
                core_type=core_type,
                metric_name=core_name,
                alpha=alpha,
                inference_type=inf_type,
                test_method=test_m,
            )
            primary = analysis_result_to_dict(result)
            primary["is_decision_metric"] = True
            all_analyses.insert(0, primary)
    except ValueError as exc:
        st.session_state.pop("ab_analysis_completed", None)
        st.session_state.pop("ab_analysis_result", None)
        st.session_state.ab_analysis_error = str(exc)
        return False

    st.session_state.pop("ab_analysis_error", None)
    st.session_state.ab_analysis_completed = True
    st.session_state.ab_analysis_result = primary
    st.session_state.ab_core_metrics_analyses = all_analyses
    cache_north_star_trend_from_session()
    return True


def _render_ab_analysis_section(
    *,
    metric_df: pd.DataFrame,
    current_day: int,
    target_days: int,
    ab_experiment: Dict[str, Any],
    sample: Dict[str, Any],
    core_name: str,
    data_source: str,
    supports_guardrails: bool = False,
    split_rows: List[Dict[str, Any]],
) -> None:
    """渲染检验结果与护栏指标（需先调用 _compute_ab_cumulative_analysis）。"""
    if current_day <= 0:
        return

    err = st.session_state.get("ab_analysis_error")
    if err:
        st.markdown("##### 检验结果")
        st.error(err)
        return

    if not st.session_state.get("ab_analysis_completed"):
        analysis_df = _filter_metric_by_current_day(
            metric_df, current_day=current_day, experiment_days=target_days
        )
        if analysis_df.empty:
            st.markdown("##### 检验结果")
            st.warning("当前运行天数下尚无可用样本，请继续推进实验天数。")
        elif "version" not in analysis_df.columns:
            st.markdown("##### 检验结果")
            st.error("数据中缺少分组信息（version 列或与分流合并失败）。")
        return

    analysis_df = _filter_metric_by_current_day(
        metric_df, current_day=current_day, experiment_days=target_days
    )
    if analysis_df.empty:
        return

    st.markdown("##### 检验结果")

    planned_total = (
        ab_experiment.get("planned_total_sample")
        or sample.get("total_sample")
        or planned_total_sample(sample)
    )
    planned_text = f" · 规划总样本 **{planned_total:,}**" if planned_total else ""
    reach_text = ""
    if planned_total and current_day >= target_days:
        reach_text = (
            " · 已达建议周期"
            if len(analysis_df) >= planned_total
            else f" · 距规划还差 **{max(0, planned_total - len(analysis_df)):,}**"
        )
    st.caption(
        f"当前按 **第 {current_day} 天** 累计样本分析（"
        f"已纳入 **{len(analysis_df):,}** 条，占明细 "
        f"{len(analysis_df) / len(metric_df) * 100:.0f}%"
        f"{planned_text}{reach_text}）。"
        " 明细仅含对照组/实验组，按日均匀累计进组。"
    )

    result_dict = st.session_state.get("ab_analysis_result") or {}
    if not result_dict:
        st.warning("暂无分析结果，请推进实验天数后重新分析。")
        return
    cq_cap, cq_cb = st.columns([5, 1])
    with cq_cap:
        st.caption(
            "统计检验方法来自 **指标配置**；详细流程见 **统计检验** 步骤。"
        )
    with cq_cb:
        cuped_on = st.checkbox(
            "CUPED", value=st.session_state.get("ab_cuped_enabled", True),
            key="ab_cuped_toggle",
            help="方差缩减（仅连续指标有效；比例类自动跳过）"
        )
        st.session_state.ab_cuped_enabled = cuped_on
    st.warning(
        "⚠️ **偷看提醒**：逐日检查 p 值会膨胀假阳性风险。"
        "本页中间结果仅供观察趋势，请以点击 **「结束实验开始决策」** 后的最终结论为准。",
        icon="👁",
    )
    field_names = {item.name for item in fields(AbAnalysisResult)}
    available = {k: result_dict[k] for k in field_names if k in result_dict}
    if len(available) < len(field_names):
        missing = field_names - set(available.keys())
        st.warning(f"分析结果不完整（缺少字段：{', '.join(sorted(missing))}），请重新运行分析。")
        return
    _render_analysis_results(AbAnalysisResult(**available))

    guards = st.session_state.get("guardrail_metrics_list") or []
    if guards and supports_guardrails:
        st.markdown("##### 护栏指标（模拟）")
        traffic_pct = _traffic_pct_from_experiment(ab_experiment)
        guard_rows = st.session_state.get("ab_guardrail_summaries")
        if not guard_rows:
            guard_rows = generate_guardrail_summaries(
                split_rows,
                guards,
                seed=int(st.session_state.get("ab_sim_seed", 42)),
                traffic_pct=traffic_pct,
            )
        st.caption(
            f"护栏指标基于 **{traffic_pct}%** 流量档位下的分流用户模拟生成"
            f"（对照/实验样本随放量变化）。"
        )
        rules = ensure_guardrail_rules(guards, st.session_state.get("guardrail_rules"))
        display_rows = [
            enrich_guardrail_row(row, rules.get(str(row.get("护栏指标", "")), default_rule_for_metric(str(row.get("护栏指标", "")))))
            for row in guard_rows
        ]
        st.session_state.ab_guardrail_display_rows = display_rows
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)


def _render_ab_traffic_overview(ab_experiment: Dict[str, Any], split_rows: List[Dict[str, Any]]) -> None:
    plan = ab_experiment.get("traffic_plan", {})
    mode = ab_experiment.get("mode")

    st.markdown("##### 流量分配")
    if mode == "seamless":
        treatment_pct = int(round(float(plan.get("treatment_pct", 20))))
        control_pct = int(round(float(plan.get("control_pct", 20))))
        holdout_pct = int(round(float(plan.get("holdout_pct", 0))))
        ap = plan.get("actual_pct", {})
        flow_rows = [
            {"分组": "实验组", "计划流量": f"{treatment_pct}%",
             "实际流量": f"{ap.get('实验组', 0):.1f}%"},
            {"分组": "对照组", "计划流量": f"{control_pct}%",
             "实际流量": f"{ap.get('对照组', 0):.1f}%"},
            {"分组": "未分流用户", "计划流量": f"{holdout_pct}%",
             "实际流量": f"{ap.get('不参与实验', 0):.1f}%"},
        ]
        st.dataframe(pd.DataFrame(flow_rows), use_container_width=True, hide_index=True)
        exp_rows = _split_experiment_rows(split_rows)
        n_pool = int(ab_experiment.get("n_users") or len(split_rows))
        planned = ab_experiment.get("planned_total_sample") or planned_total_sample(
            st.session_state.get("sample_result")
        )
        if exp_rows:
            in_exp = len(exp_rows)
            stats_rows = [
                {"指标": "全量用户池", "值": f"{n_pool:,} 人"},
                {"指标": "进入实验用户", "值": f"{in_exp:,} 人（实验组+对照组）"},
            ]
            if planned:
                pct_decimal = (treatment_pct + control_pct) / 100.0 if (treatment_pct + control_pct) > 0 else 0.4
                stats_rows.append({"指标": "目标样本量 ¹", "值": f"{planned:,} 人"})
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)
            if planned:
                st.markdown(
                    f"<small>¹ 由于仅 {treatment_pct + control_pct}% 流量进入实验，"
                    f"实际需要的全量用户数 = 目标样本量 ÷ {pct_decimal:.1f} = "
                    f"{int(planned / pct_decimal) if pct_decimal > 0 else planned:,} 人</small>",
                    unsafe_allow_html=True,
                )
    else:
        control_pct = float(plan.get("control_pct", 50.0))
        treatment_pct = float(plan.get("treatment_pct", 50.0))
        exp_rows = _split_experiment_rows(split_rows)
        n = len(exp_rows)
        if n:
            n_t = sum(1 for r in exp_rows if r["version"] == "实验组")
            n_c = n - n_t
            act_t = n_t / n * 100.0
            act_c = n_c / n * 100.0
        else:
            ap = plan.get("actual_pct", {})
            n_t = n_c = 0
            act_t = float(ap.get("实验组", treatment_pct))
            act_c = float(ap.get("对照组", control_pct))
        flow_rows = [
            {"分组": "实验组", "计划流量": f"{treatment_pct:.0f}%", "实际流量": f"{act_t:.1f}%"},
            {"分组": "对照组", "计划流量": f"{control_pct:.0f}%", "实际流量": f"{act_c:.1f}%"},
        ]
        st.dataframe(pd.DataFrame(flow_rows), use_container_width=True, hide_index=True)
        if n:
            st.caption(f"入组用户 **{n:,}** 人（实验组 {n_t:,} · 对照组 {n_c:,}）")


def _render_seamless_traffic_controls(
    ab_experiment: Dict[str, Any],
    *,
    core: Dict[str, Any],
    core_type: str,
    seed: int,
) -> None:
    plan = ab_experiment.get("traffic_plan", {})
    treatment_pct = int(round(float(plan.get("treatment_pct", 20))))
    control_pct = int(round(float(plan.get("control_pct", 20))))
    current = max(treatment_pct, control_pct)

    st.caption(
        "扩大流量后：老用户数据保持不变，仅追加新用户；预期样本量同步缩放。"
    )
    btn_cols = st.columns(3)
    for col, target in zip(btn_cols, (30, 40, 50)):
        with col:
            disabled = current >= target
            if st.button(
                f"扩大流量至 {target}%/{target}%",
                key=f"ab_expand_traffic_{target}",
                disabled=disabled,
            ):
                try:
                    _expand_traffic_and_simulate(
                        ab_experiment,
                        target,
                        core=core,
                        core_type=core_type,
                        seed=seed,
                    )
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def render_ab_experiment_simulation(ab_experiment: Dict[str, Any]):
    st.session_state.pop("_expansion_history_shown", None)
    ab_experiment = _current_ab_experiment(ab_experiment)
    mode_label = ab_experiment.get("mode_label", ab_experiment.get("mode"))
    plan = ab_experiment.get("traffic_plan", {})
    split = ab_experiment.get("split_result", {})
    split_rows = split.get("rows", [])
    core = st.session_state.get("core_metric") or {}
    sample = st.session_state.get("sample_result") or {}
    core_name = core.get("name") or sample.get("core_metric_name") or "核心指标"
    core_type = core.get("type") or sample.get("metric_type") or "比例类"
    alpha = float(sample.get("alpha", 0.05))

    head_l, head_r = st.columns([5, 1])
    with head_l:
        st.success(f"**{mode_label}** · 实验已就绪")
    with head_r:
        if st.button("重新选择实验模式", key="reset_ab_transition_btn", help="返回修改无缝衔接 / 独立启动方式"):
            from ab_transition import reset_ab_transition_choice

            reset_ab_transition_choice()
            st.rerun()

    _render_ab_traffic_overview(ab_experiment, split_rows)

    target_days, period_configured = planned_experiment_days(sample)

    # ---- 按实际流量占比调整实验天数 ----
    plan = ab_experiment.get("traffic_plan", {})
    actual_fraction = max(1, int(round(float(plan.get("treatment_pct", 50)) + float(plan.get("control_pct", 50)))))
    daily_traffic = float(sample.get("daily_traffic", 0) or 0)
    if daily_traffic <= 0:
        # 回退：从输入框或历史流量统计读取
        hist = st.session_state.get("traffic_history_stats") or {}
        daily_traffic = float(hist.get("mean_daily", 0) or 0)
    if daily_traffic <= 0:
        # 最终回退：从文本框 widget 读取
        raw = st.session_state.get("daily_traffic_input", "")
        try:
            daily_traffic = float(str(raw).strip())
        except (ValueError, TypeError):
            daily_traffic = 0.0
    if period_configured and daily_traffic > 0 and actual_fraction < 100:
        total_sample = int(sample.get("total_sample", 0) or 0)
        if total_sample > 0:
            effective_daily = daily_traffic * actual_fraction / 100.0
            adjusted = max(7, math.ceil(total_sample / effective_daily))
            if adjusted != target_days:
                st.caption(
                    f"统计要求每组 {sample.get('n', '—')} 人（共 {total_sample} 人）；"
                    f"全站日活 {daily_traffic:.0f} × 实验流量 {actual_fraction}% = 每日 {effective_daily:.0f} 人进实验；"
                    f"需要 {adjusted} 天。"
                )
                target_days = adjusted

    # 决策指标
    st.markdown("##### 决策指标")
    st.info(f"**{core_name}**（{core_type}）")

    # 数据来源
    st.markdown("##### 数据来源")
    st.caption("在「实验运行」中推进天数，检验结果随累计样本自动更新。")

    ds: DataSource = resolve_data_source()

    north_name = st.session_state.get("north_star") or sample.get("north_star") or ""

    sources = ["生成模拟数据", "上传 CSV", "实时接入"]
    cur_label = ds.label()
    default_idx = 0 if cur_label == "生成模拟数据" else (1 if cur_label == "上传 CSV" else 2)
    st.radio(
        "数据来源",
        sources,
        horizontal=True,
        key="ab_sim_data_source",
        index=default_idx,
    )
    # — 共享 CSV 上传（仅上传 CSV 模式）—
    if st.session_state.get("ab_sim_data_source") == "上传 CSV":
        with st.expander("📎 上传全量数据 CSV（可选，所有阶段共享）", expanded=False):
            from data_loader import render_shared_uploader
            shared_df = render_shared_uploader("ab")
            if shared_df is not None:
                st.session_state.ab_metric_data = shared_df

    ds.render_controls(
        split_rows=split_rows,
        core=core,
        core_name=core_name,
        core_type=core_type,
        north_name=north_name,
        target_days=target_days,
        ab_experiment=ab_experiment,
    )

    metric_df = ds.get_data()
    has_data = metric_df is not None and not metric_df.empty
    current_day = _sync_ab_experiment_runtime(target_days)

    ensure_data = ds.ensure_data if ds.supports_lazy_init else None

    analysis_ok = False
    if has_data and current_day > 0:
        analysis_ok = _compute_ab_cumulative_analysis(
            metric_df=metric_df,
            current_day=current_day,
            target_days=target_days,
            ab_experiment=ab_experiment,
            sample=sample,
            core_type=core_type,
            core_name=core_name,
            alpha=alpha,
            split_rows=split_rows,
            data_source=ds.label(),
        )

    can_finish = bool(has_data and current_day >= target_days and analysis_ok)
    _render_experiment_runtime_panel(
        target_days=target_days,
        configured=period_configured,
        has_data=has_data,
        can_finish=can_finish,
        ab_experiment=ab_experiment,
        ensure_data=ensure_data,
    )

    if (
        ab_experiment.get("mode") == "seamless"
        and ds.supports_traffic_expansion
    ):
        st.markdown("##### 扩大流量")
        _render_seamless_traffic_controls(
            ab_experiment,
            core=core,
            core_type=core_type,
            seed=int(st.session_state.get("ab_sim_seed", 42)),
        )

    if has_data and current_day > 0:
        _render_ab_analysis_section(
            metric_df=metric_df,
            current_day=current_day,
            target_days=target_days,
            ab_experiment=ab_experiment,
            sample=sample,
            core_name=core_name,
            data_source=ds.label(),
            supports_guardrails=ds.supports_guardrails,
            split_rows=split_rows,
        )

    if not has_data and ds.label() == "上传 CSV":
        st.info("请先 **上传 CSV**，再推进实验天数。")
    elif not has_data:
        st.info("请配置随机种子后点击 **「推进一天」** 开始实验。")
