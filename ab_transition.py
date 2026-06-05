"""灰度验证通过后的 A/B 衔接：无缝衔接 / 独立新实验。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

from rollout_evaluation import (
    GRAY_VALIDATION_MIN_HOURS,
    GRAY_VALIDATION_TRAFFIC_PCT,
    default_rollout_stages,
)
from ab_stats import planned_experiment_days, planned_total_sample, resolve_ab_pool_n_users
from splitting import HASH_BUCKETS, build_hash_key, hash_bucket, split_result_payload, variant_labels

DEFAULT_N_USERS = 10_000
GRAY_SALT = "gray_canary_v1"
AB_SALT = "ab_seamless_v1"


def _gray_treatment_bucket(uid: str, experiment_unit: str, gray_salt: str) -> int:
    key = build_hash_key(uid, experiment_unit, gray_salt)
    return hash_bucket(key)


def _control_bucket(uid: str, experiment_unit: str, ab_salt: str) -> int:
    key = build_hash_key(uid, experiment_unit, ab_salt)
    return hash_bucket(key)


def preserve_formal_split_result() -> None:
    """保存随机分流结果，避免 A/B 衔接覆盖后影响 AA 测试等环节。"""
    split = st.session_state.get("split_result") or {}
    if split.get("rows") and not split.get("transition_mode"):
        st.session_state.formal_split_result = split


def get_formal_split_result() -> Dict[str, Any]:
    """返回正式实验分流结果（不含 A/B 衔接生成的临时分流）。"""
    formal = st.session_state.get("formal_split_result") or {}
    if formal.get("rows"):
        return formal
    split = st.session_state.get("split_result") or {}
    if split.get("transition_mode"):
        return {}
    return split if split.get("rows") else {}


def _base_exp_design() -> str:
    sample = st.session_state.get("sample_result") or {}
    return sample.get("exp_design", "标准 AB 实验")


def build_seamless_ab_rows(
    n_users: int,
    *,
    treatment_pct: float = GRAY_VALIDATION_TRAFFIC_PCT,
    control_pct: float = GRAY_VALIDATION_TRAFFIC_PCT,
    experiment_unit: str = "user_id",
    gray_salt: str = GRAY_SALT,
    ab_salt: str = AB_SALT,
    user_id_prefix: str = "user",
) -> List[Dict[str, Any]]:
    """
    无缝衔接 A/B：
    - treatment_pct 用户保留为实验组（灰度期间已在新版本）
    - 从剩余旧版本用户中哈希抽取 control_pct 作为对照组
    - 其余为不参与实验（旧版本）
    """
    treatment_thresh = int(round(treatment_pct / 100.0 * HASH_BUCKETS))
    # 对照组占全量 control_pct，在旧版本池（100-treatment_pct）中占比为 control_pct/(100-treatment_pct)
    old_pool_pct = max(1.0, 100.0 - treatment_pct)
    control_frac_in_old = min(1.0, control_pct / old_pool_pct)
    control_thresh = int(round(control_frac_in_old * HASH_BUCKETS))

    rows: List[Dict[str, Any]] = []
    for i in range(n_users):
        uid = f"{user_id_prefix}_{i + 1}"
        gray_b = _gray_treatment_bucket(uid, experiment_unit, gray_salt)
        on_new_version = gray_b < treatment_thresh

        if on_new_version:
            ab_role = "实验组"
            version = "实验组"
            in_experiment = True
        else:
            ctrl_b = _control_bucket(uid, experiment_unit, ab_salt)
            if ctrl_b < control_thresh:
                ab_role = "对照组"
                version = "对照组"
                in_experiment = True
            else:
                ab_role = "不参与"
                version = "不参与实验"
                in_experiment = False

        rows.append(
            {
                "user_id": uid,
                "unit_id": uid,
                "experiment_unit": experiment_unit,
                "gray_version": "新版本" if on_new_version else "旧版本",
                "ab_role": ab_role,
                "version": version,
                "in_experiment": in_experiment,
            }
        )
    return rows


def build_independent_ab_rows(
    n_users: int,
    *,
    control_pct: float = 50.0,
    treatment_pct: float = 50.0,
    experiment_unit: str = "user_id",
    ab_salt: str = "ab_independent_v1",
    user_id_prefix: str = "user",
) -> List[Dict[str, Any]]:
    """独立新 A/B：全量回滚后按标准比例重新哈希分流。"""
    ratios = [control_pct, treatment_pct]
    thresholds = np.cumsum([int(round(r / 100.0 * HASH_BUCKETS)) for r in ratios])
    if thresholds[-1] < HASH_BUCKETS:
        thresholds[-1] = HASH_BUCKETS

    rows: List[Dict[str, Any]] = []
    labels = variant_labels(2)
    for i in range(n_users):
        uid = f"{user_id_prefix}_{i + 1}"
        b = _control_bucket(uid, experiment_unit, ab_salt)
        variant_idx = 0
        for j, upper in enumerate(thresholds):
            if b < upper:
                variant_idx = j
                break
        version = labels[variant_idx]
        rows.append(
            {
                "user_id": uid,
                "unit_id": uid,
                "experiment_unit": experiment_unit,
                "gray_version": "旧版本",
                "ab_role": version,
                "version": version,
                "in_experiment": True,
            }
        )
    return rows


def _count_roles(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in rows:
        v = r["version"]
        counts[v] = counts.get(v, 0) + 1
    return counts


def setup_seamless_ab_experiment(
    n_users: int = DEFAULT_N_USERS,
    *,
    experiment_unit: str = "user_id",
    treatment_pct: float = GRAY_VALIDATION_TRAFFIC_PCT,
    control_pct: float = GRAY_VALIDATION_TRAFFIC_PCT,
) -> Dict[str, Any]:
    treatment_pct = float(treatment_pct)
    control_pct = float(control_pct)
    holdout_pct = max(0.0, 100.0 - treatment_pct - control_pct)

    rows = build_seamless_ab_rows(
        n_users,
        treatment_pct=treatment_pct,
        control_pct=control_pct,
        experiment_unit=experiment_unit,
    )
    counts = _count_roles(rows)
    n = len(rows)
    actual = {k: counts.get(k, 0) / n * 100.0 for k in ["实验组", "对照组", "不参与实验"]}

    split_payload = split_result_payload(
        rows,
        exp_design=_base_exp_design(),
        labels=["对照组", "实验组", "不参与实验"],
        ratios=[control_pct, treatment_pct, holdout_pct],
        algorithm="MD5",
        experiment_unit=experiment_unit,
        is_stratified=False,
    )
    split_payload["transition_mode"] = "seamless"
    split_payload["transition_label"] = "灰度延续 A/B"
    split_payload["in_experiment_only"] = [r for r in rows if r["in_experiment"]]
    planned = planned_total_sample(st.session_state.get("sample_result"))

    return {
        "mode": "seamless",
        "mode_label": "灰度延续 A/B",
        "n_users": n_users,
        "planned_total_sample": planned,
        "traffic_plan": {
            "treatment_pct": treatment_pct,
            "control_pct": control_pct,
            "holdout_pct": holdout_pct,
            "actual_pct": actual,
        },
        "split_result": split_payload,
        "notes": [
            "实验组：灰度期间已在新版本的用户，分组标识不变",
            "对照组：从旧版本用户池中按 user_id 哈希抽取",
            f"不参与：约 {holdout_pct:.0f}% 用户继续使用旧版本，不纳入 A/B 检验",
        ],
    }


def expand_seamless_ab_traffic(
    ab_experiment: Dict[str, Any],
    *,
    treatment_pct: float,
    control_pct: float,
) -> Dict[str, Any]:
    """扩大无缝衔接 A/B 的实验组/对照组流量（同步放量）。"""
    if ab_experiment.get("mode") != "seamless":
        raise ValueError("仅无缝衔接 A/B 支持扩大流量。")
    if treatment_pct + control_pct > 100.0:
        raise ValueError("实验组与对照组流量之和不能超过 100%。")
    n_users = int(ab_experiment.get("n_users", DEFAULT_N_USERS))
    experiment_unit = (
        ab_experiment.get("split_result") or {}
    ).get("experiment_unit", "user_id")
    return setup_seamless_ab_experiment(
        n_users,
        experiment_unit=experiment_unit,
        treatment_pct=treatment_pct,
        control_pct=control_pct,
    )


def setup_independent_ab_experiment(
    n_users: int = DEFAULT_N_USERS,
    *,
    control_pct: float = 50.0,
    treatment_pct: float = 50.0,
    experiment_unit: str = "user_id",
) -> Dict[str, Any]:
    rows = build_independent_ab_rows(
        n_users,
        control_pct=control_pct,
        treatment_pct=treatment_pct,
        experiment_unit=experiment_unit,
    )
    n = len(rows)
    norm: Dict[str, int] = {"对照组": 0, "实验组": 0}
    for r in rows:
        v = str(r.get("version", ""))
        if "对照组" in v:
            norm["对照组"] += 1
        elif "实验组" in v:
            norm["实验组"] += 1
    actual = {k: norm.get(k, 0) / n * 100.0 for k in ["对照组", "实验组"]}

    split_payload = split_result_payload(
        rows,
        exp_design=_base_exp_design(),
        labels=variant_labels(2),
        ratios=[control_pct, treatment_pct],
        algorithm="MD5",
        experiment_unit=experiment_unit,
        is_stratified=False,
    )
    split_payload["transition_mode"] = "independent"
    split_payload["transition_label"] = "全新 A/B"
    split_payload["in_experiment_only"] = rows
    planned = planned_total_sample(st.session_state.get("sample_result"))

    return {
        "mode": "independent",
        "mode_label": "全新 A/B",
        "n_users": n_users,
        "planned_total_sample": planned,
        "traffic_plan": {
            "control_pct": control_pct,
            "treatment_pct": treatment_pct,
            "actual_pct": actual,
        },
        "split_result": split_payload,
        "notes": [
            "灰度流量已回滚至 0%，全量用户恢复旧版本",
            "按标准 A/B 比例重新哈希分流，样本从零累计",
            "灰度期日志仅作参考，不参与本实验检验",
        ],
    }


def apply_ab_transition(mode: str, sample: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    sample = sample or {}
    if mode == "seamless":
        pct, _ = gray_validation_stage_summary()
        treatment_pct = float(pct)
        control_pct = float(pct)
        n_users = resolve_ab_pool_n_users(
            sample,
            mode="seamless",
            treatment_pct=treatment_pct,
            control_pct=control_pct,
            default_n_users=DEFAULT_N_USERS,
        )
        return setup_seamless_ab_experiment(
            n_users,
            treatment_pct=treatment_pct,
            control_pct=control_pct,
        )
    control_pct, treatment_pct = 50.0, 50.0
    n_users = resolve_ab_pool_n_users(
        sample,
        mode="independent",
        treatment_pct=treatment_pct,
        control_pct=control_pct,
        default_n_users=DEFAULT_N_USERS,
    )
    return setup_independent_ab_experiment(
        n_users,
        control_pct=control_pct,
        treatment_pct=treatment_pct,
    )


def gray_validation_stage_summary() -> Tuple[int, int]:
    """返回灰度验证阶段的流量占比与本阶段运行小时数。"""
    cfg = st.session_state.get("experiment_launch_config") or {}
    gv = cfg.get("gray_validation_stage") or {}
    if gv:
        return (
            int(gv.get("pct", GRAY_VALIDATION_TRAFFIC_PCT)),
            int(gv.get("hours", GRAY_VALIDATION_MIN_HOURS)),
        )
    stages = st.session_state.get("rollout_stages") or default_rollout_stages()
    idx = min(st.session_state.get("rollout_current_stage", 0), len(stages) - 1)
    stage = stages[idx]
    hours = int(
        st.session_state.get("rollout_stage_elapsed_hours", GRAY_VALIDATION_MIN_HOURS)
    )
    return int(stage.get("pct", GRAY_VALIDATION_TRAFFIC_PCT)), hours


def reset_ab_transition_choice():
    """清除已选 A/B 衔接方式，回到实验方式选择页（保留灰度验证通过状态）。"""
    st.session_state.ab_transition_mode = None
    st.session_state.pop("ab_experiment", None)
    st.session_state.pop("ab_analysis_completed", None)
    st.session_state.pop("ab_metric_data", None)
    st.session_state.pop("ab_analysis_result", None)
    st.session_state.pop("ab_core_metrics_analyses", None)
    st.session_state.pop("ab_inference_overrides", None)
    st.session_state.pop("ab_north_star_trend", None)
    st.session_state.pop("ab_guardrail_display_rows", None)
    st.session_state.pop("ab_experiment_current_day", None)
    st.session_state.pop("ab_experiment_target_days", None)
    st.session_state.pop("ab_experiment_status", None)
    st.session_state.pop("ab_decision", None)
    st.session_state.pop("ab_full_rollout", None)
    st.session_state.pop("ab_guardrail_summaries", None)
    st.session_state.pop("ab_analysis_error", None)
    cfg = st.session_state.get("experiment_launch_config") or {}
    cfg.pop("ab_transition_mode", None)
    cfg.pop("ab_experiment_ready", None)
    st.session_state.experiment_launch_config = cfg


def render_ab_transition_choice():
    """灰度验证通过后，在实验模拟页选择 A/B 衔接方式。"""
    pct, hours = gray_validation_stage_summary()

    st.success(f"✅ 灰度验证通过（{pct}%流量运行{hours}小时，技术指标正常）。")
    st.markdown("请选择后续实验方式：")

    choice = st.radio(
        "后续实验方式",
        ["seamless", "independent"],
        format_func=lambda x: {
            "seamless": "灰度延续 A/B（保留已升级用户，新建对照组，推荐）",
            "independent": "全新 A/B（回滚后重新分流，更严谨）",
        }[x],
        index=0,
        key="ab_transition_radio",
        label_visibility="collapsed",
    )

    if choice == "seamless":
        st.markdown(
            f"说明：保留当前{pct}%实验组用户，并新建{pct}%对照组，"
            "直接开始A/B检验。后续可同步放量。"
        )
    else:
        st.markdown(
            "说明：回滚新版本至0%，然后重新按照标准比例（如50% vs 50%）"
            "启动A/B测试。之前的灰度数据将被丢弃，但结论最可靠。"
        )

    if st.button("确认选择并开始 A/B 实验", type="primary", key="confirm_ab_mode_sim"):
        st.session_state.ab_transition_mode = choice
        st.session_state.gray_validation_passed = True
        preserve_formal_split_result()
        ab_exp = apply_ab_transition(choice, st.session_state.get("sample_result"))
        st.session_state.ab_experiment = ab_exp
        st.session_state.ab_experiment_current_day = 0
        st.session_state.ab_experiment_status = "ready"
        target_days, _ = planned_experiment_days(st.session_state.get("sample_result"))
        st.session_state.ab_experiment_target_days = target_days
        cfg = st.session_state.get("experiment_launch_config") or {}
        cfg["ab_transition_mode"] = choice
        cfg["gray_validation_passed"] = True
        cfg["gray_validation_stage"] = {"pct": pct, "hours": hours}
        cfg["ab_experiment_ready"] = True
        st.session_state.experiment_launch_config = cfg
        st.session_state.pop("ab_analysis_completed", None)
        st.session_state.pop("ab_metric_data", None)
        st.rerun()
