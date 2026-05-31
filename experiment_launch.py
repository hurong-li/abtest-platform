"""灰度放量：仅技术稳定性验证；通过后衔接 A/B 测试。"""

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from metric_config import render_metrics_summary
from ab_transition import apply_ab_transition, preserve_formal_split_result
from rollout_evaluation import (
    GRAY_VALIDATION_MIN_HOURS,
    GRAY_VALIDATION_TRAFFIC_PCT,
    default_auto_rollout_stages,
    default_rollout_stages,
    gray_validation_eligible,
    resolve_stage_template,
)
from rollout_simulation import (
    CHANGE_TYPES,
    CSV_REQUIRED_COLUMNS,
    THRESHOLDS,
    aggregate_metrics,
    evaluate_tech_thresholds,
    hourly_trend,
    metrics_to_eval_results,
    normalize_upload_csv,
    simulate_request_window,
    validate_upload_csv,
)


def init_launch_state():
    if "rollout_stages" not in st.session_state:
        st.session_state.rollout_stages = default_rollout_stages()
    if "rollout_mode" not in st.session_state:
        st.session_state.rollout_mode = "自动放量"
    if "launch_step" not in st.session_state:
        st.session_state.launch_step = 1
    if "gray_validation_passed" not in st.session_state:
        st.session_state.gray_validation_passed = False
    if "ab_transition_mode" not in st.session_state:
        st.session_state.ab_transition_mode = None
    if "rollout_stage_elapsed_hours" not in st.session_state:
        st.session_state.rollout_stage_elapsed_hours = 0.0
    if "rollout_total_elapsed_hours" not in st.session_state:
        st.session_state.rollout_total_elapsed_hours = 0.0
    if "rollout_sim_requests" not in st.session_state:
        st.session_state.rollout_sim_requests = None
    if "rollout_gray_paused" not in st.session_state:
        st.session_state.rollout_gray_paused = False
    if "rollout_sim_seed" not in st.session_state:
        st.session_state.rollout_sim_seed = 42
    if "rollout_rpu_ph" not in st.session_state:
        st.session_state.rollout_rpu_ph = 10.0
    if "rollout_data_source" not in st.session_state:
        st.session_state.rollout_data_source = "模拟数据"
    if "rollout_sim_config" not in st.session_state:
        st.session_state.rollout_sim_config = {
            "change_type": CHANGE_TYPES[0],
            "code_quality": 80,
            "requests_per_user_per_hour": 10.0,
            "variant_config_map": {},
        }
    if "rollout_auto_advance" not in st.session_state:
        st.session_state.rollout_auto_advance = True
    if "rollout_auto_pause_severe" not in st.session_state:
        st.session_state.rollout_auto_pause_severe = True


def _reset_rollout_runtime():
    st.session_state.rollout_current_stage = 0
    st.session_state.rollout_stage_elapsed_hours = 0.0
    st.session_state.rollout_total_elapsed_hours = 0.0
    st.session_state.rollout_sim_requests = None
    st.session_state.rollout_gray_paused = False
    st.session_state.gray_validation_passed = False
    st.session_state.ab_transition_mode = None
    st.session_state.pop("ab_experiment", None)


def _get_control_label() -> str:
    split = st.session_state.get("split_result") or {}
    labels = split.get("labels") or []
    return labels[0] if labels else "A 对照组"


def _treatment_variant_config_map() -> Dict[str, Dict[str, Any]]:
    labels = st.session_state.get("experiment_basic_variant_labels") or []
    configs = st.session_state.get("experiment_basic_treatment_configs") or []
    indexed = {int(item.get("variant_index", -1)): item for item in configs}
    out: Dict[str, Dict[str, Any]] = {}
    for i, label in enumerate(labels):
        if i == 0:
            continue
        item = indexed.get(i, {})
        out[str(label)] = {
            "change_type": item.get("change_type", CHANGE_TYPES[0]),
            "code_quality": float(item.get("code_quality", 80)),
        }
    return out


def _sync_sim_config_from_widgets():
    variant_map = _treatment_variant_config_map()
    fallback_ct = CHANGE_TYPES[0]
    fallback_cq = 80.0
    if len(variant_map) == 1:
        only = next(iter(variant_map.values()))
        fallback_ct = only.get("change_type", fallback_ct)
        fallback_cq = float(only.get("code_quality", fallback_cq))
    st.session_state.rollout_sim_config = {
        "change_type": fallback_ct,
        "code_quality": fallback_cq,
        "requests_per_user_per_hour": float(st.session_state.get("rollout_rpu_ph", 10.0)),
        "variant_config_map": variant_map,
    }


def _get_requests_df() -> pd.DataFrame:
    df = st.session_state.get("rollout_sim_requests")
    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()
    return df


def _get_stage_requests_df() -> pd.DataFrame:
    df = _get_requests_df()
    if df.empty:
        return df
    idx = int(st.session_state.get("rollout_current_stage", 0))
    if "stage_index" not in df.columns:
        return df if idx == 0 else pd.DataFrame()
    return df[df["stage_index"] == idx]


def _evaluate_current_metrics() -> Dict[str, Any]:
    df = _get_stage_requests_df()
    result = evaluate_tech_thresholds(aggregate_metrics(df))
    result["has_data"] = not df.empty
    return result


def _run_simulation_window(hours: float) -> bool:
    rows = (st.session_state.get("split_result") or {}).get("rows") or []
    if not rows:
        st.warning("请先在 **分流设置** 完成用户分流后再模拟请求。")
        return False
    _sync_sim_config_from_widgets()
    cfg = st.session_state.rollout_sim_config
    start = float(st.session_state.get("rollout_total_elapsed_hours", 0.0))
    existing = _get_requests_df()
    existing = existing if not existing.empty else None
    idx = int(st.session_state.get("rollout_current_stage", 0))
    summary = st.session_state.get("experiment_launch_config") or {}
    stages = summary.get("rollout_stages") or st.session_state.get("rollout_stages") or []
    stage = stages[min(idx, len(stages) - 1)] if stages else {"pct": 100}
    traffic_pct = float(stage.get("pct", 100))
    new_df = simulate_request_window(
        rows,
        hours=hours,
        start_hour=start,
        change_type=cfg.get("change_type", CHANGE_TYPES[0]),
        code_quality=float(cfg.get("code_quality", 80)),
        requests_per_user_per_hour=cfg["requests_per_user_per_hour"],
        control_label=_get_control_label(),
        seed=int(st.session_state.get("rollout_sim_seed", 42)),
        existing=existing,
        variant_config_map=cfg.get("variant_config_map"),
        traffic_pct=traffic_pct,
        stage_index=idx,
    )
    st.session_state.rollout_sim_requests = new_df
    st.session_state.rollout_total_elapsed_hours = start + hours
    st.session_state.rollout_stage_elapsed_hours = (
        float(st.session_state.get("rollout_stage_elapsed_hours", 0.0)) + hours
    )
    eval_out = _evaluate_current_metrics()
    summary = st.session_state.get("experiment_launch_config") or _build_launch_summary()
    if eval_out["has_high"] and summary.get("rollout_auto_pause_severe", True):
        st.session_state.rollout_gray_paused = True
    return True


def _metrics_ok_for_advance(summary: Dict[str, Any], eval_out: Dict[str, Any]) -> bool:
    if not eval_out.get("has_data", True):
        return False
    if not eval_out["tech_pass"] or st.session_state.get("rollout_gray_paused"):
        return False
    if summary.get("rollout_mode") == "自动放量" and summary.get("rollout_auto_advance", True):
        return bool(eval_out.get("can_auto_advance"))
    return True


def _render_threshold_table():
    rows = []
    for name, th in THRESHOLDS.items():
        if th["unit"] == "rate":
            rows.append(
                {
                    "指标": name,
                    "低风险": f"< {th['low'] * 100:.3f}%",
                    "中风险": f"{th['low'] * 100:.3f}% ~ {th['high'] * 100:.3f}%",
                    "高风险": f"> {th['high'] * 100:.3f}%",
                }
            )
        else:
            rows.append(
                {
                    "指标": name,
                    "低风险": f"< {th['low']:.0f} ms",
                    "中风险": f"{th['low']:.0f} ~ {th['high']:.0f} ms",
                    "高风险": f"> {th['high']:.0f} ms",
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_metrics_trend(requests: pd.DataFrame):
    trend = hourly_trend(requests)
    if trend.empty:
        return
    fig, ax1 = plt.subplots(figsize=(8, 3))
    ax1.plot(trend["hour"], trend["HTTP 5xx 错误率(%)"], label="HTTP 5xx (%)", color="#e74c3c")
    ax1.set_xlabel("累计小时")
    ax1.set_ylabel("5xx 错误率 (%)", color="#e74c3c")
    ax2 = ax1.twinx()
    ax2.plot(trend["hour"], trend["P99 响应时间(ms)"], label="P99 (ms)", color="#3498db")
    ax2.set_ylabel("P99 (ms)", color="#3498db")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _stage_runtime_hours(stage: Dict[str, Any]) -> float:
    return float(st.session_state.get("rollout_stage_elapsed_hours", 0.0))


def _stage_dwell_met(stage: Dict[str, Any]) -> bool:
    return _stage_runtime_hours(stage) >= float(stage["hours"])


def _render_gray_validation_progress(stage: Dict[str, Any], eval_out: Dict[str, Any]):
    pct_ok = stage["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT
    hours_ok = _stage_runtime_hours(stage) >= GRAY_VALIDATION_MIN_HOURS
    tech_ok = eval_out["tech_pass"] and eval_out.get("has_data", True)

    st.markdown("##### 灰度验证进度")
    checks = [
        (pct_ok, f"流量 ≥ {GRAY_VALIDATION_TRAFFIC_PCT}%（当前 {stage['pct']}%）"),
        (hours_ok, f"本阶段已运行 ≥ {GRAY_VALIDATION_MIN_HOURS} 小时（当前 {_stage_runtime_hours(stage):.0f}h）"),
        (tech_ok, "技术指标无严重告警"),
    ]
    for ok, label in checks:
        icon = "✅" if ok else "⬜"
        st.markdown(f"{icon} {label}")

    if pct_ok and hours_ok and tech_ok:
        st.success("已满足灰度验证条件，可确认通过并选择 A/B 衔接方式。")
    else:
        missing = []
        if not pct_ok:
            missing.append(f"放量至 {GRAY_VALIDATION_TRAFFIC_PCT}%")
        if not hours_ok:
            missing.append(f"继续运行 {GRAY_VALIDATION_MIN_HOURS - _stage_runtime_hours(stage):.0f} 小时")
        if not tech_ok:
            missing.append("修复技术严重告警")
        st.caption("待完成：" + " · ".join(missing))


def _prerequisites_ok() -> bool:
    return bool(st.session_state.get("core_metric") and st.session_state.get("core_metrics_list"))


def _read_rollout_stages() -> List[Dict[str, int]]:
    stages = []
    for i in range(len(st.session_state.rollout_stages)):
        stages.append(
            {
                "pct": int(st.session_state.get(f"rollout_pct_{i}", 5)),
                "hours": int(st.session_state.get(f"rollout_hours_{i}", 2)),
            }
        )
    return stages


LAUNCH_STEP_LABELS = ["放量计划", "监控告警", "确认启动"]


def render_launch_progress():
    step = st.session_state.launch_step
    parts: List[str] = []
    for i, label in enumerate(LAUNCH_STEP_LABELS[:step], start=1):
        parts.append(f"**{label}**" if i == step else label)
    st.markdown(" · ".join(parts))


def _render_manual_rollout_ladder():
    """手动放量：自定义灰度阶梯（流量 + 停留时间）。"""
    st.markdown("##### 灰度阶梯")
    st.caption(
        "自定义各阶段流量与最短停留时间；全部阶段技术监控正常后可进入下一阶段。"
    )

    if st.button("+ 添加阶段", key="rollout_add_stage"):
        last_pct = (
            st.session_state.rollout_stages[-1]["pct"]
            if st.session_state.rollout_stages
            else 0
        )
        st.session_state.rollout_stages.append(
            {"pct": min(100, last_pct + 10), "hours": 4}
        )
        st.rerun()

    to_del = []
    for i, stage in enumerate(st.session_state.rollout_stages):
        tmpl = resolve_stage_template(int(stage["pct"]), i)
        st.caption(f"**{tmpl['title']}** · {tmpl['duration_hint']}")
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            st.number_input(
                "流量 (%)",
                min_value=1,
                max_value=100,
                value=int(stage["pct"]),
                step=1,
                key=f"rollout_pct_{i}",
            )
        with c2:
            st.number_input(
                "停留 (小时)",
                min_value=1,
                max_value=720,
                value=int(stage["hours"]),
                step=1,
                key=f"rollout_hours_{i}",
            )
        with c3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if len(st.session_state.rollout_stages) > 1 and st.button(
                "删", key=f"rollout_del_{i}"
            ):
                to_del.append(i)
    for idx in reversed(to_del):
        st.session_state.rollout_stages.pop(idx)
        st.rerun()


def _render_auto_rollout_rules():
    """自动放量：展示预设路径与推进规则（隐藏可编辑阶梯）。"""
    st.markdown("##### 自动放量规则")
    st.caption(
        f"系统按预设路径自动推进：**5% → {GRAY_VALIDATION_TRAFFIC_PCT}%（灰度验证）**；"
        "到达 20% 并完成验证后衔接 A/B 实验，不再继续放量至全量。"
    )

    st.checkbox(
        "全部技术指标为低风险时，才允许进入下一阶段",
        value=st.session_state.get("rollout_auto_advance", True),
        key="rollout_auto_advance",
    )
    st.checkbox(
        "触发技术严重告警时，自动暂停灰度",
        value=st.session_state.get("rollout_auto_pause_severe", True),
        key="rollout_auto_pause_severe",
    )

    st.markdown("**预设放量路径**")
    preview_rows = []
    for i, stage in enumerate(default_auto_rollout_stages()):
        tmpl = resolve_stage_template(int(stage["pct"]), i)
        preview_rows.append(
            {
                "阶段": tmpl["title"],
                "流量": f"{stage['pct']}%",
                "最短停留(小时)": stage["hours"],
                "时长建议": tmpl["duration_hint"],
            }
        )
    st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    st.info(
        f"**灰度验证节点**：流量达到 **{GRAY_VALIDATION_TRAFFIC_PCT}%** 后，"
        f"至少运行 **{GRAY_VALIDATION_MIN_HOURS} 小时** 且技术指标正常，"
        "方可确认通过并进入 A/B 实验衔接。"
    )


def render_step_rollout_plan():
    st.markdown("### 放量计划设置")
    st.caption(
        "灰度阶段**仅检验技术指标**（5 分钟窗口）。核心指标与护栏指标在灰度验证通过、"
        "启动 A/B 测试后再开始统计检验。"
    )

    rollout_mode = st.radio(
        "放量模式",
        ["自动放量", "手动放量"],
        index=0 if st.session_state.rollout_mode == "自动放量" else 1,
        horizontal=True,
        key="rollout_mode_radio",
    )
    st.session_state.rollout_mode = rollout_mode

    if rollout_mode == "手动放量":
        _render_manual_rollout_ladder()
    else:
        _render_auto_rollout_rules()

    if st.button("下一步：技术监控配置 →", type="primary", key="rollout_next"):
        if rollout_mode == "自动放量":
            st.session_state.rollout_stages = default_auto_rollout_stages()
            stages = list(st.session_state.rollout_stages)
        else:
            stages = _read_rollout_stages()
            st.session_state.rollout_stages = stages
        if not stages:
            st.error("请至少添加一个灰度阶段。")
            return
        st.session_state.launch_step = 2
        st.rerun()


def render_step_monitoring():
    st.markdown("### 技术监控配置（灰度专用）")
    st.info(
        "灰度期间**不检验**核心指标与护栏指标，仅监测平台预设技术指标。"
        "业务指标在 A/B 测试启动后按样本量计算器中的设计进行检验。"
    )

    st.markdown("##### 阈值告警规则")
    _render_threshold_table()
    st.caption(
        "高风险 → 严重告警并暂停灰度；中风险 → 警告但可继续（自动放量需全部低风险方可推进）。"
    )

    st.markdown("##### 模拟引擎参数")
    labels = st.session_state.get("experiment_basic_variant_labels") or []
    configs = st.session_state.get("experiment_basic_treatment_configs") or []
    if configs and labels:
        st.markdown("##### 实验组改动（来自实验基础配置）")
        indexed = {int(item.get("variant_index", -1)): item for item in configs}
        for i, label in enumerate(labels):
            if i == 0:
                continue
            item = indexed.get(i, {})
            st.caption(
                f"**{label}**：{item.get('change_type', '—')} · "
                f"代码质量 {item.get('code_quality', '—')}"
            )
    else:
        st.caption("请先在 **实验基础配置** 中为各实验组设置改动类型与代码质量。")
    st.number_input(
        "每用户每小时请求数",
        min_value=1.0,
        max_value=1000.0,
        step=1.0,
        key="rollout_rpu_ph",
        help="泊松分布均值 λ，用于请求级随机模拟。",
    )

    st.radio(
        "监控数据来源",
        ["模拟数据", "上传真实数据"],
        index=0 if st.session_state.rollout_data_source == "模拟数据" else 1,
        horizontal=True,
        key="rollout_data_source_radio",
    )
    st.caption(
        f"上传 CSV 需包含列：{', '.join(CSV_REQUIRED_COLUMNS)}。"
        "若已上传真实数据，运行时将优先使用真实数据。"
    )

    st.markdown("##### 核心 / 护栏指标（A/B 阶段启用）")
    core = st.session_state.get("core_metric", {})
    guards = st.session_state.get("guardrail_metrics_list", [])
    st.write(
        f"决策指标：**{core.get('name', '—')}**（{core.get('type', '—')}）· "
        f"护栏：**{', '.join(guards) if guards else '未配置'}**"
    )
    st.caption("以上指标将在您选择「灰度延续 A/B」或「全新 A/B」并开始实验后纳入检验。")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("← 上一步", key="monitor_back"):
            st.session_state.launch_step = 1
            st.rerun()
    with c2:
        if st.button("下一步：确认启动 →", type="primary", key="monitor_next"):
            st.session_state.rollout_data_source = st.session_state.rollout_data_source_radio
            _sync_sim_config_from_widgets()
            st.session_state.launch_step = 3
            st.rerun()


def _build_launch_summary() -> Dict[str, Any]:
    return {
        "north_star": st.session_state.get("north_star"),
        "core_metrics": st.session_state.get("core_metrics_list", []),
        "core_metric": st.session_state.get("core_metric"),
        "guardrails": st.session_state.get("guardrail_metrics_list", []),
        "sample": st.session_state.get("sample_result"),
        "aa_passed": (st.session_state.get("aa_report") or {}).get("uniformity", {}).get("pass"),
        "rollout_stages": list(st.session_state.rollout_stages),
        "rollout_mode": st.session_state.rollout_mode,
        "rollout_auto_advance": st.session_state.get("rollout_auto_advance", True),
        "rollout_auto_pause_severe": st.session_state.get(
            "rollout_auto_pause_severe", True
        ),
        "rollout_sim_config": dict(st.session_state.get("rollout_sim_config", {})),
        "rollout_data_source": st.session_state.get("rollout_data_source", "模拟数据"),
        "gray_validation_passed": st.session_state.get("gray_validation_passed"),
        "ab_transition_mode": st.session_state.get("ab_transition_mode"),
        "exp_design": (st.session_state.get("sample_result") or {}).get("exp_design", "标准 AB 实验"),
    }


def render_step_confirm_launch():
    st.markdown("### 确认启动灰度")
    summary = _build_launch_summary()

    with st.expander("实验与指标摘要", expanded=True):
        render_metrics_summary()

    st.markdown("##### 灰度放量计划")
    mode = summary["rollout_mode"]
    st.write(f"放量模式：**{mode}** · 灰度期仅技术监控")
    sim_cfg = summary.get("rollout_sim_config") or {}
    if summary.get("rollout_data_source") == "模拟数据":
        labels = st.session_state.get("experiment_basic_variant_labels") or []
        configs = st.session_state.get("experiment_basic_treatment_configs") or []
        tc_bits = []
        indexed = {int(item.get("variant_index", -1)): item for item in configs}
        for i, label in enumerate(labels):
            if i == 0:
                continue
            item = indexed.get(i, {})
            tc_bits.append(f"{label}:{item.get('change_type', '—')}")
        st.caption(
            f"模拟：{' · '.join(tc_bits) if tc_bits else sim_cfg.get('change_type', '—')} · "
            f"λ={sim_cfg.get('requests_per_user_per_hour', 10)}/用户/小时"
        )
    else:
        st.caption("监控数据：上传真实 CSV")
    if mode == "自动放量":
        auto_bits = []
        if summary.get("rollout_auto_advance", True):
            auto_bits.append("条件满足自动推进")
        if summary.get("rollout_auto_pause_severe", True):
            auto_bits.append("严重告警自动暂停")
        if auto_bits:
            st.caption("规则：" + " · ".join(auto_bits))
    st.dataframe(
        pd.DataFrame(
            [{"阶段": i + 1, "流量": f"{x['pct']}%", "停留(小时)": x["hours"]} for i, x in enumerate(summary["rollout_stages"])]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.checkbox(
        "我已确认：灰度阶段仅做技术稳定性验证，业务指标在 A/B 测试启动后检验。",
        key="launch_confirm_check",
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("← 上一步", key="confirm_back"):
            st.session_state.launch_step = 2
            st.rerun()
    with c2:
        if st.button("启动灰度验证", type="primary", key="confirm_launch_btn"):
            if not st.session_state.get("launch_confirm_check"):
                st.error("请先勾选确认项。")
                return
            st.session_state.experiment_launch_config = _build_launch_summary()
            st.session_state.experiment_launched = True
            st.session_state.experiment_launch_time = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            _reset_rollout_runtime()
            st.rerun()


def _render_technical_results(eval_out: Dict[str, Any], stage_pct: Optional[int] = None):
    if not eval_out.get("has_data", True):
        pct_label = f"{stage_pct}% 流量" if stage_pct is not None else "当前阶段流量"
        st.info(
            f"尚无本阶段监控数据。请点击 **+ 模拟 1 小时（{pct_label}）** "
            f"或 **+ 模拟 5 小时（{pct_label}）** 生成指标。"
        )
        return
    rows = metrics_to_eval_results(eval_out)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if eval_out.get("auto_pause") or st.session_state.get("rollout_gray_paused"):
        st.error("技术指标异常，灰度已暂停。请检查版本并考虑回滚。")
    elif eval_out.get("has_medium"):
        st.warning("部分指标达中风险，建议人工关注；手动放量可继续，自动放量需全部低风险。")
    elif eval_out.get("all_low"):
        st.success("所有技术指标处于低风险区间。")
    else:
        st.info("暂无足够请求数据，指标为健康基准值。")


def _render_data_source_panel(summary: Dict[str, Any]):
    use_real = summary.get("rollout_data_source", "模拟数据") == "上传真实数据"
    toggle = st.toggle(
        "使用上传的真实数据",
        value=use_real,
        key="rollout_use_real_data_toggle",
        help="开启后优先使用 CSV 真实数据，关闭则使用请求级随机模拟。",
    )
    st.session_state.rollout_data_source = "上传真实数据" if toggle else "模拟数据"

    if toggle:
        uploaded = st.file_uploader(
            "上传监控 CSV",
            type=["csv"],
            key="rollout_monitor_csv",
        )
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"无法读取 CSV：{exc}")
                return
            ok, msg = validate_upload_csv(raw)
            if not ok:
                st.error(msg)
                return
            st.session_state.rollout_sim_requests = normalize_upload_csv(raw)
            eval_out = _evaluate_current_metrics()
            summary_cfg = st.session_state.get("experiment_launch_config") or _build_launch_summary()
            if eval_out["has_high"] and summary_cfg.get("rollout_auto_pause_severe", True):
                st.session_state.rollout_gray_paused = True
            st.success(f"已加载 {len(st.session_state.rollout_sim_requests):,} 条请求记录。")
        elif _get_requests_df().empty:
            st.caption("请上传包含必需列的 CSV 文件。")
    else:
        cfg = summary.get("rollout_sim_config") or st.session_state.get("rollout_sim_config", {})
        labels = st.session_state.get("experiment_basic_variant_labels") or []
        configs = st.session_state.get("experiment_basic_treatment_configs") or []
        tc_bits = []
        indexed = {int(item.get("variant_index", -1)): item for item in configs}
        for i, label in enumerate(labels):
            if i == 0:
                continue
            item = indexed.get(i, {})
            tc_bits.append(f"{label}:{item.get('change_type', '—')}")
        st.caption(
            f"实验组改动：{' · '.join(tc_bits) if tc_bits else cfg.get('change_type', '—')} · "
            f"λ={cfg.get('requests_per_user_per_hour', 10)}/用户/小时"
        )


def _render_running_status(summary: Dict[str, Any]):
    st.markdown("---")
    st.markdown("### 灰度运行中")
    st.caption(f"启动时间：{st.session_state.get('experiment_launch_time', '—')}")

    stages = summary["rollout_stages"]
    idx = min(st.session_state.get("rollout_current_stage", 0), len(stages) - 1)
    stage = stages[idx]

    if st.session_state.get("ab_transition_mode"):
        mode_label = "灰度延续 A/B" if st.session_state.ab_transition_mode == "seamless" else "全新 A/B"
        gv = (summary.get("gray_validation_stage") or {})
        pct = gv.get("pct", GRAY_VALIDATION_TRAFFIC_PCT)
        hours = gv.get("hours", GRAY_VALIDATION_MIN_HOURS)
        if not st.session_state.get("ab_experiment"):
            preserve_formal_split_result()
            ab_exp = apply_ab_transition(
                st.session_state.ab_transition_mode,
                st.session_state.get("sample_result"),
            )
            st.session_state.ab_experiment = ab_exp
        st.success(f"## 【灰度验证通过】")
        st.markdown(
            f"您的新版本已成功通过**技术稳定性**测试（**{pct}%** 流量运行 **{hours}** 小时，无严重告警）。"
        )
        st.info(
            f"已选择：**{mode_label}**。A/B 分流与模拟已自动生成，请查看左侧 **开启 A/B 实验**；"
            "核心指标与护栏指标将在该页检验。"
        )
        if st.button("前往开启 A/B 实验 →", type="primary", key="goto_ab_sim"):
            st.session_state.workflow_step = "sim"
            st.rerun()
        return

    if st.session_state.get("gray_validation_passed") and not st.session_state.get(
        "ab_transition_mode"
    ):
        st.info("灰度验证已通过，请前往 **开启 A/B 实验** 选择后续实验方式。")
        if st.button("前往开启 A/B 实验 →", type="primary", key="goto_ab_sim_from_launch"):
            st.session_state.workflow_step = "sim"
            st.rerun()
        return

    tmpl = resolve_stage_template(stage["pct"], idx)
    elapsed = _stage_runtime_hours(stage)
    dwell_met = _stage_dwell_met(stage)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("当前阶段", tmpl["title"])
    c2.metric("流量", f"{stage['pct']}%")
    c3.metric("本阶段已运行", f"{elapsed:.0f} 小时")
    c4.metric("本阶段需停留", f"{stage['hours']} 小时")

    st.warning("灰度阶段仅检验**技术指标**；核心指标与护栏指标在 A/B 测试启动后检验。")

    if st.session_state.get("rollout_gray_paused"):
        st.error("⚠️ 灰度已暂停（技术指标高风险）。修复问题后可人工恢复。")
        if st.button("人工确认恢复灰度", key="rollout_resume_gray"):
            st.session_state.rollout_gray_paused = False
            st.rerun()

    requests_df = _get_stage_requests_df()
    n_requests = len(requests_df)

    with st.expander("数据来源 / 模拟时间推进", expanded=idx == 0 and elapsed < GRAY_VALIDATION_MIN_HOURS):
        _render_data_source_panel(summary)
        use_sim = st.session_state.get("rollout_data_source", "模拟数据") == "模拟数据"
        if use_sim:
            stage_pct = int(stage["pct"])
            st.caption(
                f"当前灰度流量 **{stage_pct}%**。"
                "模拟仅推进本阶段时间与监控数据，不会自动切换流量阶段；"
                "满足停留时间后请手动点击「进入下一阶段」。"
            )
            dc1, dc2, dc3, dc4 = st.columns(4)
            with dc1:
                if st.button(f"+ 模拟 1 小时（{stage_pct}% 流量）", key="sim_add_1h"):
                    if _run_simulation_window(1.0):
                        st.rerun()
            with dc2:
                if st.button(f"+ 模拟 5 小时（{stage_pct}% 流量）", key="sim_add_5h"):
                    if _run_simulation_window(5.0):
                        st.rerun()
            with dc3:
                if st.button("跳至 20% 灰度验证阶段", key="sim_jump_20"):
                    for i, s in enumerate(stages):
                        if s["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT:
                            st.session_state.rollout_current_stage = i
                            st.session_state.rollout_stage_elapsed_hours = float(GRAY_VALIDATION_MIN_HOURS)
                            break
                    else:
                        st.session_state.rollout_current_stage = min(1, len(stages) - 1)
                        st.session_state.rollout_stage_elapsed_hours = float(GRAY_VALIDATION_MIN_HOURS)
                    st.rerun()
            with dc4:
                st.metric("本阶段请求", f"{n_requests:,}")
                st.caption(f"灰度流量 {stage_pct}%")
        else:
            st.metric("已加载请求", f"{n_requests:,}")

    stage_pct = int(stage["pct"])
    st.markdown(f"##### 技术监控 · {stage_pct}% 流量 · {tmpl['duration_hint']}")
    if requests_df.empty:
        st.caption(f"指标将按本阶段 **{stage_pct}%** 灰度流量计算；请先模拟或上传数据。")
    else:
        sim_pct = stage_pct
        if "traffic_pct" in requests_df.columns:
            sim_pct = int(requests_df["traffic_pct"].iloc[0])
        st.caption(
            f"以下指标基于 **{sim_pct}%** 灰度流量、"
            f"本阶段累计 **{elapsed:.0f}** 小时、**{n_requests:,}** 条请求。"
        )
    eval_out = _evaluate_current_metrics()
    _render_technical_results(eval_out, stage_pct=stage_pct)

    if not requests_df.empty:
        with st.expander("分版本指标", expanded=False):
            variant_rows = []
            for variant, grp in requests_df.groupby("variant"):
                vm = aggregate_metrics(grp)
                variant_rows.append(
                    {
                        "版本": variant,
                        "请求数": len(grp),
                        "HTTP 5xx": f"{vm['HTTP 5xx 错误率'] * 100:.4f}%",
                        "P99 (ms)": f"{vm['P99 响应时间']:.1f}",
                        "JS 异常": f"{vm['JS 异常率'] * 100:.4f}%",
                        "日志丢失": f"{vm['日志丢失率'] * 100:.4f}%",
                    }
                )
            st.dataframe(pd.DataFrame(variant_rows), use_container_width=True, hide_index=True)
        if use_sim or "timestamp_hour" in requests_df.columns:
            st.markdown("##### 指标趋势（按小时）")
            _render_metrics_trend(requests_df)

    _render_gray_validation_progress(stage, eval_out)

    metrics_ok = _metrics_ok_for_advance(summary, eval_out)
    can_advance = (
        idx < len(stages) - 1
        and dwell_met
        and metrics_ok
        and not gray_validation_eligible(stage["pct"], int(elapsed))
    )
    if can_advance:
        next_stage = stages[idx + 1]
        label = f"进入下一阶段：{next_stage['pct']}% 流量 →"
        if st.button(label, type="secondary", key="advance_stage_btn"):
            st.session_state.rollout_current_stage = idx + 1
            st.session_state.rollout_stage_elapsed_hours = 0.0
            st.rerun()
    elif idx < len(stages) - 1:
        if not dwell_met:
            st.caption(
                f"本阶段还需运行 **{max(0, stage['hours'] - elapsed):.0f}** 小时且技术正常后，"
                f"可进入 **{stages[idx + 1]['pct']}%** 流量阶段。"
            )
        elif not metrics_ok:
            if eval_out.get("has_high") or st.session_state.get("rollout_gray_paused"):
                st.caption("存在高风险指标，「进入下一阶段」已禁用。")
            elif summary.get("rollout_mode") == "自动放量" and not eval_out.get("can_auto_advance"):
                st.caption("存在中风险指标；自动放量需全部低风险方可进入下一阶段。")

    eligible = (
        gray_validation_eligible(stage["pct"], int(elapsed))
        and eval_out["tech_pass"]
        and not st.session_state.get("rollout_gray_paused")
    )
    if eligible:
        st.markdown("---")
        if st.button("确认：灰度验证通过 →", type="primary", key="gray_pass_btn"):
            st.session_state.gray_validation_passed = True
            cfg = st.session_state.get("experiment_launch_config") or _build_launch_summary()
            cfg["gray_validation_passed"] = True
            cfg["gray_validation_stage"] = {
                "pct": stage["pct"],
                "hours": int(elapsed),
            }
            st.session_state.experiment_launch_config = cfg
            st.session_state.workflow_step = "sim"
            st.rerun()
    elif not eval_out["tech_pass"]:
        st.error("存在技术严重告警，请先修复后再继续灰度或回滚。")


def render_experiment_launch():
    st.caption("灰度仅验证技术稳定性；通过后衔接 A/B 测试（核心 / 护栏指标在 A/B 阶段检验）。")

    if not _prerequisites_ok():
        st.warning("请先在 **指标配置** 保存核心指标，并在 **样本量计算器** 中保存 **决策指标参数**。")
        return

    init_launch_state()

    if st.session_state.get("experiment_launched"):
        summary = st.session_state.get("experiment_launch_config") or _build_launch_summary()
        _render_running_status(summary)
        if st.button("结束本次灰度（重新配置）", key="reset_gray_launch"):
            st.session_state.experiment_launched = False
            st.session_state.launch_step = 1
            _reset_rollout_runtime()
            st.session_state.rollout_stages = default_rollout_stages()
            st.session_state.pop("split_result", None)
            st.rerun()
        return

    render_launch_progress()
    st.markdown("---")

    step = st.session_state.launch_step
    if step == 1:
        render_step_rollout_plan()
    elif step == 2:
        render_step_monitoring()
    else:
        render_step_confirm_launch()
