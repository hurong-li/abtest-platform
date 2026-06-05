"""灰度放量：技术稳定性 + 业务阈值监控；通过后衔接 A/B 测试。"""

from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from workflow_nav import go_to_workflow_step
from guardrail_config import BOUND_TWO_SIDED, default_rule_for_metric, evaluate_guardrail_status, format_acceptable_range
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
    CHANGE_TYPE_METRICS,
    CHANGE_TYPES,
    get_metric_names_for,
    get_thresholds_for,
    CODE_QUALITY_SCORE_INTRO,
    CSV_REQUIRED_COLUMNS,
    THRESHOLDS,
    aggregate_metrics,
    code_quality_score_formula_html,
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
    ct = _get_current_change_type()
    result = evaluate_tech_thresholds(aggregate_metrics(df), change_type=ct)
    result["has_data"] = not df.empty

    # 单独评估新版本（不会被旧版本大池子稀释）
    if not df.empty and "variant" in df.columns:
        variants = df["variant"].unique()
        # 找实验组/非对照组的变体
        treat_variants = [v for v in variants if "对照" not in str(v) and "control" not in str(v).lower()]
        if treat_variants:
            treat_df = df[df["variant"].isin(treat_variants)]
            if len(treat_df) > 10:
                treat_result = evaluate_tech_thresholds(aggregate_metrics(treat_df), change_type=ct)
                # 仅存储供分版本对比使用，不混入整体评估
                result["treat_details"] = treat_result
    return result


def _run_simulation_window(hours: float) -> bool:
    rows = (st.session_state.get("split_result") or {}).get("rows") or []
    if not rows:
        # 尝试从 formal_split_result 恢复
        formal = st.session_state.get("formal_split_result") or {}
        rows = formal.get("rows") or []
    if not rows:
        st.warning("未找到分流结果。请返回 **分流设置** 重新执行随机分流。")
        return False
    _sync_sim_config_from_widgets()
    cfg = st.session_state.rollout_sim_config
    start = float(st.session_state.get("rollout_total_elapsed_hours", 0.0))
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




def _get_current_change_type() -> str:
    """从实验组配置中读取第一个改动类型。"""
    configs = st.session_state.get("experiment_basic_treatment_configs") or []
    if configs:
        return str(configs[0].get("change_type", CHANGE_TYPES[0]))
    return CHANGE_TYPES[0]

def _render_threshold_table():
    """展示当前改动类型对应的 4 项技术指标阈值。"""
    ct = _get_current_change_type()
    metrics = CHANGE_TYPE_METRICS.get(ct, CHANGE_TYPE_METRICS["后端接口逻辑变更"])
    rows = []
    for name, low, high, unit in metrics:
        if unit in ("rate", "score"):
            rows.append({
                "指标": name,
                "低风险": f"< {low * 100 if unit == 'rate' else low:.3f}{'%' if unit == 'rate' else ''}",
                "中风险": f"{low * 100 if unit == 'rate' else low:.3f} ~ {high * 100 if unit == 'rate' else high:.3f}{'%' if unit == 'rate' else ''}",
                "高风险": f"> {high * 100 if unit == 'rate' else high:.3f}{'%' if unit == 'rate' else ''}",
            })
        elif unit == "count_per_hour":
            rows.append({
                "指标": name,
                "低风险": f"< {low:.0f} 次/h",
                "中风险": f"{low:.0f} ~ {high:.0f} 次/h",
                "高风险": f"> {high:.0f} 次/h",
            })
        else:
            rows.append({
                "指标": name,
                "低风险": f"< {low:.0f} ms",
                "中风险": f"{low:.0f} ~ {high:.0f} ms",
                "高风险": f"> {high:.0f} ms",
            })
    st.caption(f"当前改动类型：**{ct}**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_metrics_trend(requests: pd.DataFrame):
    trend = hourly_trend(requests)
    if trend.empty:
        return
    fig, ax1 = plt.subplots(figsize=(8, 3))
    line1, = ax1.plot(trend["hour"], trend["HTTP 5xx 错误率(%)"], color="#e74c3c", linewidth=2, label="HTTP 5xx 错误率")
    ax1.set_xlabel("累计小时")
    ax1.set_ylabel("5xx 错误率 (%)", color="#e74c3c")
    ax1.tick_params(axis='y', colors='#e74c3c')
    ax2 = ax1.twinx()
    line2, = ax2.plot(trend["hour"], trend["P99 响应时间(ms)"], color="#3498db", linewidth=2, label="P99 响应时间")
    ax2.set_ylabel("P99 (ms)", color="#3498db")
    ax2.tick_params(axis='y', colors='#3498db')
    # 图例
    lines = [line1, line2]
    ax1.legend(lines, [l.get_label() for l in lines], loc='upper left', fontsize=8)
    ax1.set_title("技术指标趋势", fontweight='bold')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _stage_runtime_hours(stage: Dict[str, Any]) -> float:
    return float(st.session_state.get("rollout_stage_elapsed_hours", 0.0))


def _stage_dwell_met(stage: Dict[str, Any]) -> bool:
    return _stage_runtime_hours(stage) >= float(stage["hours"])



def _render_gray_metric_monitoring() -> None:
    """灰度期间：核心指标阈值监控 + 护栏指标阈值检查（不做统计检验）。"""
    core_list = st.session_state.get("core_metrics_list") or []
    guard_list = st.session_state.get("guardrail_metrics_list") or []
    rules = st.session_state.get("guardrail_rules") or {}
    if not core_list and not guard_list:
        return

    st.markdown("##### 业务指标灰度监控（仅阈值比较）")

    # 核心指标：检查是否触发下跌告警
    import numpy as np
    metric_df = st.session_state.get("rollout_sim_requests")

    # 等用户点击模拟按钮后才生成数据（与技術指标行为一致）
    requests_df = _get_stage_requests_df()
    if requests_df.empty:
        st.info("📊 请先点击上方 **模拟 1 小时 / 5 小时** 生成监控数据，业务指标将在模拟后展示。")
        return

    rows = []
    # 计算一次样本量，所有核心指标共用
    stage_idx = int(st.session_state.get("rollout_current_stage", 0))
    stages = st.session_state.get("rollout_stages") or []
    stage = stages[stage_idx] if stage_idx < len(stages) else {"pct": 5, "hours": 0}
    traffic_pct = float(stage.get("pct", 5))
    elapsed_h = float(st.session_state.get("rollout_stage_elapsed_hours", 0))
    daily_traffic = float((st.session_state.get("sample_result") or {}).get("daily_traffic", 0) or 0)
    if daily_traffic <= 0:
        daily_traffic = 10000.0
    hourly_in_exp = daily_traffic * traffic_pct / 100.0 / 24.0
    gray_n = max(50, int(hourly_in_exp * max(elapsed_h, 0.5)))

    for name in core_list:
        core_cfg = st.session_state.get("core_metric") or {}
        if core_cfg.get("type") == "比例类":
            baseline = float(core_cfg.get("baseline_pct", 20.0)) / 100.0
        else:
            baseline = float(core_cfg.get("baseline_mean", 100.0))
        seed_offset = hash(name) & 0xFFFF
        # 种子加入时间偏移：不同时间点模拟结果不同
        time_seed = int(elapsed_h * 100) + int(traffic_pct)
        rng = np.random.default_rng(int(st.session_state.get("rollout_sim_seed", 42)) + seed_offset + time_seed)
        mde = float(core_cfg.get("mde_pp", 2.0)) / 100.0 if core_cfg.get("type") == "比例类" else 0.05
        effect = rng.uniform(-mde, mde * 1.5)
        p_treat = max(0.001, min(0.999, baseline + effect))
        n = gray_n
        ctrl_vals = rng.binomial(1, baseline, n).astype(float) if core_cfg.get("type") == "比例类" else rng.normal(baseline, baseline * 0.15, n)
        treat_vals = rng.binomial(1, p_treat, n).astype(float) if core_cfg.get("type") == "比例类" else rng.normal(baseline, baseline * 0.15, n)
        ctrl_val = float(np.mean(ctrl_vals))
        treat_val = float(np.mean(treat_vals))
        gray_mode = st.session_state.get(f"gray_t_mode_{name}", "相对下跌 (%)")
        gray_value = float(st.session_state.get(f"gray_t_value_{name}", 10.0))
        if gray_mode == "相对下跌 (%)":
            change_pct = (treat_val - ctrl_val) / max(ctrl_val, 0.0001) * 100 if ctrl_val > 0 else 0
            triggered = change_pct < -gray_value
            change_str = f"{change_pct:+.1f}%"
        else:
            change_abs = treat_val - ctrl_val
            triggered = change_abs < -gray_value
            change_str = f"{change_abs:+.4f}"
        status_icon = "✅" if not triggered else "🔴"
        status_text = "正常" if not triggered else "告警"
        rows.append({
            "类型": "核心",
            "指标": name,
            "对照均值": f"{ctrl_val:.4f}",
            "实验均值": f"{treat_val:.4f}",
            "变化": change_str,
            "状态": f"{status_icon} {status_text}",
        })

    for gi, g in enumerate(guard_list):
        r = rules.get(g, default_rule_for_metric(g))
        rng = np.random.default_rng(int(st.session_state.get("rollout_sim_seed", 42)) + gi + 100)
        ctrl = rng.uniform(0.03, 0.08)
        treat = ctrl + rng.uniform(-0.03, 0.02)
        ctrl, treat = max(0.0, min(1.0, ctrl)), max(0.0, min(1.0, treat))
        icon, _, __ = evaluate_guardrail_status(g, ctrl, treat, r)
        change_pp = (treat - ctrl) * 100
        rows.append({
            "类型": "护栏",
            "指标": g,
            "对照均值": f"{ctrl*100:.2f}%",
            "实验均值": f"{treat*100:.2f}%",
            "变化": f"{change_pp:+.2f}pp",

            "状态": f"{icon} {'告警' if '⚠' in icon or '🔴' in icon else '正常'}",
        })

    if rows:
        # 显示当前灰度阶段信息
        stage_idx = int(st.session_state.get("rollout_current_stage", 0))
        stages = st.session_state.get("rollout_stages") or []
        if stage_idx < len(stages):
            pct = stages[stage_idx].get("pct", 5)
            elapsed = float(st.session_state.get("rollout_stage_elapsed_hours", 0))
            st.caption(f"当前阶段：**{traffic_pct}%** 流量，已运行 **{elapsed_h:.1f}h**，样本量 ≈**{gray_n}**/组")
            if gray_n < 100:
                st.warning("⚠️ 样本量较小（<100/组），核心指标波动较大，告警仅供参考。建议继续放量观察。")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)



def _render_gray_validation_progress(stage: Dict[str, Any], eval_out: Dict[str, Any]):
    pct_ok = stage["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT
    hours_ok = _stage_runtime_hours(stage) >= GRAY_VALIDATION_MIN_HOURS
    tech_ok = eval_out["tech_pass"] and eval_out.get("has_data", True)

    st.markdown("##### 灰度验证进度")
    has_tech_data = eval_out.get("has_data", False)
    if not has_tech_data:
        # 检查是否有其他阶段的数据
        all_df = _get_requests_df()
        has_other_stage = not all_df.empty
        if has_other_stage:
            tech_label = "技术指标：当前阶段暂无数据，请点击 模拟1小时 生成"
        else:
            tech_label = "技术指标：请点击上方 模拟1小时/5小时 生成数据"
    elif eval_out["tech_pass"]:
        tech_label = "技术指标：✅ 无严重告警"
    else:
        tech_label = "技术指标：⚠️ 存在告警（见下方技术监控详情）"
    checks = [
        (pct_ok, f"流量 ≥ {GRAY_VALIDATION_TRAFFIC_PCT}%（当前 {stage['pct']}%）"),
        (hours_ok, f"本阶段已运行 ≥ {GRAY_VALIDATION_MIN_HOURS} 小时（当前 {_stage_runtime_hours(stage):.0f}h）"),
        (has_tech_data and eval_out["tech_pass"], tech_label),
    ]
    for ok, label in checks:
        icon = "✅" if ok else "⬜"
        st.markdown(f"{icon} {label}")

    # 技术指标数值摘要
    if has_tech_data:
        details = eval_out.get("details") or []
        if details:
            status_map = {"low": "🟢", "medium": "🟡", "high": "🔴"}
            summary_parts = []
            for d in details[:4]:
                icon2 = status_map.get(d.get("status", "low"), "⚪")
                summary_parts.append(f"{icon2} {d.get('name', '—')}")
            st.caption(" | ".join(summary_parts))

    # ---- 业务指标灰度监控（仅阈值比较，不做统计检验） ----
    _render_gray_metric_monitoring()

    if pct_ok and hours_ok and tech_ok:
        st.success("已满足灰度验证条件，可确认通过并选择 A/B 衔接方式。")
    else:
        missing = []
        if not tech_ok and has_tech_data:
            missing.append('<span style="color:#DC2626;font-weight:700;">修复技术严重告警</span>')
        if not hours_ok:
            missing.append(f"继续运行 {GRAY_VALIDATION_MIN_HOURS - _stage_runtime_hours(stage):.0f} 小时")
        if not pct_ok:
            missing.append(f"放量至 {GRAY_VALIDATION_TRAFFIC_PCT}%")
        st.markdown(
            '<div style="background:#FFFAEB;border:1px solid #F79009;border-radius:0.5rem;padding:0.65rem 0.85rem;">'
            '<span style="color:#B54708;">🟡 <b>待完成：</b></span>'
            + " &nbsp;·&nbsp; ".join(missing)
            + "</div>",
            unsafe_allow_html=True,
        )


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
        "灰度阶段检验**技术指标 + 核心指标 + 护栏指标**。核心指标做阈值比较（下跌告警），"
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
    if not (st.session_state.get("split_result") or {}).get("rows") and not (st.session_state.get("formal_split_result") or {}).get("rows"):
        st.warning("未检测到分流结果，请先在 **分流设置** 执行随机分流。")
    st.markdown("### 技术监控配置（灰度专用）")
    st.info(
        "灰度期间监测**技术指标 + 核心指标下跌 + 护栏指标波动**（核心/护栏仅做阈值比较，不做统计检验）。"
    )

    st.markdown("##### 阈值告警规则")
    _render_threshold_table()
    st.caption(
        "高风险 → 严重告警并暂停灰度；中风险 → 警告但可继续（自动放量需全部低风险方可推进）。"
    )
    st.info("**业务阈值**：沿用「指标配置」中的设定。核心指标下跌告警、护栏指标阈值均已在指标配置页独立配置，此处直接使用。")

    st.markdown("##### 模拟引擎参数")
    labels = st.session_state.get("experiment_basic_variant_labels") or []
    configs = st.session_state.get("experiment_basic_treatment_configs") or []
    if configs and labels:
        st.markdown("##### 实验组改动（来自实验基础配置）")
        st.caption(CODE_QUALITY_SCORE_INTRO)
        st.markdown(code_quality_score_formula_html(), unsafe_allow_html=True)
        indexed = {int(item.get("variant_index", -1)): item for item in configs}
        for i, label in enumerate(labels):
            if i == 0:
                continue
            item = indexed.get(i, {})
            st.caption(
                f"**{label}**：{item.get('change_type', '—')} · "
                f"代码质量 **{item.get('code_quality', '—')}/100**"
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

    st.markdown("##### 灰度放量计划")
    mode = summary["rollout_mode"]
    st.write(f"放量模式：**{mode}** · 技术 + 业务阈值监控")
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
        "我已确认：灰度阶段同时监控技术指标与业务指标（业务指标仅做阈值比较，不做统计检验）。",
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
    rows = metrics_to_eval_results(eval_out, change_type=_get_current_change_type())
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # 整体状态
    treat_eval = eval_out.get("treat_details")
    if eval_out.get("auto_pause") or st.session_state.get("rollout_gray_paused"):
        st.error("🔴 整体技术指标异常，灰度已暂停。请检查版本并考虑回滚。")
    elif eval_out.get("has_high"):
        st.error("🔴 整体技术指标存在高风险，建议立即排查。")
    elif eval_out.get("has_medium"):
        st.warning("🟡 整体技术指标达中风险（见上表），建议关注。")
    else:
        st.success("✅ 整体技术指标正常。")

    # 分版本状态见下方「分版本技术对比」区域
    st.session_state._treat_eval = treat_eval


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
            go_to_workflow_step("sim", group_id="validate")
        return

    if st.session_state.get("gray_validation_passed") and not st.session_state.get(
        "ab_transition_mode"
    ):
        st.info("灰度验证已通过，请前往 **开启 A/B 实验** 选择后续实验方式。")
        if st.button("前往开启 A/B 实验 →", type="primary", key="goto_ab_sim_from_launch"):
            go_to_workflow_step("sim", group_id="validate")
        return

    tmpl = resolve_stage_template(stage["pct"], idx)
    elapsed = _stage_runtime_hours(stage)
    dwell_met = _stage_dwell_met(stage)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("当前阶段", tmpl["title"])
    c2.metric("流量", f"{stage['pct']}%")
    c3.metric("本阶段已运行", f"{elapsed:.0f} 小时")
    c4.metric("本阶段需停留", f"{stage['hours']} 小时")

    st.warning("灰度阶段同时监测**技术指标 + 业务指标**（业务指标仅做阈值比较）；A/B 测试启动后进行统计检验。")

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
                min_hours = float(stage.get("hours", GRAY_VALIDATION_MIN_HOURS))
                remaining = max(0, min_hours - elapsed)
                if remaining > 0 and not (elapsed <= 0 and n_requests == 0):
                    if st.button(f"模拟至达标（+{remaining:.0f}h）", key="sim_fill_remaining"):
                        if _run_simulation_window(remaining):
                            st.rerun()
                elif remaining <= 0 and not (elapsed <= 0 and n_requests == 0):
                    st.button("已达标", key="sim_fill_remaining", disabled=True)
            with dc4:
                st.metric("本阶段请求", f"{n_requests:,}")
                st.caption(f"灰度流量 {stage_pct}%")

            # 跳至 20% 按钮（独立一行，仅低于 20% 时显示）
            at_20_or_above = stage["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT
            no_data_yet = elapsed <= 0 and n_requests == 0
            if not at_20_or_above:
                st.caption("")
                if no_data_yet:
                    st.button("跳至 20% 灰度验证阶段", key="sim_jump_20", disabled=True,
                              help="请先点击 模拟1小时/5小时 生成当前阶段数据")
                elif st.button("跳至 20% 灰度验证阶段", key="sim_jump_20"):
                    for i, s in enumerate(stages):
                        if s["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT:
                            st.session_state.rollout_current_stage = i
                            st.session_state.rollout_stage_elapsed_hours = 0.0
                            break
                    else:
                        st.session_state.rollout_current_stage = min(1, len(stages) - 1)
                        st.session_state.rollout_stage_elapsed_hours = 0.0
                    st.rerun()
        else:
            st.metric("已加载请求", f"{n_requests:,}")

        st.info("📊 样本量随流量和时间动态变化。")

    stage_pct = int(stage["pct"])
    st.markdown(f"##### 灰度整体技术监控 · {stage_pct}% 流量 · {tmpl['duration_hint']}")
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
        st.markdown("##### 分版本技术对比")
        st.caption(
            "旧版本 = 灰度期间未命中新版本的请求（安全基线）"
            "　｜　新版本 = 灰度流量命中的请求（待验证）"
            "　｜　若新版本指标明显差于旧版本，说明新代码引入技术风险。"
        )
        ct = _get_current_change_type()
        metric_names = get_metric_names_for(ct)
        variant_rows = []
        for variant, grp in requests_df.groupby("variant"):
            vm = aggregate_metrics(grp)
            row_data = {"版本": variant, "请求数": len(grp)}
            # 对于无法从基础数据映射的指标，用 generate_metrics_for_change_type 补充
            cq = float((st.session_state.get("experiment_basic_treatment_configs") or [{}])[0].get("code_quality", 80))
            is_treat = "对照" not in str(variant) and "control" not in str(variant).lower()
            for mname in metric_names:
                if mname in vm:
                    row_data[mname] = vm[mname]
                else:
                    row_data[mname] = 0.0
            variant_rows.append(row_data)
        # 新旧版本对比表格
        if len(variant_rows) >= 2:
            old_row = variant_rows[0]
            new_row = variant_rows[-1]
            ct = _get_current_change_type()
            thresholds = get_thresholds_for(ct)
            comp_rows = []
            conclusions = []
            for key in get_metric_names_for(ct):
                try:
                    old_v = float(str(old_row[key]).replace("%","").replace("ms","").strip())
                    new_v = float(str(new_row[key]).replace("%","").replace("ms","").strip())
                    if old_v > 1e-8:
                        chg = (new_v - old_v) / old_v * 100
                    elif new_v > 0 and old_v <= 1e-8:
                        chg = None  # 无法计算（基线近乎为0）
                    else:
                        chg = 0
                    if chg is None:
                        change_str = "—"
                    else:
                        arrow = "▲" if chg > 0 else ("▼" if chg < 0 else "─")
                        change_str = f"{arrow} {chg:+.0f}%"
                    th = thresholds.get(key, {"low": 999, "high": 999, "unit": "rate"})
                    warn_val = float(th.get("low", 999))
                    severe_val = float(th.get("high", warn_val * 2))
                    # 阈值对比 + 变化方向
                    if new_v >= severe_val:
                        risk = f"超严重阈值 {severe_val}"
                    elif new_v >= warn_val:
                        risk = f"超告警阈值 {warn_val}"
                    else:
                        risk = f"低于阈值 {warn_val}"
                    if chg is None:
                        eval_text = f"— 无法计算（{risk}）"
                    elif chg > 100:
                        eval_text = f"🔴 显著恶化（{risk}）"
                    elif chg > 50:
                        eval_text = f"🟡 变差 +{chg:.0f}%（{risk}）"
                    elif chg > 10:
                        eval_text = f"🟡 略升 +{chg:.0f}%（{risk}）"
                    elif chg >= -10:
                        eval_text = f"— 持平（{risk}）"
                    elif chg >= -50:
                        eval_text = f"✅ 改善 {chg:.0f}%（{risk}）"
                    else:
                        eval_text = f"✅ 显著改善 {chg:.0f}%（{risk}）"
                    if chg is not None:
                        conclusions.append((key, eval_text, new_v, warn_val))
                    comp_rows.append({
                        "指标": key,
                        "旧版本": f"{old_v:.4f}%" if "5xx" in key or "JS" in key or "日志" in key else f"{old_v:.1f}ms",
                        "新版本": f"{new_v:.4f}%" if "5xx" in key or "JS" in key or "日志" in key else f"{new_v:.1f}ms",
                        "变化": change_str,
                        "评价": eval_text,
                    })
                except (ValueError, KeyError):
                    pass
            if comp_rows:
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
                # 结论行
                worsen = [c for c in conclusions if "🔴" in c[1]]
                caution = [c for c in conclusions if "🟡" in c[1]]
                improved = [c for c in conclusions if "✅" in c[1]]
                parts = []
                if worsen:
                    parts.append(f"{len(worsen)} 项恶化（{', '.join(c[0] for c in worsen)}）")
                if caution:
                    parts.append(f"{len(caution)} 项变差但未超阈值")
                if improved:
                    parts.append(f"{len(improved)} 项改善")
                conclusion_text = " · ".join(parts) if parts else "指标无显著变化"
                if worsen:
                    st.error(f"📊 结论：{conclusion_text}。建议排查新代码后重新验证。")
                elif caution:
                    st.warning(f"📊 结论：{conclusion_text}。可继续放量，建议关注。")
                else:
                    st.success(f"📊 结论：{conclusion_text}。可继续放量。")
            st.session_state.pop("_treat_eval", None)
        if not use_sim and "timestamp_hour" in requests_df.columns:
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
            st.warning(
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
            go_to_workflow_step("sim", group_id="validate")
    elif not eval_out["tech_pass"]:
        st.error("存在技术严重告警，请先修复后再继续灰度或回滚。")


def render_experiment_launch():
    st.caption("灰度监测技术指标 + 业务指标（业务指标仅做阈值比较，不做统计检验）；通过后衔接 A/B 测试。")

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
