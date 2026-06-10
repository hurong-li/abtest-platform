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
    if "rollout_guardrail_block_ab" not in st.session_state:
        st.session_state.rollout_guardrail_block_ab = True


def _reset_rollout_runtime():
    st.session_state.rollout_current_stage = 0
    st.session_state.rollout_stage_elapsed_hours = 0.0
    st.session_state.rollout_total_elapsed_hours = 0.0
    st.session_state.rollout_sim_requests = None
    st.session_state.rollout_gray_paused = False
    st.session_state.gray_validation_passed = False
    st.session_state.ab_transition_mode = None
    st.session_state.rollout_guardrail_block_ab = True
    st.session_state.pop("ab_experiment", None)
    st.session_state.pop("_confirm_force_pass", None)
    st.session_state.pop("_confirm_reset_gray", None)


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




def _fmt_abs_change(v: float, metric_name: str) -> str:
    """绝对变化格式化：rate→pp，latency→ms，其他→原值。"""
    arrow = "▲" if v > 0 else ("▼" if v < 0 else "─")
    for ct_metrics in CHANGE_TYPE_METRICS.values():
        for mname, low, high, unit in ct_metrics:
            if mname == metric_name:
                if unit == "rate":
                    return f"{arrow} {v * 100:+.4f}pp"
                elif unit == "latency_ms":
                    return f"{arrow} {v:+.1f} ms"
                elif unit == "score":
                    return f"{arrow} {v:+.4f}"
                elif unit == "count_per_hour":
                    return f"{arrow} {v:+.1f} 次/h"
    return f"{arrow} {v:+.4f}"


def _fmt_threshold(v: float, metric_name: str) -> str:
    """阈值格式：比普通值更简洁。"""
    for ct_metrics in CHANGE_TYPE_METRICS.values():
        for mname, low, high, unit in ct_metrics:
            if mname == metric_name:
                if unit == "rate":
                    return f"{v * 100:.2f}%"
                elif unit == "latency_ms":
                    return f"{v:.0f} ms"
                elif unit == "score":
                    return f"{v:.2f}"
                elif unit == "count_per_hour":
                    return f"{v:.0f} 次/h"
    return f"{v:.2f}"

def _fmt_metric_val(v: float, metric_name: str) -> str:
    """根据指标名推断合适的显示格式。"""
    # 从 CHANGE_TYPE_METRICS 找 unit
    for ct_metrics in CHANGE_TYPE_METRICS.values():
        for mname, low, high, unit in ct_metrics:
            if mname == metric_name:
                if unit == "rate":
                    return f"{v * 100:.4f}%"
                elif unit == "latency_ms":
                    return f"{v:.1f} ms"
                elif unit == "score":
                    return f"{v:.4f}"
                elif unit == "count_per_hour":
                    return f"{v:.1f} 次/h"
    return f"{v:.4f}"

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
    # 检查可用指标列，只绘制存在的
    has_5xx = "HTTP 5xx 错误率(%)" in trend.columns
    has_p99 = "P99 响应时间(ms)" in trend.columns
    if not has_5xx and not has_p99:
        return  # 没有可绘制的技术指标趋势
    fig, ax1 = plt.subplots(figsize=(8, 3))
    lines = []
    if has_5xx:
        line1, = ax1.plot(trend["hour"], trend["HTTP 5xx 错误率(%)"], color="#e74c3c", linewidth=2, label="HTTP 5xx 错误率")
        ax1.set_ylabel("5xx 错误率 (%)", color="#e74c3c")
        ax1.tick_params(axis='y', colors='#e74c3c')
        lines.append(line1)
    ax1.set_xlabel("累计小时")
    if has_p99:
        ax2 = ax1.twinx() if has_5xx else ax1
        if not has_5xx:
            ax2 = ax1
        else:
            ax2 = ax1.twinx()
        line2, = ax2.plot(trend["hour"], trend["P99 响应时间(ms)"], color="#3498db", linewidth=2, label="P99 响应时间")
        ax2.set_ylabel("P99 (ms)", color="#3498db")
        ax2.tick_params(axis='y', colors='#3498db')
        lines.append(line2)
    ax1.legend(lines, [l.get_label() for l in lines], loc='upper left', fontsize=8)
    ax1.set_title("技术指标趋势", fontweight='bold')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _stage_runtime_hours(stage: Dict[str, Any]) -> float:
    return float(st.session_state.get("rollout_stage_elapsed_hours", 0.0))


def _stage_dwell_met(stage: Dict[str, Any]) -> bool:
    return _stage_runtime_hours(stage) >= float(stage["hours"])



def _agg_metric_by_variant(df: pd.DataFrame, col: str):
    """从真实数据按 variant 分组计算对照/实验均值。"""
    ctrl_label = _get_control_label()
    ctrl_df = df[df["variant"] == ctrl_label]
    treat_df = df[df["variant"] != ctrl_label]
    ctrl_val = float(ctrl_df[col].mean()) if not ctrl_df.empty and col in ctrl_df.columns else 0.0
    treat_val = float(treat_df[col].mean()) if not treat_df.empty and col in treat_df.columns else 0.0
    return ctrl_val, treat_val, len(ctrl_df), len(treat_df)


def _render_gray_metric_monitoring() -> None:
    """灰度期间：核心指标阈值监控 + 护栏指标阈值检查（不做统计检验）。"""
    core_list = st.session_state.get("core_metrics_list") or []
    guard_list = st.session_state.get("guardrail_metrics_list") or []
    rules = st.session_state.get("guardrail_rules") or {}
    if not core_list and not guard_list:
        return

    st.markdown("##### 业务指标灰度监控（仅阈值比较）")

    import numpy as np
    requests_df = _get_stage_requests_df()
    if requests_df.empty:
        src = st.session_state.get("rollout_data_source", "模拟数据")
        if src in ("上传真实数据", "实时接入"):
            st.info("📊 请先上传 CSV 或通过 API 上报数据，业务指标将自动计算。")
        else:
            st.info("📊 请先点击上方 **模拟 1 小时 / 5 小时** 生成监控数据，业务指标将在模拟后展示。")
        return

    # 判断是否为真实数据（上传 CSV 或实时接入）且包含业务指标列
    is_real = st.session_state.get("rollout_data_source") in ("上传真实数据", "实时接入")
    has_core_cols = any(name in requests_df.columns for name in core_list)
    has_guard_cols = any(g in requests_df.columns for g in guard_list)
    use_real_data = is_real and (has_core_cols or has_guard_cols)

    rows = []
    # 样本量信息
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
        gray_mode = st.session_state.get(f"gray_t_mode_{name}", "相对下跌 (%)")
        gray_value = float(st.session_state.get(f"gray_t_value_{name}", 10.0))

        if use_real_data and name in requests_df.columns:
            # 从上传 CSV 计算真实对照/实验均值
            ctrl_val, treat_val, ctrl_n, treat_n = _agg_metric_by_variant(requests_df, name)
        else:
            # 模拟数据
            if core_cfg.get("type") == "比例类":
                baseline = float(core_cfg.get("baseline_pct", 20.0)) / 100.0
            else:
                baseline = float(core_cfg.get("baseline_mean", 100.0))
            seed_offset = hash(name) & 0xFFFF
            time_seed = int(elapsed_h * 100) + int(traffic_pct)
            rng = np.random.default_rng(int(st.session_state.get("rollout_sim_seed", 42)) + seed_offset + time_seed)
            mde = float(core_cfg.get("mde_pp", 2.0)) / 100.0 if core_cfg.get("type") == "比例类" else 0.05
            # 正态分布，均值在 mde/3（轻微正向），裁剪到 ±mde
            effect = float(rng.normal(mde / 3, mde / 2))
            effect = max(-mde, min(mde, effect))
            p_treat = max(0.001, min(0.999, baseline + effect))
            n = gray_n
            ctrl_vals = rng.binomial(1, baseline, n).astype(float) if core_cfg.get("type") == "比例类" else rng.normal(baseline, baseline * 0.15, n)
            treat_vals = rng.binomial(1, p_treat, n).astype(float) if core_cfg.get("type") == "比例类" else rng.normal(baseline, baseline * 0.15, n)
            ctrl_val = float(np.mean(ctrl_vals))
            treat_val = float(np.mean(treat_vals))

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
        if use_real_data and g in requests_df.columns:
            ctrl_val, treat_val, ctrl_n, treat_n = _agg_metric_by_variant(requests_df, g)
            icon, _, __ = evaluate_guardrail_status(g, ctrl_val, treat_val, r)
        else:
            rng = np.random.default_rng(int(st.session_state.get("rollout_sim_seed", 42)) + gi + 100)
            # 护栏基线 1%-5%，正态漂移微负，裁剪到 [-3%, +8%]
            ctrl_val = float(rng.uniform(0.01, 0.05))
            drift = float(rng.normal(-0.005, 0.02))
            drift = max(-0.03, min(0.08, drift))
            treat_val = float(np.clip(ctrl_val + drift, 0.001, 0.999))
            icon, _, __ = evaluate_guardrail_status(g, ctrl_val, treat_val, r)
        change_pp = (treat_val - ctrl_val) * 100
        rows.append({
            "类型": "护栏",
            "指标": g,
            "对照均值": f"{ctrl_val*100:.2f}%",
            "实验均值": f"{treat_val*100:.2f}%",
            "变化": f"{change_pp:+.2f}pp",
            "状态": f"{icon} {'告警' if '⚠' in icon or '🔴' in icon else '正常'}",
        })

    # 存储业务告警状态供强制规则使用（核心/护栏超阈值阻止衔接 A/B）
    st.session_state._rollout_biz_alert = any(
        r["状态"].startswith("🔴") or ("⚠" in r["状态"])
        for r in rows
    )

    if rows:
        stage_idx = int(st.session_state.get("rollout_current_stage", 0))
        stages = st.session_state.get("rollout_stages") or []
        if stage_idx < len(stages):
            st.caption(f"当前阶段：**{traffic_pct}%** 流量，已运行 **{elapsed_h:.1f}h**"
                       f"（{'真实数据' if use_real_data else '模拟样本 ≈' + str(gray_n) + '/组'}）")
            if not use_real_data and gray_n < 100:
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
        # 强制规则：核心/护栏超阈值时阻止衔接
        if st.session_state.get("rollout_guardrail_block_ab", True) and st.session_state.get("_rollout_biz_alert"):
            st.warning("⚠️ 存在告警项，暂不允许衔接 A/B 实验")
        else:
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
        key="rollout_auto_advance",
    )
    st.checkbox(
        "触发技术严重告警时，自动暂停灰度",
        key="rollout_auto_pause_severe",
    )
    st.checkbox(
        "核心指标 & 护栏指标超过阈值时，不允许衔接 A/B 实验",
        key="rollout_guardrail_block_ab",
        help="灰度验证通过后，若核心指标触发下跌告警或护栏指标超出阈值，将阻止进入 A/B 实验。"
        "阈值在「指标配置」页面中独立设置，默认启用。",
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

    extra_cond = ""
    if st.session_state.get("rollout_guardrail_block_ab", True):
        extra_cond = "、核心/护栏指标未触发告警"
    st.info(
        f"**灰度验证节点**：流量达到 **{GRAY_VALIDATION_TRAFFIC_PCT}%** 后，"
        f"至少运行 **{GRAY_VALIDATION_MIN_HOURS} 小时** 且技术指标正常{extra_cond}，"
        "方可确认通过并进入 A/B 实验衔接。"
    )


def render_step_rollout_plan():
    st.markdown("### 放量计划设置")
    st.info("灰度阶段检验**技术指标 + 核心指标 + 护栏指标**。核心指标做阈值比较（下跌告警），启动 A/B 测试后再开始统计检验。")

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
        from rollout_simulation import get_score_config
        indexed = {int(item.get("variant_index", -1)): item for item in configs}
        for i, label in enumerate(labels):
            if i == 0:
                continue
            item = indexed.get(i, {})
            ct = item.get('change_type', '—')
            sc = get_score_config(ct) if ct != '—' else {}
            score_label = sc.get("label", "评分")
            st.caption(
                f"**{label}**：{ct} · "
                f"{score_label} **{item.get('code_quality', '—')}/100**"
            )
    else:
        st.caption("请先在 **实验基础配置** 中为各实验组设置改动类型与代码质量。")
    st.number_input(
        "每用户每小时请求数",
        min_value=1.0,
        max_value=1000.0,
        step=1.0,
        value=st.session_state.get("rollout_rpu_ph", 10.0),
        key="rollout_rpu_ph",
        help="泊松分布均值 λ，用于请求级随机模拟。",
    )

    sources = ["模拟数据", "上传真实数据", "实时接入"]
    cur_src = st.session_state.rollout_data_source
    src_idx = 0 if cur_src == "模拟数据" else (1 if cur_src == "上传真实数据" else 2)
    st.radio(
        "监控数据来源",
        sources,
        index=src_idx,
        horizontal=True,
        key="rollout_data_source_radio",
    )
    # — 共享 CSV 上传（仅上传真实数据模式）—
    if st.session_state.get("rollout_data_source_radio") == "上传真实数据":
        with st.expander("📎 上传全量数据 CSV（可选，所有阶段共享）", expanded=False):
            from data_loader import render_shared_uploader
            shared_df = render_shared_uploader("gray")
            if shared_df is not None:
                st.session_state.rollout_sim_requests = shared_df
    if st.session_state.get("rollout_data_source_radio") == "实时接入":
        import persistence
        exp_id = st.session_state.get("_live_experiment_id")
        if not exp_id:
            exps = persistence.list_experiments()
            if exps:
                exp_id = exps[0]["id"]
                st.session_state._live_experiment_id = exp_id
        if exp_id:
            evt_cnt = persistence.get_events_count(exp_id)
            st.caption(
                f"实时接入模式：从 API 上报事件中读取监控数据。"
                f"当前实验 #{exp_id} 已上报 **{evt_cnt}** 条事件。"
                f"技术指标/核心指标/护栏指标均从真实事件计算。"
            )
        else:
            st.caption(
                "实时接入模式：请先在侧边栏「实验存档」保存并加载实验，"
                "然后通过 API 上报监控数据。"
            )
    elif st.session_state.get("rollout_data_source_radio") == "上传真实数据":
        st.caption("请在上方折叠区上传 CSV，可共享给 AA / A/B 阶段使用。")
    else:
        st.caption("请求级随机模拟：基于改动类型和代码质量评分生成合成监控数据。")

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
        "rollout_guardrail_block_ab": st.session_state.get(
            "rollout_guardrail_block_ab", True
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
            f"模拟：{' · '.join(tc_bits) if tc_bits else sim_cfg.get('change_type', '—')}"
            f" | λ={float(st.session_state.get('rollout_rpu_ph', 10)):.0f} 请求/用户/小时"
        )
    elif summary.get("rollout_data_source") == "实时接入":
        import persistence
        exp_id = st.session_state.get("_live_experiment_id")
        if not exp_id:
            exps = persistence.list_experiments()
            if exps:
                exp_id = exps[0]["id"]
                st.session_state._live_experiment_id = exp_id
        evt_cnt = persistence.get_events_count(exp_id) if exp_id else 0
        st.caption(f"监控数据：实时接入（实验 #{exp_id or '—'}，{evt_cnt} 条事件）")
    else:
        st.caption("监控数据：上传真实 CSV")
    if mode == "自动放量":
        auto_bits = []
        if summary.get("rollout_auto_advance", True):
            auto_bits.append("条件满足自动推进")
        if summary.get("rollout_auto_pause_severe", True):
            auto_bits.append("严重告警自动暂停")
        if summary.get("rollout_guardrail_block_ab", True):
            auto_bits.append("核心/护栏超阈值时阻止衔接 A/B")
        if auto_bits:
            st.markdown("**规则：" + " · ".join(auto_bits) + "**")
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
    cur_src = summary.get("rollout_data_source", "模拟数据")
    src_idx = 0 if cur_src == "模拟数据" else (1 if cur_src == "上传真实数据" else 2)
    new_src = st.radio(
        "监控数据来源",
        ["模拟数据", "上传真实数据", "实时接入"],
        index=src_idx,
        horizontal=True,
        key="rollout_runtime_data_source",
    )
    st.session_state.rollout_data_source = new_src

    if new_src == "上传真实数据":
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
    elif new_src == "实时接入":
        import persistence
        exp_id = st.session_state.get("_live_experiment_id")
        if exp_id:
            live_df = persistence.get_events_as_requests_df(exp_id)
            if not live_df.empty:
                st.session_state.rollout_sim_requests = live_df
            evt_cnt = persistence.get_events_count(exp_id)
            st.success(
                f"实时接入：已从实验 #{exp_id} 读取 **{evt_cnt}** 条事件，"
                f"**{len(live_df)}** 条请求记录。"
            )
            if st.button("🔄 刷新实时数据", key="refresh_live_rollout"):
                st.rerun()
        else:
            st.warning("请先在「实验管理」中加载实验，然后通过 API 上报监控数据。")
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
            f"实验组 {' · '.join(tc_bits) if tc_bits else cfg.get('change_type', '—')}"
            f" | λ={float(st.session_state.get('rollout_rpu_ph', 10)):.0f} 请求/用户/小时"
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

    # 实验信息行
    cfg = summary.get("rollout_sim_config") or st.session_state.get("rollout_sim_config", {})
    ct = cfg.get("change_type", _get_current_change_type())
    rpu = float(st.session_state.get("rollout_rpu_ph", 10))
    # 阶段信息表格（带颜色）
    if dwell_met:
        status_text = "✅ 已满足"
        status_color = "#12B76A"; status_bg = "#ECFDF3"
    else:
        remaining = max(0, stage['hours'] - elapsed)
        status_text = f"⏳ 未满足（还需 {remaining:.0f} 小时）"
        status_color = "#B54708"; status_bg = "#FFFAEB"
    st.markdown(
        f'<table style="width:100%;border-collapse:collapse;font-size:0.88rem;">'
        f'<tr style="color:#475467;">'
        f'<th style="text-align:left;padding:0.35rem;">当前阶段</th>'
        f'<th style="text-align:left;padding:0.35rem;">已运行</th>'
        f'<th style="text-align:left;padding:0.35rem;">需停留</th>'
        f'<th style="text-align:left;padding:0.35rem;">状态</th></tr>'
        f'<tr style="color:#101828;">'
        f'<td style="padding:0.35rem;">{tmpl["title"]}</td>'
        f'<td style="padding:0.35rem;">{elapsed:.0f} 小时</td>'
        f'<td style="padding:0.35rem;">{stage["hours"]} 小时</td>'
        f'<td style="padding:0.35rem;"><span style="color:{status_color};background:{status_bg};'
        f'padding:0.15rem 0.5rem;border-radius:0.3rem;font-weight:500;">{status_text}</span></td>'
        f'</tr></table>',
        unsafe_allow_html=True,
    )

    if st.session_state.get("rollout_gray_paused"):
        st.error("⚠️ 灰度已暂停（技术指标高风险）。修复问题后可人工恢复。")
        if st.button("人工确认恢复灰度", key="rollout_resume_gray"):
            st.session_state.rollout_gray_paused = False
            st.rerun()

    requests_df = _get_stage_requests_df()
    n_requests = len(requests_df)

    # ═══ 进度条 ═══
    progress = min(1.0, elapsed / max(stage['hours'], 1)) if stage['hours'] > 0 else 0
    st.progress(progress, text=f"阶段进度 {progress*100:.0f}%")

    # ═══ 模拟控制（独立区域，更显眼） ═══
    st.markdown("##### ⏱️ 模拟时间推进")
    use_sim = st.session_state.get("rollout_data_source", "模拟数据") == "模拟数据"
    stage_pct = int(stage["pct"])
    if use_sim:
        dc1, dc2, dc3 = st.columns(3)
        with dc1:
            if st.button(f"+ 模拟 1 小时（{stage_pct}% 流量）", key="sim_add_1h", use_container_width=True):
                if _run_simulation_window(1.0):
                    st.rerun()
        with dc2:
            if st.button(f"+ 模拟 5 小时（{stage_pct}% 流量）", key="sim_add_5h", use_container_width=True):
                if _run_simulation_window(5.0):
                    st.rerun()
        with dc3:
            min_hours = float(stage.get("hours", GRAY_VALIDATION_MIN_HOURS))
            remaining = max(0, min_hours - elapsed)
            if remaining > 0 and not (elapsed <= 0 and n_requests == 0):
                if st.button(f"模拟至达标（+{remaining:.0f}h）", key="sim_fill_remaining", use_container_width=True):
                    if _run_simulation_window(remaining):
                        st.rerun()
            elif remaining <= 0 and not (elapsed <= 0 and n_requests == 0):
                st.button(f"✅ 已满足（{stage['hours']}h/{stage['pct']}%流量）", key="sim_fill_remaining", disabled=True, use_container_width=True)

        # ═══ 本阶段统计 ═══
        s1, s2 = st.columns(2)
        s1.metric("📊 请求数", f"{n_requests:,}")
        s2.metric("🎛️ 流量", f"{stage_pct}%")
        st.caption("📊 样本量随流量和时间动态变化。")

        # ═══ 跳至 20% ═══
        at_20_or_above = stage["pct"] >= GRAY_VALIDATION_TRAFFIC_PCT
        no_data_yet = elapsed <= 0 and n_requests == 0
        if not at_20_or_above:
            if dwell_met:
                if st.button("🚀 跳至 20% 灰度验证阶段", key="sim_jump_20", type="primary", use_container_width=True):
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
                st.button("🚀 跳至 20% 灰度验证阶段", key="sim_jump_20", disabled=True,
                          help="需满足本阶段停留时间", use_container_width=True)
    else:
        st.metric("已加载请求", f"{n_requests:,}")

    # ═══ 数据来源（折叠） ═══
    is_upload_mode = st.session_state.get("rollout_data_source", "模拟数据") == "上传真实数据"
    with st.expander("📂 数据来源 / 上传 CSV", expanded=is_upload_mode):
        _render_data_source_panel(summary)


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
                        change_str = f"{arrow} {chg:+.1f}%"
                    th = thresholds.get(key, {"low": 999, "high": 999, "unit": "rate"})
                    warn_val = float(th.get("low", 999))
                    severe_val = float(th.get("high", warn_val * 2))
                    # 阈值对比 + 变化方向
                    if new_v >= severe_val:
                        risk = f"🔴 高风险（超阈值）"
                    elif new_v >= warn_val:
                        risk = f"🟡 中风险（达到阈值）"
                    else:
                        risk = f"🟢 低风险（未达阈值）"
                    if chg is None:
                        eval_text = f"— 无法计算（{risk}）"
                    else:
                        eval_text = risk
                    if chg is not None:
                        conclusions.append((key, eval_text, new_v, warn_val))
                    abs_change = new_v - old_v
                    # 绝对变化用 pp（率类）或原单位
                    abs_str = _fmt_abs_change(abs_change, key)
                    threshold_str = _fmt_threshold(warn_val, key)
                    comp_rows.append({
                        "指标": key,
                        "旧值": _fmt_metric_val(old_v, key),
                        "新值": _fmt_metric_val(new_v, key),
                        "绝对变化": abs_str,
                        "相对变化": change_str,
                        "阈值": threshold_str,
                        "状态": eval_text,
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
    # 强制规则：核心/护栏超阈值时阻止衔接 A/B
    if eligible and summary.get("rollout_guardrail_block_ab", True):
        if st.session_state.get("_rollout_biz_alert"):
            eligible = False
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
    elif (
        gray_validation_eligible(stage["pct"], int(elapsed))
        and eval_out["tech_pass"]
        and not st.session_state.get("rollout_gray_paused")
        and summary.get("rollout_guardrail_block_ab", True)
        and st.session_state.get("_rollout_biz_alert")
    ):
        st.warning(
            "⚠️ 技术指标已达标，但核心/护栏指标触发告警，"
            "自动放量规则已拦截进入 A/B 实验。"
            "请查看上方「业务指标灰度监控」中的告警详情。"
        )
        st.caption("解决方案：")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button(
                "等待自动恢复", key="biz_wait_recover",
                help="继续推进灰度，系统检测到指标正常后自动放行",
            ):
                st.rerun()
        with c2:
            if st.button(
                "强制进入实验", key="force_pass_biz_alert",
                help="本次忽略告警，仅对当前版本生效",
            ):
                st.session_state._confirm_force_pass = True
                st.rerun()
        with c3:
            if st.button(
                "本次灰度关闭此规则", key="disable_biz_alert_rule",
                help="仅本次不检查，下次灰度仍会检查",
            ):
                st.session_state.rollout_guardrail_block_ab = False
                st.rerun()
        # 二次确认：强制进入实验
        if st.session_state.get("_confirm_force_pass"):
            st.error("⚠️ 确认强制进入实验？这将忽略当前业务告警，直接通过灰度验证。")
            cc1, cc2 = st.columns(2)
            with cc1:
                if st.button("✅ 确认强制进入", key="confirm_force_pass",
                             help="仅对当前版本生效"):
                    st.session_state.gray_validation_passed = True
                    cfg = st.session_state.get("experiment_launch_config") or _build_launch_summary()
                    cfg["gray_validation_passed"] = True
                    cfg["gray_validation_stage"] = {
                        "pct": stage["pct"],
                        "hours": int(elapsed),
                    }
                    st.session_state.experiment_launch_config = cfg
                    st.session_state.pop("_confirm_force_pass", None)
                    go_to_workflow_step("sim", group_id="validate")
            with cc2:
                if st.button("↩ 取消", key="cancel_force_pass"):
                    st.session_state.pop("_confirm_force_pass", None)
                    st.rerun()


def render_experiment_launch():


    if not _prerequisites_ok():
        st.warning("请先在 **指标配置** 保存核心指标，并在 **样本量计算器** 中保存 **决策指标参数**。")
        return

    init_launch_state()

    st.caption("💡 灰度通过后自动衔接 A/B 测试。")

    if st.session_state.get("experiment_launched"):
        summary = st.session_state.get("experiment_launch_config") or _build_launch_summary()
        _render_running_status(summary)
        st.markdown("---")
        if not st.session_state.get("_confirm_reset_gray"):
            if st.button("⛔ 结束本次灰度（重新配置）", key="reset_gray_launch",
                         help="⚠️ 将丢失当前灰度进度，返回配置页面"):
                st.session_state._confirm_reset_gray = True
                st.rerun()
        else:
            st.error("⚠️ 确认结束本次灰度？当前灰度进度、模拟数据将全部丢失。")
            cc1, cc2 = st.columns(2)
            with cc1:
                if st.button("✅ 确认结束", key="confirm_reset_gray"):
                    st.session_state.pop("_confirm_reset_gray", None)
                    st.session_state.experiment_launched = False
                    st.session_state.launch_step = 1
                    _reset_rollout_runtime()
                    st.session_state.rollout_stages = default_rollout_stages()
                    st.session_state.pop("split_result", None)
                    st.rerun()
            with cc2:
                if st.button("↩ 取消", key="cancel_reset_gray"):
                    st.session_state.pop("_confirm_reset_gray", None)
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
