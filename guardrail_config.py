"""护栏指标：用户阈值配置与 A/B 阶段状态评估。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

BOUND_TWO_SIDED = "双边"
BOUND_ONE_SIDED_WORSE = "单边（仅恶化）"
MODE_ABSOLUTE_PP = "绝对差异 (pp)"
MODE_RELATIVE_PCT = "相对变化 (%)"


def default_rule_for_metric(name: str) -> Dict[str, Any]:
    return {
        "name": name,
        "enabled": True,
        "bound_type": BOUND_TWO_SIDED,
        "threshold_mode": MODE_ABSOLUTE_PP,
        "limit_pp": 5.0,
        "limit_rel_pct": 20.0,
    }


def ensure_guardrail_rules(guard_names: List[str], existing: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    rules: Dict[str, Dict[str, Any]] = dict(existing or {})
    for name in guard_names:
        if name not in rules:
            rules[name] = default_rule_for_metric(name)
        else:
            rules[name].setdefault("name", name)
            rules[name].setdefault("bound_type", BOUND_TWO_SIDED)
            rules[name].setdefault("threshold_mode", MODE_ABSOLUTE_PP)
            rules[name].setdefault("limit_pp", 5.0)
            rules[name].setdefault("limit_rel_pct", 20.0)
    return {k: v for k, v in rules.items() if k in guard_names}


def format_acceptable_range(rule: Dict[str, Any]) -> str:
    bound = rule.get("bound_type", BOUND_TWO_SIDED)
    mode = rule.get("threshold_mode", MODE_ABSOLUTE_PP)
    if mode == MODE_ABSOLUTE_PP:
        lim = float(rule.get("limit_pp", 5.0))
        if bound == BOUND_ONE_SIDED_WORSE:
            return f"≤ +{lim:g} pp"
        return f"±{lim:g} pp"
    lim = float(rule.get("limit_rel_pct", 20.0))
    if bound == BOUND_ONE_SIDED_WORSE:
        return f"相对上升 ≤ +{lim:g}%"
    return f"相对变化 ±{lim:g}%"


def evaluate_guardrail_status(
    metric_name: str,
    control_rate: float,
    treatment_rate: float,
    rule: Dict[str, Any],
) -> Tuple[str, str, str]:
    """
    返回 (状态图标, 状态标签, 说明)。
    control_rate / treatment_rate 为 0~1 的比例。
    """
    if not rule.get("enabled", True):
        return "—", "未启用", f"{metric_name} 未配置监控阈值。"

    abs_diff_pp = (treatment_rate - control_rate) * 100.0
    rel_pct = (treatment_rate - control_rate) / control_rate * 100.0 if control_rate else 0.0
    bound = rule.get("bound_type", BOUND_TWO_SIDED)
    mode = rule.get("threshold_mode", MODE_ABSOLUTE_PP)

    if mode == MODE_ABSOLUTE_PP:
        lim = float(rule.get("limit_pp", 5.0))
        warn_lim = lim * 0.8
        if bound == BOUND_ONE_SIDED_WORSE:
            if abs_diff_pp > lim:
                return "❌", "超限", f"{metric_name} 相对对照组上升 {abs_diff_pp:+.2f} pp，超过允许上限 +{lim:g} pp。"
            if abs_diff_pp > warn_lim:
                return "⚠️", "关注", f"{metric_name} 上升 {abs_diff_pp:+.2f} pp，接近允许上限 +{lim:g} pp。"
            return "✅", "正常", f"{metric_name} 变化在可接受范围内（{abs_diff_pp:+.2f} pp）。"

        if abs(abs_diff_pp) > lim:
            return "❌", "超限", f"{metric_name} 绝对差异 {abs_diff_pp:+.2f} pp，超出 ±{lim:g} pp。"
        if abs(abs_diff_pp) > warn_lim:
            return "⚠️", "关注", f"{metric_name} 绝对差异 {abs_diff_pp:+.2f} pp，接近 ±{lim:g} pp 边界。"
        return "✅", "正常", f"{metric_name} 变化在可接受范围内（{abs_diff_pp:+.2f} pp）。"

    lim = float(rule.get("limit_rel_pct", 20.0))
    warn_lim = lim * 0.8
    if bound == BOUND_ONE_SIDED_WORSE:
        if rel_pct > lim:
            return "❌", "超限", f"{metric_name} 相对对照组上升 {rel_pct:+.2f}%，超过允许上限 +{lim:g}%。"
        if rel_pct > warn_lim:
            return "⚠️", "关注", f"{metric_name} 相对上升 {rel_pct:+.2f}%，接近允许上限 +{lim:g}%。"
        return "✅", "正常", f"{metric_name} 相对变化在可接受范围内（{rel_pct:+.2f}%）。"

    if abs(rel_pct) > lim:
        return "❌", "超限", f"{metric_name} 相对变化 {rel_pct:+.2f}%，超出 ±{lim:g}%。"
    if abs(rel_pct) > warn_lim:
        return "⚠️", "关注", f"{metric_name} 相对变化 {rel_pct:+.2f}%，接近 ±{lim:g}% 边界。"
    return "✅", "正常", f"{metric_name} 相对变化在可接受范围内（{rel_pct:+.2f}%）。"


def enrich_guardrail_row(row: Dict[str, Any], rule: Dict[str, Any]) -> Dict[str, Any]:
    name = str(row.get("护栏指标", rule.get("name", "")))
    ctrl_str = str(row.get("对照组", "0")).replace("%", "").strip()
    treat_str = str(row.get("实验组", "0")).replace("%", "").strip()
    try:
        bc = float(ctrl_str) / 100.0
        bt = float(treat_str) / 100.0
    except ValueError:
        out = {k: v for k, v in row.items() if not str(k).startswith("_")}
        out["可接受范围（用户预设）"] = format_acceptable_range(rule)
        out["状态"] = "⚠️ 数据不可用（无法解析数值）"
        return out

    icon, _label, message = evaluate_guardrail_status(name, bc, bt, rule)
    out = {k: v for k, v in row.items() if not str(k).startswith("_")}
    out["可接受范围（用户预设）"] = format_acceptable_range(rule)
    out["状态"] = f"{icon} {message}"
    return out


def build_rules_from_widget_state(guard_names: List[str]) -> Dict[str, Dict[str, Any]]:
    import streamlit as st

    rules: Dict[str, Dict[str, Any]] = {}
    for i, name in enumerate(guard_names):
        bound = st.session_state.get(f"gr_bound_{i}", BOUND_TWO_SIDED)
        mode = st.session_state.get(f"gr_mode_{i}", MODE_ABSOLUTE_PP)
        rule = default_rule_for_metric(name)
        rule["bound_type"] = bound
        rule["threshold_mode"] = mode
        if mode == MODE_ABSOLUTE_PP:
            rule["limit_pp"] = float(st.session_state.get(f"gr_lim_pp_{i}", rule["limit_pp"]))
        else:
            rule["limit_rel_pct"] = float(st.session_state.get(f"gr_lim_rel_{i}", rule["limit_rel_pct"]))
        rules[name] = rule
    return rules


def sync_guardrail_rule_widgets(rules: Dict[str, Dict[str, Any]], guard_names: List[str]) -> None:
    import streamlit as st

    for i, name in enumerate(guard_names):
        rule = rules.get(name, default_rule_for_metric(name))
        st.session_state[f"gr_bound_{i}"] = rule.get("bound_type", BOUND_TWO_SIDED)
        st.session_state[f"gr_mode_{i}"] = rule.get("threshold_mode", MODE_ABSOLUTE_PP)
        st.session_state[f"gr_lim_pp_{i}"] = float(rule.get("limit_pp", 5.0))
        st.session_state[f"gr_lim_rel_{i}"] = float(rule.get("limit_rel_pct", 20.0))
