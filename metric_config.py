"""指标配置模块：三卡片 + 按钮式选项。"""

import html
import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from ab_inference import (
    AUTO_INFERENCE_SETTING,
    INFERENCE_METHOD_MAP,
    inference_method_map_rows,
    method_label,
    method_options,
    recommend_method,
)
from ab_stats import calc_sample_size_mean, calc_sample_size_proportion
from guardrail_config import (
    BOUND_ONE_SIDED_WORSE,
    BOUND_TWO_SIDED,
    MODE_ABSOLUTE_PP,
    MODE_RELATIVE_PCT,
    build_rules_from_widget_state,
    default_rule_for_metric,
    ensure_guardrail_rules,
    format_acceptable_range,
    sync_guardrail_rule_widgets,
)

NORTH_STAR_PRESETS = [
    "月活跃用户数",
    "成交总额",
    "页面浏览量",
    "下单转化率",
    "核心功能使用次数",
    "留存率",
]

CORE_PRESETS = [
    "搜索使用率",
    "点击率",
    "筛选使用率",
    "分享率",
    "点赞率",
    "收藏率",
]

GUARDRAIL_PRESETS = [
    "投诉率",
    "月活跃用户数",
    "复购率",
    "客诉解决率",
    "新用户占比",
    "日活跃用户数",
]

MAX_GUARDRAIL = 3
BUTTONS_PER_ROW = 3


def init_metric_state():
    if "core_custom_metrics" not in st.session_state:
        st.session_state.core_custom_metrics = []
    if "guardrail_custom_metrics" not in st.session_state:
        st.session_state.guardrail_custom_metrics = []
    if "core_selected_presets" not in st.session_state:
        st.session_state.core_selected_presets = []
    if "guard_selected_presets" not in st.session_state:
        st.session_state.guard_selected_presets = []
    if "guardrail_rules" not in st.session_state:
        st.session_state.guardrail_rules = {}
    if "north_star_selection" not in st.session_state:
        st.session_state.north_star_selection = None
    if "north_star_use_custom" not in st.session_state:
        st.session_state.north_star_use_custom = False
    if "core_metric_inference_config" not in st.session_state:
        st.session_state.core_metric_inference_config = {}
    if "metrics_saved_snapshot" not in st.session_state:
        st.session_state.metrics_saved_snapshot = None


def _snapshot_fingerprint(snap: Optional[Dict[str, Any]]) -> str:
    if not snap:
        return ""
    return json.dumps(snap, sort_keys=True, ensure_ascii=False, default=str)


def collect_metrics_draft_state() -> Dict[str, Any]:
    """当前表单草稿（尚未保存）。"""
    core_list = get_all_core_metrics()
    guard_list = get_all_guardrail_metrics()
    return {
        "north_star": get_north_star_value(),
        "core_metrics_list": list(core_list),
        "guardrail_metrics_list": list(guard_list),
        "guardrail_rules": (
            build_rules_from_widget_state(guard_list) if guard_list else {}
        ),
        "core_metric_inference_config": (
            build_core_inference_config_from_widgets(core_list) if core_list else {}
        ),
    }


def build_metrics_snapshot_from_widgets(
    north: Optional[str],
    core_list: List[str],
    guard_list: List[str],
) -> Dict[str, Any]:
    return {
        "north_star": north,
        "core_metrics_list": list(core_list),
        "guardrail_metrics_list": list(guard_list),
        "guardrail_rules": build_rules_from_widget_state(guard_list),
        "core_metric_inference_config": build_core_inference_config_from_widgets(core_list),
    }


def ensure_metrics_saved_snapshot() -> None:
    """兼容旧 session：首次加载时从已保存字段补快照。"""
    if not st.session_state.get("metrics_configured"):
        return
    if st.session_state.get("metrics_saved_snapshot"):
        return
    st.session_state.metrics_saved_snapshot = {
        "north_star": st.session_state.get("north_star"),
        "core_metrics_list": list(st.session_state.get("core_metrics_list") or []),
        "guardrail_metrics_list": list(
            st.session_state.get("guardrail_metrics_list") or []
        ),
        "guardrail_rules": dict(st.session_state.get("guardrail_rules") or {}),
        "core_metric_inference_config": dict(
            st.session_state.get("core_metric_inference_config") or {}
        ),
    }


def metrics_config_has_unsaved_changes() -> bool:
    init_metric_state()
    ensure_metrics_saved_snapshot()
    draft = collect_metrics_draft_state()
    snap = st.session_state.get("metrics_saved_snapshot")
    if not snap:
        return bool(
            draft.get("north_star")
            or draft.get("core_metrics_list")
            or draft.get("guardrail_metrics_list")
        )
    return _snapshot_fingerprint(draft) != _snapshot_fingerprint(snap)


def revert_metrics_draft_to_saved() -> None:
    snap = st.session_state.get("metrics_saved_snapshot")
    if snap:
        st.session_state.north_star = snap.get("north_star")
        st.session_state.core_metrics_list = list(snap.get("core_metrics_list") or [])
        st.session_state.guardrail_metrics_list = list(
            snap.get("guardrail_metrics_list") or []
        )
        st.session_state.guardrail_rules = dict(snap.get("guardrail_rules") or {})
        st.session_state.core_metric_inference_config = dict(
            snap.get("core_metric_inference_config") or {}
        )
    else:
        st.session_state.pop("north_star", None)
        st.session_state.pop("core_metrics_list", None)
        st.session_state.pop("guardrail_metrics_list", None)
        st.session_state.guardrail_rules = {}
        st.session_state.core_metric_inference_config = {}
        st.session_state.core_selected_presets = []
        st.session_state.core_custom_metrics = []
        st.session_state.guard_selected_presets = []
        st.session_state.guardrail_custom_metrics = []
        st.session_state.north_star_selection = None
        st.session_state.north_star_use_custom = False
        st.session_state.pop("north_star_custom_text", None)
    st.session_state._metric_widgets_synced = False
    restore_metric_widgets_before_render()


def request_metrics_safe_navigation(step_key: str, *, group_id: Optional[str] = None) -> bool:
    """若存在未保存修改则挂起导航并返回 False。"""
    if st.session_state.get("workflow_step") != "metrics":
        return True
    if not metrics_config_has_unsaved_changes():
        return True
    if step_key == "metrics":
        return True
    st.session_state.metrics_nav_pending = {
        "step_key": step_key,
        "group_id": group_id,
    }
    st.rerun()
    return False


@st.dialog("未保存的修改")
def _metrics_discard_navigation_dialog() -> None:
    st.markdown("您有未保存的指标配置修改，是否放弃并离开？")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("放弃并离开", type="primary", key="metrics_nav_discard_ok"):
            pending = st.session_state.pop("metrics_nav_pending", None) or {}
            revert_metrics_draft_to_saved()
            from workflow_nav import go_to_workflow_step

            go_to_workflow_step(
                pending.get("step_key", "basic"),
                group_id=pending.get("group_id"),
            )
    with c2:
        if st.button("继续编辑", key="metrics_nav_discard_cancel"):
            st.session_state.pop("metrics_nav_pending", None)
            st.rerun()


def render_metrics_navigation_guard() -> None:
    if st.session_state.get("metrics_nav_pending"):
        _metrics_discard_navigation_dialog()


def inject_metrics_unsaved_css(*, dirty: bool) -> None:
    if not dirty:
        return
    st.markdown(
        """
        <style>
        @keyframes metrics-save-pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(21, 112, 239, 0.5); }
            50% { box-shadow: 0 0 0 10px rgba(21, 112, 239, 0); }
        }
        .metrics-dirty-hint {
            color: #b54708;
            background: #fffaeb;
            border: 1px solid #fedf89;
            border-radius: 8px;
            padding: 0.45rem 0.75rem;
            font-size: 0.9rem;
            margin: 0.25rem 0 0.75rem 0;
        }
        div[data-testid="stVerticalBlock"]:has(.metrics-save-marker)
            + div[data-testid="stVerticalBlock"] div.stButton > button {
            animation: metrics-save-pulse 2s ease-in-out infinite;
            background: #1570ef !important;
            border-color: #1570ef !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _infer_core_type_hint(metric_name: str) -> str:
    if metric_name in CORE_PRESETS or "率" in metric_name:
        return "比例类"
    core = st.session_state.get("core_metric") or {}
    if core.get("name") == metric_name:
        return core.get("type", "连续类")
    return "连续类"


def _default_inference_type_hint(metric_name: str) -> str:
    if _infer_core_type_hint(metric_name) == "比例类":
        return "proportion"
    return "continuous_normal"


def _effective_inference_type(metric_name: str, inference_type: str) -> str:
    if not inference_type or inference_type == AUTO_INFERENCE_SETTING:
        return _default_inference_type_hint(metric_name)
    return inference_type


def _resolved_inference_type_label(metric_name: str, inference_type: str) -> str:
    key = _effective_inference_type(metric_name, inference_type)
    return INFERENCE_METHOD_MAP.get(key, INFERENCE_METHOD_MAP["continuous_normal"])["label"]


def _resolved_method_label(
    metric_name: str, inference_type: str, test_method: str
) -> str:
    eff_type = _effective_inference_type(metric_name, inference_type)
    method_id = (
        test_method
        if test_method and test_method != AUTO_INFERENCE_SETTING
        else recommend_method(eff_type)
    )
    return method_label(eff_type, method_id)


LEGACY_AUTO_LABELS = frozenset({"自动推荐", "auto", "Auto", "__auto__"})


def _normalize_inference_setting(value: Any) -> str:
    if value is None or value == "" or value in LEGACY_AUTO_LABELS:
        return AUTO_INFERENCE_SETTING
    if value == AUTO_INFERENCE_SETTING:
        return AUTO_INFERENCE_SETTING
    return str(value)


def _widget_inference_type(metric_name: str, stored_type: str) -> str:
    stored_type = _normalize_inference_setting(stored_type)
    if stored_type == AUTO_INFERENCE_SETTING:
        return _default_inference_type_hint(metric_name)
    if stored_type in INFERENCE_METHOD_MAP:
        return stored_type
    return _default_inference_type_hint(metric_name)


def _widget_test_method(metric_name: str, stored_type: str, stored_method: str) -> str:
    eff_type = _widget_inference_type(metric_name, stored_type)
    stored_method = _normalize_inference_setting(stored_method)
    if stored_method == AUTO_INFERENCE_SETTING:
        return recommend_method(eff_type)
    methods = INFERENCE_METHOD_MAP.get(eff_type, {}).get("methods", {})
    if stored_method in methods:
        return stored_method
    return recommend_method(eff_type)


def _stored_inference_type(metric_name: str, widget_type: str) -> str:
    default_type = _default_inference_type_hint(metric_name)
    if widget_type == default_type:
        return AUTO_INFERENCE_SETTING
    return widget_type


def _stored_test_method(metric_name: str, widget_type: str, widget_method: str) -> str:
    default_method = recommend_method(_widget_inference_type(metric_name, widget_type))
    if widget_method == default_method:
        return AUTO_INFERENCE_SETTING
    return widget_method


def _recommended_inference_type(metric_name: str) -> str:
    return _default_inference_type_hint(metric_name)


RECOMMEND_LABEL_HTML = '<span style="font-size:0.75rem;color:#175CD3;">推荐</span>'
CARET_HTML = (
    '<span style="color:rgba(49,51,63,0.55);font-size:0.75rem;margin-left:0.15rem;">▼</span>'
)


def _option_label_html(label: str, *, recommended: bool, with_caret: bool = True) -> str:
    text = html.escape(label)
    parts = [text]
    if recommended:
        parts.append(RECOMMEND_LABEL_HTML)
    if with_caret:
        parts.append(CARET_HTML)
    return " ".join(parts)


def _type_option_label(type_key: str) -> str:
    return INFERENCE_METHOD_MAP[type_key]["label"]


def _method_option_label(type_key: str, method_id: str) -> str:
    return method_label(type_key, method_id)


def _is_recommended_type(metric_name: str, type_key: str) -> bool:
    return type_key == _recommended_inference_type(metric_name)


def _is_recommended_method(type_key: str, method_id: str) -> bool:
    return method_id == recommend_method(type_key)


def ensure_core_metric_inference_config(core_list: List[str]) -> Dict[str, Dict[str, Any]]:
    stored = dict(st.session_state.get("core_metric_inference_config") or {})
    out: Dict[str, Dict[str, Any]] = {}
    for name in core_list:
        item = stored.get(name, {})
        out[name] = {
            "inference_type": _normalize_inference_setting(
                item.get("inference_type")
            ),
            "test_method": _normalize_inference_setting(item.get("test_method")),
        }
    st.session_state.core_metric_inference_config = out
    return out


def sync_core_inference_widgets(core_list: List[str]) -> None:
    cfg = ensure_core_metric_inference_config(core_list)
    for i, name in enumerate(core_list):
        item = cfg.get(name, {})
        st.session_state[f"mc_inf_type_{i}"] = _widget_inference_type(
            name, item.get("inference_type", AUTO_INFERENCE_SETTING)
        )
        st.session_state[f"mc_inf_method_{i}"] = _widget_test_method(
            name,
            item.get("inference_type", AUTO_INFERENCE_SETTING),
            item.get("test_method", AUTO_INFERENCE_SETTING),
        )


def prime_core_inference_widgets(core_list: List[str]) -> None:
    """每次渲染前把控件值规范为具体类型/方法（兼容旧 session 中的「自动推荐」）。"""
    cfg = ensure_core_metric_inference_config(core_list)
    for i, name in enumerate(core_list):
        item = cfg.get(name, {})
        type_key = f"mc_inf_type_{i}"
        method_key = f"mc_inf_method_{i}"
        expected_type = _widget_inference_type(
            name, item.get("inference_type", AUTO_INFERENCE_SETTING)
        )
        expected_method = _widget_test_method(
            name,
            item.get("inference_type", AUTO_INFERENCE_SETTING),
            item.get("test_method", AUTO_INFERENCE_SETTING),
        )
        cur_type = st.session_state.get(type_key)
        if (
            cur_type is None
            or cur_type == "自动推荐"
            or _normalize_inference_setting(cur_type) == AUTO_INFERENCE_SETTING
            or cur_type not in INFERENCE_METHOD_MAP
        ):
            st.session_state[type_key] = expected_type

        eff_type = str(st.session_state.get(type_key) or expected_type)
        valid_methods = INFERENCE_METHOD_MAP.get(
            eff_type, INFERENCE_METHOD_MAP["continuous_normal"]
        )["methods"]
        cur_method = st.session_state.get(method_key)
        if (
            cur_method is None
            or cur_method == "自动推荐"
            or _normalize_inference_setting(cur_method) == AUTO_INFERENCE_SETTING
            or cur_method not in valid_methods
        ):
            st.session_state[method_key] = _widget_test_method(
                name,
                _stored_inference_type(name, eff_type),
                item.get("test_method", AUTO_INFERENCE_SETTING),
            )


def build_core_inference_config_from_widgets(core_list: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for i, name in enumerate(core_list):
        widget_type = str(st.session_state.get(f"mc_inf_type_{i}", _default_inference_type_hint(name)))
        widget_method = str(
            st.session_state.get(
                f"mc_inf_method_{i}",
                recommend_method(_widget_inference_type(name, AUTO_INFERENCE_SETTING)),
            )
        )
        out[name] = {
            "inference_type": _stored_inference_type(name, widget_type),
            "test_method": _stored_test_method(name, widget_type, widget_method),
        }
    return out


def render_inference_method_map_help() -> None:
    with st.expander("推荐检验方法映射表（帮助文档）", expanded=False):
        st.dataframe(
            pd.DataFrame(inference_method_map_rows()),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "平台将依据数据类型、偏度、零值占比、方差/均值比与字段名自动识别指标类型；"
            "未手动覆盖时，下拉框展示预计采用的指标类型与默认检验方法。"
        )


def _inject_inference_select_css() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="column"]:has(.mc-inf-select-face) {
            position: relative !important;
        }
        div[data-testid="column"]:has(.mc-inf-select-face) .mc-inf-select-face {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.15rem;
            padding: 0.45rem 0.75rem;
            border: 1px solid rgba(49,51,63,0.2);
            border-radius: 0.5rem;
            min-height: 2.4rem;
            font-size: 0.875rem;
            background: rgba(255,255,255,0.05);
            box-sizing: border-box;
            pointer-events: none;
        }
        div[data-testid="column"]:has(.mc-inf-select-face) [data-testid="stPopover"] {
            position: absolute !important;
            top: 0 !important;
            left: 0 !important;
            right: 0 !important;
            width: 100% !important;
            height: 2.5rem !important;
            margin: 0 !important;
            padding: 0 !important;
            z-index: 2;
        }
        div[data-testid="column"]:has(.mc-inf-select-face) [data-testid="stPopover"] > button {
            width: 100% !important;
            height: 2.5rem !important;
            min-height: 2.5rem !important;
            opacity: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        div[data-testid="column"]:has(.mc-inf-select-face) [data-testid="stPopover"] > button p,
        div[data-testid="column"]:has(.mc-inf-select-face) [data-testid="stPopover"] > button span,
        div[data-testid="column"]:has(.mc-inf-select-face) [data-testid="stPopover"] > button div {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_inference_option_picker(
    *,
    options: List[str],
    session_key: str,
    current: str,
    option_label,
    is_recommended,
    picker_prefix: str,
) -> None:
    for idx, opt in enumerate(options):
        lb = option_label(opt)
        rec = is_recommended(opt)
        is_current = opt == current
        prefix = "✓ " if is_current else ""
        suffix = " 推荐" if rec else ""
        btn_type = "primary" if is_current else "secondary"
        if st.button(
            f"{prefix}{lb}{suffix}",
            key=f"{picker_prefix}_{idx}",
            use_container_width=True,
            type=btn_type,
            disabled=is_current,
        ):
            st.session_state[session_key] = opt
            st.rerun()


def _render_inference_popover_select(
    *,
    face_id: str,
    face_inner: str,
    options: List[str],
    session_key: str,
    current: str,
    option_label,
    is_recommended,
    picker_prefix: str,
    select_label: str,
) -> None:
    st.markdown(
        f'<div id="{face_id}" class="mc-inf-select-face">{face_inner}</div>',
        unsafe_allow_html=True,
    )
    if hasattr(st, "popover"):
        with st.popover(" ", use_container_width=True):
            st.caption(f"可选{select_label}")
            _render_inference_option_picker(
                options=options,
                session_key=session_key,
                current=current,
                option_label=option_label,
                is_recommended=is_recommended,
                picker_prefix=picker_prefix,
            )
    else:
        with st.expander(f"选择{select_label}", expanded=False):
            _render_inference_option_picker(
                options=options,
                session_key=session_key,
                current=current,
                option_label=option_label,
                is_recommended=is_recommended,
                picker_prefix=picker_prefix,
            )


def _render_type_select(
    *,
    row_id: int,
    metric_name: str,
    type_keys: List[str],
    type_key: str,
) -> str:
    session_key = f"mc_inf_type_{row_id}"
    recommended = _recommended_inference_type(metric_name)
    if type_key not in type_keys:
        type_key = recommended
        st.session_state[session_key] = type_key

    current = str(st.session_state.get(session_key, type_key))
    try:
        idx = type_keys.index(current)
    except ValueError:
        idx = type_keys.index(recommended)

    def fmt(k: str) -> str:
        label = _type_option_label(k)
        return f"{label}  ✓推荐" if k == recommended else f"  {label}"

    picked = st.selectbox(
        "指标类型",
        options=type_keys,
        index=idx,
        format_func=fmt,
        key=session_key,
        label_visibility="collapsed",
    )
    return picked


def _render_method_select(
    *,
    row_id: int,
    picked_type: str,
    method_ids: List[str],
    method_key: str,
) -> None:
    recommended = recommend_method(picked_type)
    current = str(st.session_state.get(method_key, recommended))
    if current not in method_ids:
        current = recommended
        st.session_state[method_key] = current

    try:
        idx = method_ids.index(current)
    except ValueError:
        idx = method_ids.index(recommended)

    def fmt(mid: str) -> str:
        label = method_label(picked_type, mid)
        return f"{label}  ✓推荐" if mid == recommended else f"  {label}"

    st.selectbox(
        "统计检验方法",
        options=method_ids,
        index=idx,
        format_func=fmt,
        key=method_key,
        label_visibility="collapsed",
    )



def render_core_metric_gray_thresholds(core_list):
    """核心指标灰度下跌告警阈值配置（每个指标独立设置）。"""
    if not core_list:
        return
    st.markdown("##### 核心指标 · 灰度下跌告警")
    st.info(
        "灰度测试期间仅做阈值比较（不做统计检验）。"
        "若核心指标下跌超过阈值，触发告警/回滚。每个指标可独立设置。"
    )
    with st.expander("核心指标阈值配置", expanded=False):
        for name in core_list:
            mk = f"gray_t_mode_{name}"
            vk = f"gray_t_value_{name}"
            if mk not in st.session_state:
                st.session_state[mk] = "相对下跌 (%)"
            if vk not in st.session_state:
                st.session_state[vk] = 10.0

        for name in core_list:
            with st.container(border=True):
                c0, c1, c2 = st.columns([1.5, 1.2, 1.5])
                with c0:
                    st.caption(f"**{name}**")
                with c1:
                    st.radio(
                        "类型", ["相对下跌 (%)", "绝对下跌"],
                        horizontal=True, key=f"gray_t_mode_{name}", label_visibility="collapsed",
                    )
                with c2:
                    mode = str(st.session_state.get(f"gray_t_mode_{name}", "相对下跌 (%)"))
                    raw = float(st.session_state.get(f"gray_t_value_{name}", 10.0))
                    if mode == "相对下跌 (%)":
                        st.number_input(
                            "阈值 (%)", 0.1, 100.0, value=max(0.1, raw),
                            step=0.5, format="%.1f", key=f"gray_t_value_{name}",
                            label_visibility="collapsed",
                        )
                    else:
                        st.number_input(
                            "阈值（绝对）", 0.01, value=max(0.01, raw),
                            step=0.1, format="%.2f", key=f"gray_t_value_{name}",
                            label_visibility="collapsed",
                        )



def render_core_metric_inference_settings(core_list: List[str]) -> None:
    if not core_list:
        return

    st.markdown("##### 核心指标 · 统计检验方法")
    st.caption(
        "指标类型默认按指标名称匹配；点击 ▼ 展开可选类型/方法，"
        "推荐项以蓝色「推荐」显示在名称旁（字号与「决策」一致）。"
        " 配置在保存指标后同步至 **统计检验** 步骤。",
        unsafe_allow_html=True,
    )
    render_inference_method_map_help()
    _inject_inference_select_css()

    ensure_core_metric_inference_config(core_list)
    prime_core_inference_widgets(core_list)
    decision_name = (st.session_state.get("core_metric") or {}).get("name")

    h1, h2, h3, h4 = st.columns([2.0, 1.8, 3.0, 0.8])
    h1.markdown("**核心指标**")
    h2.markdown("**指标类型**")
    h3.markdown("**统计检验方法**")
    h4.markdown("**操作**")

    type_keys = list(INFERENCE_METHOD_MAP.keys())

    for i, name in enumerate(core_list):
        cols = st.columns([2.0, 1.8, 3.0, 0.8])
        with cols[0]:
            st.markdown(f"**{name}**")

        with cols[1]:
            type_key = str(
                st.session_state.get(
                    f"mc_inf_type_{i}", _recommended_inference_type(name)
                )
            )
            picked_type = _render_type_select(
                row_id=i,
                metric_name=name,
                type_keys=type_keys,
                type_key=type_key,
            )

        with cols[2]:
            methods = method_options(picked_type)
            method_ids = [m[0] for m in methods]
            method_key = f"mc_inf_method_{i}"
            cur_method = st.session_state.get(method_key)
            if cur_method not in method_ids:
                st.session_state[method_key] = recommend_method(picked_type)

            _render_method_select(
                row_id=i,
                picked_type=picked_type,
                method_ids=method_ids,
                method_key=method_key,
            )

        with cols[3]:
            if st.button("↺", key=f"mc_inf_reset_{i}", help="重置为默认匹配（随指标类型）"):
                default_type = _default_inference_type_hint(name)
                default_method = recommend_method(default_type)
                st.session_state.core_metric_inference_config[name] = {
                    "inference_type": AUTO_INFERENCE_SETTING,
                    "test_method": AUTO_INFERENCE_SETTING,
                }
                st.session_state[f"mc_inf_type_{i}"] = default_type
                st.session_state[f"mc_inf_method_{i}"] = default_method
                st.rerun()

        st.session_state.core_metric_inference_config[name] = {
            "inference_type": _stored_inference_type(name, picked_type),
            "test_method": _stored_test_method(
                name,
                picked_type,
                str(st.session_state.get(f"mc_inf_method_{i}", recommend_method(picked_type))),
            ),
        }


def restore_metric_widgets_before_render():
    if not st.session_state.get("metrics_configured"):
        return
    if st.session_state.get("_metric_widgets_synced"):
        return

    north = st.session_state.get("north_star")
    if north in NORTH_STAR_PRESETS:
        st.session_state.north_star_selection = north
        st.session_state.north_star_use_custom = False
    elif north:
        st.session_state.north_star_use_custom = True
        st.session_state.north_star_selection = None
        st.session_state.north_star_custom_text = north

    core_list = st.session_state.get("core_metrics_list", [])
    st.session_state.core_selected_presets = [
        p for p in core_list if p in CORE_PRESETS
    ]
    st.session_state.core_custom_metrics = [
        m for m in core_list if m not in CORE_PRESETS
    ]

    guard_list = st.session_state.get("guardrail_metrics_list", [])
    st.session_state.guard_selected_presets = [
        p for p in guard_list if p in GUARDRAIL_PRESETS
    ]
    st.session_state.guardrail_custom_metrics = [
        m for m in guard_list if m not in GUARDRAIL_PRESETS
    ]

    rules = ensure_guardrail_rules(guard_list, st.session_state.get("guardrail_rules"))
    st.session_state.guardrail_rules = rules
    sync_guardrail_rule_widgets(rules, guard_list)

    core_list = st.session_state.get("core_metrics_list", [])
    if core_list:
        sync_core_inference_widgets(core_list)

    st.session_state._metric_widgets_synced = True


def inject_metric_button_css():
    st.markdown(
        """
        <style>
        div[data-testid="stVerticalBlockBorderWrapper"] {
            margin-bottom: 1rem;
        }
        .metric-card-title {
            font-size: 1.15rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        /* 指标卡片内（border 容器）：选中为蓝色，未选中为白底 */
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button {
            width: 100%;
            border-radius: 10px;
            font-weight: 500;
            padding: 0.5rem 0.75rem;
            box-shadow: none;
            transition: all 0.15s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[kind="secondary"],
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"] {
            border: 1px solid #d0d5dd !important;
            background: #ffffff !important;
            background-color: #ffffff !important;
            color: #344054 !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[kind="secondary"]:hover,
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"]:hover {
            border-color: #98a2b3 !important;
            color: #101828 !important;
            background: #f9fafb !important;
            background-color: #f9fafb !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[kind="primary"],
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
            background: #1570ef !important;
            background-color: #1570ef !important;
            border: 1px solid #1570ef !important;
            border-color: #1570ef !important;
            color: #ffffff !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[kind="primary"]:hover,
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"]:hover {
            background: #175cd3 !important;
            background-color: #175cd3 !important;
            border-color: #175cd3 !important;
            color: #ffffff !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[kind="primary"] p,
        div[data-testid="stVerticalBlockBorderWrapper"]
            div[data-testid="column"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] p {
            color: #ffffff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_option_buttons(
    options: List[str],
    selected: List[str],
    key_prefix: str,
    *,
    single: bool = False,
    max_select: Optional[int] = None,
) -> None:
    """渲染可点击切换的按钮组（选中为蓝色高亮）。"""
    for row_start in range(0, len(options), BUTTONS_PER_ROW):
        cols = st.columns(BUTTONS_PER_ROW)
        row_opts = options[row_start : row_start + BUTTONS_PER_ROW]
        for col_idx, opt in enumerate(row_opts):
            with cols[col_idx]:
                is_selected = opt in selected
                if st.button(
                    opt,
                    key=f"{key_prefix}_btn_{opt}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    if single:
                        if is_selected:
                            selected.clear()
                        else:
                            selected.clear()
                            selected.append(opt)
                    elif is_selected:
                        selected.remove(opt)
                    elif max_select and len(selected) >= max_select:
                        st.warning(f"最多选择 {max_select} 项。")
                    else:
                        selected.append(opt)
                    st.rerun()


def _read_custom_metrics(prefix: str, storage_key: str) -> List[str]:
    names = []
    for i in range(len(st.session_state[storage_key])):
        val = st.session_state.get(f"{prefix}_custom_input_{i}", "")
        if val and str(val).strip():
            names.append(str(val).strip())
    return names


def get_all_core_metrics() -> List[str]:
    return list(st.session_state.core_selected_presets) + _read_custom_metrics(
        "core", "core_custom_metrics"
    )


def get_all_guardrail_metrics() -> List[str]:
    return list(st.session_state.guard_selected_presets) + _read_custom_metrics(
        "guard", "guardrail_custom_metrics"
    )


def get_north_star_value() -> Optional[str]:
    if st.session_state.north_star_use_custom:
        text = st.session_state.get("north_star_custom_text", "") or ""
        return text.strip() or None
    return st.session_state.north_star_selection


def render_north_star_card():
    with st.container(border=True):
        st.markdown('<p class="metric-card-title">1. 北极星指标 ★</p>', unsafe_allow_html=True)
        st.caption("必选 1 项：点选预设按钮，或点「添加自定义北极星指标」后填写名称。")

        st.markdown("**预设选项**")
        for row_start in range(0, len(NORTH_STAR_PRESETS), BUTTONS_PER_ROW):
            cols = st.columns(BUTTONS_PER_ROW)
            for col_idx, opt in enumerate(
                NORTH_STAR_PRESETS[row_start : row_start + BUTTONS_PER_ROW]
            ):
                with cols[col_idx]:
                    is_sel = (
                        st.session_state.north_star_selection == opt
                        and not st.session_state.north_star_use_custom
                    )
                    if st.button(
                        opt,
                        key=f"north_star_btn_{opt}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        if is_sel:
                            st.session_state.north_star_selection = None
                        else:
                            st.session_state.north_star_selection = opt
                            st.session_state.north_star_use_custom = False
                        st.rerun()

        st.markdown("**自定义指标**")
        c1, c2 = st.columns([1, 3])
        with c1:
            custom_active = st.session_state.north_star_use_custom
            if st.button(
                "添加自定义北极星指标",
                key="north_star_custom_btn",
                type="primary" if custom_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.north_star_use_custom = True
                st.session_state.north_star_selection = None
                st.rerun()
        with c2:
            if custom_active:
                st.text_input(
                    "自定义指标名称",
                    placeholder="例如：用户终身价值",
                    key="north_star_custom_text",
                    label_visibility="collapsed",
                )

        return get_north_star_value()


def render_core_metrics_card():
    with st.container(border=True):
        st.markdown('<p class="metric-card-title">2. 核心指标</p>', unsafe_allow_html=True)
        st.caption(
            "点击按钮多选预设；可添加多个自定义指标（建议 2～3 个）。"
            " 其中 **1 个** 需在「样本量计算器」里指定为 **决策指标**（主检验与样本量）；"
            " 其余为核心关注指标。"
        )

        st.markdown("**预设选项**")
        render_option_buttons(
            CORE_PRESETS,
            st.session_state.core_selected_presets,
            "core",
        )

        st.markdown("**自定义指标**")
        c1, c2 = st.columns([1, 3])
        with c1:
            if st.button(
                "添加自定义核心指标",
                key="core_add_custom",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state.core_custom_metrics.append("")
                st.rerun()

        to_remove = []
        for i in range(len(st.session_state.core_custom_metrics)):
            c1, c2 = st.columns([5, 1])
            with c1:
                st.text_input(
                    f"自定义核心指标 {i + 1}",
                    placeholder="输入指标名称",
                    key=f"core_custom_input_{i}",
                    label_visibility="collapsed",
                )
            with c2:
                if st.button("🗑", key=f"core_custom_del_{i}", help="删除"):
                    to_remove.append(i)
        for idx in reversed(to_remove):
            st.session_state.core_custom_metrics.pop(idx)
            st.rerun()

        return get_all_core_metrics()


def render_guardrail_metrics_card():
    with st.container(border=True):
        st.markdown('<p class="metric-card-title">3. 护栏指标</p>', unsafe_allow_html=True)
        st.caption(f"点击按钮多选（合计不超过 {MAX_GUARDRAIL} 个），可添加自定义。")

        st.markdown("**预设选项**")
        render_option_buttons(
            GUARDRAIL_PRESETS,
            st.session_state.guard_selected_presets,
            "guard",
            max_select=MAX_GUARDRAIL,
        )

        st.markdown("**自定义指标**")
        c1, c2 = st.columns([1, 3])
        with c1:
            current_total = len(get_all_guardrail_metrics())
            if st.button(
                "添加自定义护栏指标",
                key="guard_add_custom",
                type="secondary",
                use_container_width=True,
            ):
                if current_total >= MAX_GUARDRAIL:
                    st.warning(f"护栏指标最多 {MAX_GUARDRAIL} 个。")
                else:
                    st.session_state.guardrail_custom_metrics.append("")
                    st.rerun()

        to_remove = []
        for i in range(len(st.session_state.guardrail_custom_metrics)):
            c1, c2 = st.columns([5, 1])
            with c1:
                st.text_input(
                    f"自定义护栏 {i + 1}",
                    placeholder="输入指标名称",
                    key=f"guard_custom_input_{i}",
                    label_visibility="collapsed",
                )
            with c2:
                if st.button("🗑", key=f"guard_custom_del_{i}", help="删除"):
                    to_remove.append(i)
        for idx in reversed(to_remove):
            st.session_state.guardrail_custom_metrics.pop(idx)
            st.rerun()

        selected = get_all_guardrail_metrics()
        if len(selected) > MAX_GUARDRAIL:
            st.error(f"护栏指标已选 {len(selected)} 个，请删减至 {MAX_GUARDRAIL} 个以内。")
        return selected


def render_guardrail_threshold_settings(guard_list: List[str]) -> None:
    if not guard_list:
        return

    st.markdown("##### 护栏指标阈值")
    st.info(
        "为每个护栏指标设置可接受变化范围。"
        "默认：**绝对差异 ±5 pp** 或 **相对变化 ±20%**；可选择 **双边** 或 **单边（仅恶化）**。"
    )

    rules = ensure_guardrail_rules(guard_list, st.session_state.get("guardrail_rules"))
    with st.expander("护栏指标阈值配置", expanded=False):
        for i, name in enumerate(guard_list):
            rule = rules.get(name, default_rule_for_metric(name))
            with st.container(border=True):
                c0, c1, c2, c3 = st.columns([1.5, 1.2, 1.2, 1.5])
                with c0:
                    st.caption(f"**{name}**")
                with c1:
                    st.radio(
                        "边界", [BOUND_TWO_SIDED, BOUND_ONE_SIDED_WORSE],
                        index=0 if rule.get("bound_type", BOUND_TWO_SIDED) == BOUND_TWO_SIDED else 1,
                        key=f"gr_bound_{i}", horizontal=True, label_visibility="collapsed",
                    )
                with c2:
                    st.radio(
                        "类型", [MODE_ABSOLUTE_PP, MODE_RELATIVE_PCT],
                        index=0 if rule.get("threshold_mode", MODE_ABSOLUTE_PP) == MODE_ABSOLUTE_PP else 1,
                        key=f"gr_mode_{i}", horizontal=True, label_visibility="collapsed",
                    )
                with c3:
                    cur_mode = st.session_state.get(f"gr_mode_{i}", MODE_ABSOLUTE_PP)
                    if cur_mode == MODE_ABSOLUTE_PP:
                        st.number_input(
                            "幅度 (pp)", 0.1, 100.0, value=float(rule.get("limit_pp", 5.0)),
                            step=0.1, format="%.1f", key=f"gr_lim_pp_{i}", label_visibility="collapsed",
                        )
                    else:
                        st.number_input(
                            "幅度 (%)", 0.1, 200.0, value=float(rule.get("limit_rel_pct", 20.0)),
                            step=0.5, format="%.1f", key=f"gr_lim_rel_{i}", label_visibility="collapsed",
                        )


def render_metrics_summary(*, use_saved_snapshot: bool = True) -> None:
    if use_saved_snapshot:
        ensure_metrics_saved_snapshot()
        snap = st.session_state.get("metrics_saved_snapshot") or {}
        north = snap.get("north_star")
        core_list = list(snap.get("core_metrics_list") or [])
        guards = list(snap.get("guardrail_metrics_list") or [])
        rules = dict(snap.get("guardrail_rules") or {})
        inf_cfg = dict(snap.get("core_metric_inference_config") or {})
    else:
        north = st.session_state.get("north_star")
        core_list = st.session_state.get("core_metrics_list", [])
        guards = st.session_state.get("guardrail_metrics_list", [])
        rules = st.session_state.get("guardrail_rules") or {}
        inf_cfg = st.session_state.get("core_metric_inference_config") or {}

    core_params = st.session_state.get("core_metric")

    with st.expander("当前指标配置（已保存）", expanded=True):
        if not north and not core_list and not guards:
            st.caption("尚未保存任何指标配置。")
        else:
            if north:
                st.markdown(f"**北极星指标**  \n&nbsp;&nbsp;• {north}")

            if core_list:
                st.markdown(f"**核心指标 ({len(core_list)})**")
                for name in core_list:
                    item = inf_cfg.get(name, {})
                    eff_type = _effective_inference_type(
                        name, item.get("inference_type", AUTO_INFERENCE_SETTING)
                    )
                    eff_method = item.get("test_method", AUTO_INFERENCE_SETTING)
                    if _normalize_inference_setting(eff_method) == AUTO_INFERENCE_SETTING:
                        eff_method = recommend_method(eff_type)
                    type_label = _type_option_label(eff_type)
                    method_label_text = _method_option_label(eff_type, eff_method)
                    st.markdown(
                        f"&nbsp;&nbsp;• {name} &nbsp;({type_label}，{method_label_text})"
                    )
            else:
                st.warning("尚未选择核心指标。")

            if guards:
                st.markdown(f"**护栏指标 ({len(guards)})**")
                for g in guards:
                    r = rules.get(g, default_rule_for_metric(g))
                    st.markdown(
                        f"&nbsp;&nbsp;• {g} &nbsp;({format_acceptable_range(r)}，"
                        f"{r.get('bound_type', BOUND_TWO_SIDED)})"
                    )
            else:
                st.caption("**护栏指标：** 无")


def get_configured_inference_type(metric_name: str) -> str:
    """读取指标配置中为该核心指标设定的指标类型（推断类型 key）。"""
    cfg = st.session_state.get("core_metric_inference_config") or {}
    stored = cfg.get(metric_name, {}).get("inference_type", AUTO_INFERENCE_SETTING)
    return _widget_inference_type(metric_name, stored)


def sample_size_category_for_inference(inference_type_key: str) -> str:
    """样本量公式仍分比例 / 连续两类，由指标类型映射。"""
    if inference_type_key == "proportion":
        return "比例类"
    return "连续类"


def render_configured_metric_type_readonly(metric_name: str) -> Tuple[str, str, str]:
    """展示指标配置中的指标类型，返回 (type_key, label, sample_size_category)。"""
    type_key = get_configured_inference_type(metric_name)
    type_label = _type_option_label(type_key)
    core_type = sample_size_category_for_inference(type_key)
    st.markdown(
        '<p style="font-size:0.875rem;font-weight:500;color:#31333f;'
        'margin:0 0 0.35rem 0;">指标类型</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p style="font-size:0.92rem;color:#101828;margin:0 0 0.25rem 0;">{type_label}</p>',
        unsafe_allow_html=True,
    )
    st.success("✅ 已沿用「指标配置」中的设定；如需修改请返回指标配置页。")
    return type_key, type_label, core_type


def render_decision_metric_params():
    core_list = st.session_state.get("core_metrics_list", [])
    if not core_list:
        return None

    ensure_core_metric_inference_config(core_list)

    st.markdown("##### 决策指标统计参数（用于样本量计算）")
    st.caption("从已选核心指标中指定一个作为实验决策指标，并填写计算样本量所需参数。")

    decision_name = st.selectbox(
        "决策用核心指标",
        core_list,
        key="decision_metric_name",
    )

    type_key, type_label, core_type = render_configured_metric_type_readonly(decision_name)

    if core_type == "比例类":
        baseline_pct = st.number_input(
            "基准转化率 (%)", 0.01, 99.99, 20.0, 0.1, format="%.2f", key="dec_baseline_pct"
        )
        mde_pp = st.number_input(
            "最小可检测效应（百分点）", 0.01, 50.0, 5.0, 0.1, format="%.2f", key="dec_mde_pp"
        )
        params = {
            "name": decision_name,
            "type": core_type,
            "inference_type": type_key,
            "inference_type_label": type_label,
            "baseline_pct": baseline_pct,
            "mde_pp": mde_pp,
            "baseline_mean": 0.0,
            "mde_abs": 0.0,
            "std": 1.0,
        }
    else:
        baseline_mean = st.number_input(
            "基准均值", 0.01, value=100.0, step=1.0, key="dec_baseline_mean"
        )
        mde_abs = st.number_input(
            "最小可检测效应（绝对差值）", 0.01, value=5.0, step=0.5, key="dec_mde_abs"
        )
        std = st.number_input("预估标准差", 0.01, value=50.0, step=1.0, key="dec_std")
        params = {
            "name": decision_name,
            "type": core_type,
            "inference_type": type_key,
            "inference_type_label": type_label,
            "baseline_pct": 0.0,
            "mde_pp": 0.0,
            "baseline_mean": baseline_mean,
            "mde_abs": mde_abs,
            "std": std,
        }

    preview_alpha, preview_power = 0.05, 0.80
    n_preview = preview_core_sample_size(
        core_type,
        preview_alpha,
        preview_power,
        params["baseline_pct"],
        params["mde_pp"],
        params["baseline_mean"],
        params["mde_abs"],
        params["std"],
    )
    if n_preview:
        st.info(f"预览（α=0.05，功效 80%）：每组约 **{n_preview:,}** 个样本。")

    if st.button("保存决策指标参数", key="save_decision_params", type="secondary"):
        st.session_state.core_metric = params
        st.success(f"已保存决策指标「{decision_name}」的参数。")

    return st.session_state.get("core_metric")


def preview_core_sample_size(
    core_type: str,
    alpha: float,
    power: float,
    baseline_pct: float,
    mde_pp: float,
    baseline_mean: float,
    mde_abs: float,
    std: float,
) -> Optional[int]:
    if core_type == "比例类":
        p = baseline_pct / 100.0
        mde = mde_pp / 100.0
        return calc_sample_size_proportion(p, mde, alpha, power)
    return calc_sample_size_mean(std, mde_abs, alpha, power)


def get_metrics_step_status() -> Tuple[bool, str]:
    """指标配置页：表单填完且已点击保存。"""
    init_metric_state()
    north = get_north_star_value()
    core = get_all_core_metrics()
    guards = get_all_guardrail_metrics()
    if not north:
        return False, "请设置北极星指标（必选 1 项）。"
    if not core:
        return False, "请至少选择或添加 1 个核心指标。"
    if len(guards) > MAX_GUARDRAIL:
        return False, f"护栏指标不能超过 {MAX_GUARDRAIL} 个，请删减后保存。"
    if not st.session_state.get("metrics_configured"):
        return False, "请确认填写无误后，点击「保存指标配置」。"
    return True, ""


def render_metric_config():
    st.caption("点击按钮选择指标；选中项为蓝色高亮。")
    init_metric_state()
    ensure_metrics_saved_snapshot()
    render_metrics_navigation_guard()

    if st.session_state.pop("metrics_save_success", False):
        st.success("指标配置已更新。请前往 **「样本量计算器」** 设置决策指标参数。")

    restore_metric_widgets_before_render()
    inject_metric_button_css()

    north = render_north_star_card()
    core_list = render_core_metrics_card()
    if core_list:
        render_core_metric_inference_settings(core_list)
        render_core_metric_gray_thresholds(core_list)
    guard_list = render_guardrail_metrics_card()
    if guard_list:
        render_guardrail_threshold_settings(guard_list)

    dirty = metrics_config_has_unsaved_changes()
    inject_metrics_unsaved_css(dirty=dirty)

    st.markdown("---")
    if dirty:
        st.markdown(
            '<p class="metrics-dirty-hint">✏️ 配置已修改，尚未保存</p>',
            unsafe_allow_html=True,
        )

    st.markdown('<span class="metrics-save-marker"></span>', unsafe_allow_html=True)
    if st.button("保存指标配置", type="primary", key="save_metrics_btn"):
        if not north:
            st.error("请设置北极星指标（必选 1 项）。")
            return
        if not core_list:
            st.error("请至少选择或添加 1 个核心指标。")
            return
        if len(guard_list) > MAX_GUARDRAIL:
            st.error(f"护栏指标不能超过 {MAX_GUARDRAIL} 个。")
            return

        snapshot = build_metrics_snapshot_from_widgets(north, core_list, guard_list)
        st.session_state.north_star = north
        st.session_state.core_metrics_list = core_list
        st.session_state.guardrail_metrics_list = guard_list
        st.session_state.guardrail_rules = snapshot["guardrail_rules"]
        st.session_state.core_metric_inference_config = snapshot[
            "core_metric_inference_config"
        ]
        st.session_state.metrics_saved_snapshot = snapshot
        st.session_state.metrics_configured = True
        st.session_state._metric_widgets_synced = True

        old = st.session_state.get("core_metric")
        if old and old.get("name") not in core_list:
            st.session_state.pop("core_metric", None)

        st.session_state.metrics_save_success = True
        st.rerun()

    if st.session_state.get("metrics_configured"):
        st.markdown("---")
        if dirty:
            st.warning(
                "⚠️ 当前显示的是已保存的配置。您有未保存的修改，"
                "请点击上方 **「保存指标配置」** 使其生效。"
            )
        render_metrics_summary(use_saved_snapshot=True)
