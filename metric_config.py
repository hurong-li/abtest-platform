"""指标配置模块：三卡片 + 按钮式选项。"""

from typing import List, Optional, Tuple

import streamlit as st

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
        st.caption("点击按钮多选预设；可添加多个自定义指标（建议 2～3 个）。")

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
    st.caption(
        "为每个护栏指标设置可接受变化范围。"
        "默认：**绝对差异 ±5 pp** 或 **相对变化 ±20%**；可选择 **双边** 或 **单边（仅恶化）**。"
    )

    rules = ensure_guardrail_rules(guard_list, st.session_state.get("guardrail_rules"))
    for i, name in enumerate(guard_list):
        rule = rules.get(name, default_rule_for_metric(name))
        preview = format_acceptable_range(rule)
        with st.expander(f"{name} · 当前预设：{preview}", expanded=len(guard_list) == 1):
            st.radio(
                "边界类型",
                [BOUND_TWO_SIDED, BOUND_ONE_SIDED_WORSE],
                index=0 if rule.get("bound_type", BOUND_TWO_SIDED) == BOUND_TWO_SIDED else 1,
                key=f"gr_bound_{i}",
                horizontal=True,
                help="双边：升降均不可超阈；单边（仅恶化）：仅限制实验组相对对照组变差。",
            )
            mode = st.radio(
                "阈值类型",
                [MODE_ABSOLUTE_PP, MODE_RELATIVE_PCT],
                index=0 if rule.get("threshold_mode", MODE_ABSOLUTE_PP) == MODE_ABSOLUTE_PP else 1,
                key=f"gr_mode_{i}",
                horizontal=True,
            )
            if st.session_state.get(f"gr_mode_{i}", MODE_ABSOLUTE_PP) == MODE_ABSOLUTE_PP:
                st.number_input(
                    "允许幅度 (百分点 pp)",
                    min_value=0.1,
                    max_value=100.0,
                    value=float(rule.get("limit_pp", 5.0)),
                    step=0.1,
                    format="%.1f",
                    key=f"gr_lim_pp_{i}",
                )
            else:
                st.number_input(
                    "允许幅度 (相对 %)",
                    min_value=0.1,
                    max_value=200.0,
                    value=float(rule.get("limit_rel_pct", 20.0)),
                    step=0.5,
                    format="%.1f",
                    key=f"gr_lim_rel_{i}",
                )


def render_metrics_summary():
    north = st.session_state.get("north_star")
    core_list = st.session_state.get("core_metrics_list", [])
    guards = st.session_state.get("guardrail_metrics_list", [])
    core_params = st.session_state.get("core_metric")

    with st.expander("当前指标配置", expanded=True):
        st.write(f"**北极星指标：** {north if north else '未设置'}")
        if core_list:
            tags = " ".join(f"`{m}`" for m in core_list)
            st.markdown(f"**核心指标（{len(core_list)}）：** {tags}")
        else:
            st.warning("尚未选择核心指标。")
        if core_params:
            st.caption(
                f"样本量决策指标：**{core_params['name']}**（{core_params['type']}）"
            )
        if guards:
            tags = " ".join(f"`{m}`" for m in guards)
            st.markdown(f"**护栏指标（{len(guards)}）：** {tags}")
            rules = st.session_state.get("guardrail_rules") or {}
            for g in guards:
                r = rules.get(g, default_rule_for_metric(g))
                st.caption(f"· **{g}**：{format_acceptable_range(r)}（{r.get('bound_type', BOUND_TWO_SIDED)}）")
        else:
            st.caption("**护栏指标：** 无")


def render_decision_metric_params():
    core_list = st.session_state.get("core_metrics_list", [])
    if not core_list:
        return None

    st.markdown("##### 决策指标统计参数（用于样本量计算）")
    st.caption("从已选核心指标中指定一个作为实验决策指标，并填写计算样本量所需参数。")

    decision_name = st.selectbox(
        "决策用核心指标",
        core_list,
        key="decision_metric_name",
    )

    core_type = st.radio(
        "指标类型",
        ["比例类", "连续类"],
        horizontal=True,
        key="decision_metric_type",
    )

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

    if st.session_state.pop("metrics_save_success", False):
        st.success("指标配置已保存！请前往 **「样本量计算器」** 设置决策指标参数。")

    restore_metric_widgets_before_render()
    inject_metric_button_css()

    north = render_north_star_card()
    core_list = render_core_metrics_card()
    guard_list = render_guardrail_metrics_card()
    if guard_list:
        render_guardrail_threshold_settings(guard_list)

    st.markdown("---")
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

        st.session_state.north_star = north
        st.session_state.core_metrics_list = core_list
        st.session_state.guardrail_metrics_list = guard_list
        st.session_state.guardrail_rules = build_rules_from_widget_state(guard_list)
        st.session_state.metrics_configured = True
        st.session_state._metric_widgets_synced = True

        old = st.session_state.get("core_metric")
        if old and old.get("name") not in core_list:
            st.session_state.pop("core_metric", None)

        st.session_state.metrics_save_success = True
        st.rerun()

    if st.session_state.get("metrics_configured"):
        st.markdown("---")
        render_metrics_summary()
