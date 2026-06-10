import csv
import datetime
import io
import json
import math

import plot_style  # noqa: F401 — 初始化 matplotlib 中文字体
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy import stats

from ab_inference import AUTO_INFERENCE_SETTING, INFERENCE_METHOD_MAP, method_label, recommend_method
from guardrail_config import format_acceptable_range
from ab_stats import (
    analyze_traffic_history_csv,
    calc_experiment_duration,
    calc_sample_size_mean,
    calc_sample_size_proportion,
    calc_total_sample,
)
from workflow_nav import (
    go_to_workflow_step,
    render_workflow_scroll_anchor,
    render_workflow_scroll_to_top_if_needed,
    request_workflow_scroll_to_top,
)
from aa_test import render_aa_test
from ab_simulation import render_ab_experiment_simulation
from ab_transition import get_formal_split_result
from experiment_launch import render_experiment_launch
from experiment_report import render_experiment_report_sections, render_statistical_analysis_page
from change_type_ui import render_change_type_selector
from rollout_simulation import (
    CHANGE_TYPES,
    CHANGE_TYPE_SCORE_CONFIG,
    CODE_QUALITY_SCORE_INTRO,
    change_type_reference_rows,
    get_score_config,
)
from metric_config import (
    render_decision_metric_params,
    render_metric_config,
    get_metrics_step_status,
    request_metrics_safe_navigation,
)
from splitting import (
    EXPERIMENT_UNITS,
    HASH_ALGORITHMS,
    VARIANT_LETTERS,
    default_ratios,
    default_variant_labels,
    hash_assign,
    render_stratified_split_config,
    split_result_payload,
    simulate_strata,
    stratum_preset_by_label,
    combine_stratum_parts,
    variant_labels,
    version_display_label,
    version_metric_html,
    version_visual,
)

# 请改成你的笔名
st.set_page_config(page_title="A/B 测试分析", layout="wide")

if "page" not in st.session_state:
    st.session_state.page = "welcome"
if "welcome_panel_open" not in st.session_state:
    st.session_state.welcome_panel_open = True

# ---- 自动恢复上次保存的实验 ----
if st.session_state.page == "welcome" and not st.session_state.get("_auto_load_checked"):
    st.session_state._auto_load_checked = True
    try:
        from persistence import list_experiments, load_experiment
        exps = list_experiments()
        if exps:
            latest = exps[0]
            load_experiment(latest["id"])
            st.session_state._auto_loaded = latest["name"]
            # 防止触发"未保存修改"弹窗
            st.session_state.pop("_metric_widgets_synced", None)
            st.session_state.pop("metrics_nav_pending", None)
    except Exception:
        pass

WORKFLOW_GROUPS: List[Tuple[str, str, List[Tuple[str, str]]]] = [
    (
        "design",
        "📊 实验设计",
        [
            ("basic", "⚙️ 实验基础配置"),
            ("metrics", "📐 指标配置"),
            ("calc", "🔢 样本量计算"),
            ("split", "🎛️ 分流设置"),
        ],
    ),
    (
        "validate",
        "🧪 实验运行",
        [
            ("aa", "✅ AA测试"),
            ("launch", "🚀 灰度启动"),
            ("sim", "🧪 开启 A/B 实验"),
        ],
    ),
    (
        "analysis",
        "📈 结果分析",
        [
            ("stats", "📊 统计检验"),
            ("export", "📄 报告导出"),
        ],
    ),
]

STEP_TITLES: Dict[str, str] = {
    "basic": "实验基础配置",
    "metrics": "指标配置",
    "calc": "样本量计算",
    "split": "分流设置",
    "aa": "AA 测试",
    "launch": "灰度启动",
    "sim": "开启 A/B 实验",
    "stats": "统计检验",
    "export": "报告导出",
}


def _all_workflow_step_keys() -> List[str]:
    keys: List[str] = []
    for _, _, steps in WORKFLOW_GROUPS:
        keys.extend(k for k, _ in steps)
    return keys


def _workflow_group_id(step_key: str) -> str:
    for gid, _, steps in WORKFLOW_GROUPS:
        if any(k == step_key for k, _ in steps):
            return gid
    return WORKFLOW_GROUPS[0][0]


def _inject_sidebar_nav_css():
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] .sidebar-platform-title {
            text-align: left;
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0.25rem 0 0.35rem 0.15rem;
            letter-spacing: 0.02em;
            color: #31333f;
        }
        section[data-testid="stSidebar"] .sidebar-divider {
            border: none;
            border-top: 1px solid #e5e7eb;
            margin: 0.35rem 0 0.75rem 0;
        }
        section[data-testid="stSidebar"] .workflow-section-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #374151;
            margin: 0.65rem 0 0.2rem 0.35rem;
            line-height: 1.4;
        }
        section[data-testid="stSidebar"] .workflow-section-title:first-of-type {
            margin-top: 0.15rem;
        }
        section[data-testid="stSidebar"] div.sidebar-back-arrow {
            margin: -0.2rem 0 0 0;
            line-height: 1;
        }
        section[data-testid="stSidebar"] div.sidebar-back-arrow div.stButton {
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] div.sidebar-back-arrow div.stButton > button {
            all: unset;
            box-sizing: border-box;
            display: inline-block;
            cursor: pointer;
            font-size: 1.45rem !important;
            line-height: 1 !important;
            padding: 0 !important;
            margin: 0 !important;
            min-height: 0 !important;
            height: auto !important;
            width: auto !important;
            background: none !important;
            border: none !important;
            box-shadow: none !important;
            color: #6b7280 !important;
        }
        section[data-testid="stSidebar"] div.sidebar-back-arrow div.stButton > button:hover {
            color: #2563eb !important;
            background: none !important;
        }
        section[data-testid="stSidebar"] div.sidebar-back-arrow div.stButton > button:focus,
        section[data-testid="stSidebar"] div.sidebar-back-arrow div.stButton > button:active {
            outline: none !important;
            box-shadow: none !important;
            border: none !important;
            background: none !important;
        }
        section[data-testid="stSidebar"] div.workflow-nav-item {
            margin-bottom: -0.5rem;
        }
        section[data-testid="stSidebar"] div.workflow-nav-item div.stButton > button {
            min-height: 2rem !important;
            padding: 0.22rem 0.55rem 0.22rem 1.15rem !important;
            font-size: 0.92rem;
            justify-content: flex-start;
        }
        section[data-testid="stSidebar"] div.stButton > button p {
            text-align: left;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_header():
    _inject_sidebar_nav_css()
    back_col, _ = st.sidebar.columns([1, 5])
    with back_col:
        st.markdown('<div class="sidebar-back-arrow">', unsafe_allow_html=True)
        if st.button("←", key="sidebar_back_home", help="返回首页"):
            st.session_state.page = "welcome"
            st.session_state.welcome_panel_open = True
            st.session_state.pop("declined", None)
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    st.sidebar.markdown(
        '<p class="sidebar-platform-title">A/B 实验平台</p>'
        '<hr class="sidebar-divider" />',
        unsafe_allow_html=True,
    )
    # 实验管理入口
    if st.sidebar.button("📋 实验管理", key="sidebar_exp_mgmt",
                         help="查看、搜索、对比所有已保存的实验"):
        st.session_state.page = "experiments"
        st.rerun()


def assignments_to_csv(rows: List[dict]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()



def _show_auto_load_notification():
    name = st.session_state.pop("_auto_loaded", None)
    if name:
        st.toast(f"📂 已自动加载上次实验：{name}", icon="💾")


def _show_center_toast(message: str, *, duration_ms: int = 3000) -> None:
    """屏幕中央短暂提示，自动消失。"""
    safe = message.replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")
    components.html(
        f"""
        <script>
        (function () {{
            var doc = window.parent.document;
            var existing = doc.getElementById("abtest-center-toast");
            if (existing) {{
                existing.remove();
            }}
            var el = doc.createElement("div");
            el.id = "abtest-center-toast";
            el.textContent = "{safe}";
            el.style.cssText = [
                "position:fixed",
                "top:50%",
                "left:50%",
                "transform:translate(-50%,-50%)",
                "background:rgba(49,51,63,0.94)",
                "color:#fff",
                "padding:18px 32px",
                "border-radius:12px",
                "font-size:16px",
                "line-height:1.5",
                "z-index:999999",
                "box-shadow:0 8px 32px rgba(0,0,0,0.2)",
                "pointer-events:none",
                "text-align:center",
                "max-width:90vw",
                "opacity:1",
                "transition:opacity 0.4s ease",
            ].join(";");
            doc.body.appendChild(el);
            setTimeout(function () {{
                el.style.opacity = "0";
            }}, {max(duration_ms - 400, 0)});
            setTimeout(function () {{
                if (el.parentNode) {{
                    el.parentNode.removeChild(el);
                }}
            }}, {duration_ms});
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def render_welcome():
    # 已确认退出 → 显示退出画面
    if st.session_state.get("_welcome_exited"):
        st.markdown("<div style='height: 30vh'></div>", unsafe_allow_html=True)
        st.markdown(
            "<h2 style='text-align:center;color:#9CA3AF;'>已退出，关闭此页面即可 👋</h2>",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        """
        <style>
        .welcome-title {
            text-align: center;
            font-size: 2.6rem;
            font-weight: 700;
            margin: 0 0 2rem 0;
            letter-spacing: 0.06em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 20vh'></div>", unsafe_allow_html=True)

    _, center, _ = st.columns([1, 1.1, 1])
    with center:
        st.markdown('<h1 class="welcome-title">开启 A/B 实验</h1>', unsafe_allow_html=True)
        # 已保存实验提示
        from persistence import list_experiments
        exps = list_experiments()
        if exps:
            st.caption(f"📂 已保存 **{len(exps)}** 个实验")
        yes_col, no_col = st.columns(2)
        with yes_col:
            if st.button("Yes", type="primary", use_container_width=True):
                st.session_state.page = "app"
                st.session_state.welcome_panel_open = True
                request_workflow_scroll_to_top()
                st.rerun()
        with no_col:
            if st.button("No", use_container_width=True):
                st.session_state._confirm_exit = True
                st.rerun()

        # 确认退出弹窗
        if st.session_state.get("_confirm_exit"):
            st.warning("确定不开启实验吗？")
            cc1, cc2 = st.columns(2)
            with cc1:
                if st.button("确定退出", key="confirm_exit_yes"):
                    st.session_state.pop("_confirm_exit", None)
                    st.session_state._welcome_exited = True
                    st.rerun()
            with cc2:
                if st.button("取消", key="confirm_exit_no"):
                    st.session_state.pop("_confirm_exit", None)
                    st.rerun()



EXPERIMENT_DURATION_HELP = "实验通常需要覆盖一个完整周期（如7天）以消除周期性偏差"


def _parse_experiment_design_from_state() -> Tuple[str, bool, Optional[int], Optional[str]]:
    exp_design = st.session_state.get("exp_design_final", "标准 AB 实验")
    is_multi_arm = exp_design == "多实验组 AB 实验"
    if not is_multi_arm:
        return exp_design, False, 2, None
    raw = st.session_state.get("version_count_num")
    if raw is None:
        return exp_design, True, None, "多实验组请填写版本数（至少 3）。"
    try:
        version_count = int(raw)
    except (TypeError, ValueError):
        return exp_design, True, None, "版本数请输入有效整数。"
    if version_count < 3:
        return exp_design, True, None, "多实验组版本数至少为 3。"
    return exp_design, True, version_count, None


def _n_variants_for_version_naming() -> int:
    _, _, version_count, _ = _parse_experiment_design_from_state()
    return version_count or 2


def render_experiment_basic_config():
    st.caption("配置实验类型与版本命名，后续样本量计算与分流环节将沿用此处设置。")

    st.markdown("##### 实验类型")
    exp_design = st.radio(
        "实验类型",
        ["标准 AB 实验", "多实验组 AB 实验"],
        horizontal=True,
        key="exp_design_final",
        label_visibility="collapsed",
    )
    is_multi_arm = exp_design == "多实验组 AB 实验"
    if is_multi_arm:
        if "version_count_num" not in st.session_state:
            st.session_state.version_count_num = 3
        st.number_input(
            "版本数",
            min_value=3,
            max_value=12,
            step=1,
            key="version_count_num",
            help="多实验组至少 3 个版本。修改后下方「自定义版本名称」框数量会自动更新。",
        )
        _, _, _, design_err = _parse_experiment_design_from_state()
        if design_err:
            st.error(design_err)
    else:
        st.caption("标准 AB 实验固定为 **2** 个版本。")

    n_variants = _n_variants_for_version_naming()
    default_labels = default_variant_labels(n_variants)
    letters = "/".join(
        VARIANT_LETTERS[i] if i < len(VARIANT_LETTERS) else str(i + 1)
        for i in range(n_variants)
    )
    names_hint = "、".join(default_labels)

    st.markdown("##### 版本命名")
    st.caption(
        f"默认以 {letters} 区分各版本（{names_hint}）。"
        "勾选下方「自定义版本名称」后可编辑各版本名称。"
    )

    customize = st.checkbox(
        "自定义版本名称",
        key=f"split_custom_variant_names_{n_variants}",
        help="大多数实验使用默认 A/B/C 命名即可。",
    )
    if customize:
        st.caption("请为每个版本填写唯一名称，建议保留字母前缀（A/B/C）便于区分。")
        cols = st.columns(min(n_variants, 3))
        for i, default in enumerate(default_labels):
            state_key = f"split_variant_name_{n_variants}_{i}"
            if state_key not in st.session_state:
                st.session_state[state_key] = default
            letter = VARIANT_LETTERS[i] if i < len(VARIANT_LETTERS) else str(i + 1)
            with cols[i % len(cols)]:
                st.text_input(
                    f"版本 {letter}",
                    key=state_key,
                    placeholder=default,
                )
        labels_check = _resolve_variant_labels(default_labels, n_variants)
        if len(set(labels_check)) != len(labels_check):
            st.error("版本名称不能重复，请修改为唯一名称。")
    else:
        labels_preview = _resolve_variant_labels(default_labels, n_variants)
        st.caption(f"当前命名：**{' / '.join(labels_preview)}**")

    labels = _resolve_variant_labels(default_labels, n_variants)
    st.markdown("---")
    st.markdown("##### 改动类型（各实验组）")
    st.caption(
        "对照组无改动；每个实验组须选择一种改动类型（用于灰度技术模拟）。"
        " 下拉选择类型，悬停 **?** 可查看定义。"
    )
    with st.expander("改动类型说明文档", expanded=False):
        st.dataframe(
            pd.DataFrame(change_type_reference_rows()),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "请按实际改动选择最匹配的类型，便于灰度风险评估与实验归档检索。"
        )

    treatment_configs: List[Dict[str, Any]] = []
    for i in range(1, n_variants):
        label = labels[i]
        ct_key = f"exp_basic_change_type_{n_variants}_{i}"
        cq_key = f"exp_basic_code_quality_{n_variants}_{i}"

        # 先初始化改动类型,再根据类型设置评分默认值
        if ct_key not in st.session_state:
            st.session_state[ct_key] = CHANGE_TYPES[0]

        current_ct = st.session_state.get(ct_key, CHANGE_TYPES[0])
        score_cfg = get_score_config(current_ct)

        if cq_key not in st.session_state or st.session_state[cq_key] == 0:
            st.session_state[cq_key] = score_cfg["default"]

        with st.expander(version_display_label(label), expanded=(n_variants <= 3)):
            c1, c2 = st.columns(2)
            with c1:
                render_change_type_selector(ct_key=ct_key, label="改动类型")
            with c2:
                st.slider(
                    score_cfg["label"],
                    0,
                    100,
                    key=cq_key,
                    help=f"0=最佳，100=最差。{score_cfg['meaning']}。",
                )
        treatment_configs.append(
            {
                "variant_index": i,
                "change_type": st.session_state[ct_key],
                "code_quality": int(st.session_state[cq_key]),
            }
        )
    st.session_state.experiment_basic_variant_labels = labels
    st.session_state.experiment_basic_treatment_configs = treatment_configs


def _resolve_effective_inference_type(metric_name: str, stored_type: Any) -> str:
    """解析实际生效的推断类型 key；auto 时按指标名推测。"""
    if stored_type and stored_type != AUTO_INFERENCE_SETTING and stored_type in INFERENCE_METHOD_MAP:
        return stored_type
    name = str(metric_name or "")
    if "率" in name:
        return "proportion"
    return "continuous_normal"


def _render_metrics_config_readout() -> None:
    """只读展示已保存的指标配置摘要（北极星 / 核心 / 护栏）。"""
    north = st.session_state.get("north_star")
    core_list = st.session_state.get("core_metrics_list") or []
    guard_list = st.session_state.get("guardrail_metrics_list") or []
    inf_cfg = st.session_state.get("core_metric_inference_config") or {}
    gr_rules = st.session_state.get("guardrail_rules") or {}

    if not north and not core_list and not guard_list:
        return

    st.markdown("##### 当前指标配置（已保存）")

    if north:
        st.markdown(f"**北极星指标**  \n&nbsp;&nbsp;• {north}")

    if core_list:
        st.markdown(f"**核心指标 ({len(core_list)})**")
        for name in core_list:
            cfg = inf_cfg.get(name, {})
            inf_type = _resolve_effective_inference_type(name, cfg.get("inference_type"))
            stored_method = cfg.get("test_method")
            if stored_method and stored_method != AUTO_INFERENCE_SETTING and stored_method in INFERENCE_METHOD_MAP.get(inf_type, {}).get("methods", {}):
                test_m = stored_method
            else:
                test_m = recommend_method(inf_type)
            type_label = INFERENCE_METHOD_MAP.get(inf_type, {}).get("label", inf_type)
            method_label_text = method_label(inf_type, test_m)
            st.markdown(f"&nbsp;&nbsp;• {name} &nbsp;({type_label}，{method_label_text})")

    if guard_list:
        st.markdown(f"**护栏指标 ({len(guard_list)})**")
        for name in guard_list:
            rule = gr_rules.get(name, {})
            st.markdown(f"&nbsp;&nbsp;• {name} &nbsp;({format_acceptable_range(rule)}，{rule.get('bound_type', '双边')})")


def render_sample_calculator():
    st.caption("选择决策指标并填写参数，计算实验所需样本量与周期。")

    if not st.session_state.get("core_metrics_list"):
        st.warning("请先在 **「指标配置」** 环节选择核心指标并保存。")
        return

    render_decision_metric_params()

    core = st.session_state.get("core_metric")
    if not core:
        st.info("请在上方选择决策指标并点击 **「保存决策指标参数」** 后再计算样本量。")
        return

    north = st.session_state.get("north_star")
    guards = st.session_state.get("guardrail_metrics_list", [])

    exp_design, is_multi_arm, version_count, design_err = _parse_experiment_design_from_state()
    st.markdown("##### 实验类型")
    if design_err:
        st.warning(f"请先在 **实验基础配置** 中完成实验类型设置：{design_err}")
    else:
        st.info(
            f"已读取实验基础配置：**{exp_design}**（{version_count} 个版本）"
        )

    st.markdown("##### 统计参数")
    c1, c2 = st.columns(2)
    with c1:
        alpha = st.number_input("显著性水平 α", 0.01, 0.20, 0.05, 0.01, format="%.2f",
                                help="第一类错误概率，通常设为 0.05。")
    with c2:
        power = st.number_input("统计功效 1 − β", 0.50, 0.99, 0.80, 0.01, format="%.2f",
                                help="第二类错误概率的补数，通常设为 0.80。")

    if st.button("计算样本量", type="primary", key="btn_calc_sample_size"):
        exp_design, is_multi_arm, version_count, design_err = (
            _parse_experiment_design_from_state()
        )
        if design_err:
            st.session_state.pop("sample_result", None)
            st.error(f"实验类型配置不完整：{design_err} 请返回 **实验基础配置** 修改。")
        elif core["type"] == "比例类":
            p = core["baseline_pct"] / 100.0
            mde = core["mde_pp"] / 100.0
            n = calc_sample_size_proportion(p, mde, alpha, power)
            metric_type = "比例类指标"
        else:
            n = calc_sample_size_mean(core["std"], core["mde_abs"], alpha, power)
            metric_type = "均值类指标"

        if n is None:
            st.session_state.pop("sample_result", None)
            st.error("参数无效，无法计算样本量。")
        else:
            st.session_state.sample_result = {
                "n": n,
                "alpha": alpha,
                "power": power,
                "metric_type": metric_type,
                "exp_design": exp_design,
                "version_count": version_count,
                "core_metric_name": core["name"],
                "north_star": north,
                "guardrails": guards,
                "total_sample": calc_total_sample(n, version_count) if version_count else None,
            }

    result = st.session_state.get("sample_result")
    if result:
        n = result["n"]
        version_count = result.get("version_count")
        if result.get("exp_design") == "标准 AB 实验":
            version_count = version_count or 2
        total_sample = calc_total_sample(n, version_count) if version_count else None

        st.markdown("##### 样本量结果")
        st.markdown(
            '<div style="display:flex;gap:1rem;flex-wrap:wrap;">'
            f'<div style="flex:1;min-width:160px;background:#F0F9FF;border:1px solid #BAE6FD;'
            f'border-radius:8px;padding:1rem 1.2rem;">'
            f'<span style="font-size:0.78rem;color:#64748B;">每组样本量</span><br>'
            f'<span style="font-size:1.8rem;font-weight:700;color:#0369A1;">{n:,}</span>'
            f'</div>'
            f'<div style="flex:1;min-width:160px;background:#F0FDF4;border:1px solid #BBF7D0;'
            f'border-radius:8px;padding:1rem 1.2rem;">'
            f'<span style="font-size:0.78rem;color:#64748B;">总样本量</span><br>'
            f'<span style="font-size:1.8rem;font-weight:700;color:#15803D;">{total_sample:,}</span>'
            f'</div>'
            f'<div style="flex:1;min-width:160px;background:#F8FAFC;border:1px solid #E2E8F0;'
            f'border-radius:8px;padding:1rem 1.2rem;">'
            f'<span style="font-size:0.78rem;color:#64748B;">核心指标</span><br>'
            f'<span style="font-size:1.1rem;font-weight:600;color:#334155;">{result.get("core_metric_name", "—")}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("##### 实验周期预估")
        with st.container(border=True):
            traffic_source = st.radio(
                "日均流量来源",
                ["手动输入预估流量", "上传历史 CSV 自动计算"],
                horizontal=True,
                key="daily_traffic_source",
            )

            daily_traffic: Optional[float] = None

            # 从缓存恢复上次的值
            saved = dict(st.session_state.get("sample_result") or {})
            saved_pct = int(saved.get("traffic_pct", 40))
            saved_daily = saved.get("daily_traffic")

            traffic_pct = st.slider(
                "实验总流量占比（实验组 + 对照组）",
                1, 100, saved_pct, 5,
                format="%d%%",
                key="traffic_pct_slider",
                help="例如对照组 20%、实验组 20%，总占比为 40%。",
            )

            if traffic_source == "手动输入预估流量":
                daily_traffic = st.number_input(
                    "预估平均每天流量（人/次）",
                    min_value=1,
                    value=int(saved_daily) if saved_daily else 10000,
                    step=1000,
                    key="daily_traffic_input",
                )
                if daily_traffic:
                    sr = st.session_state.get("sample_result") or {}
                    if sr:
                        sr["daily_traffic"] = daily_traffic
                        st.session_state.sample_result = sr
            else:
                st.caption("上传历史数据（含日期和访问量），自动计算日均流量。")
                traffic_csv = st.file_uploader(
                    "上传流量 CSV",
                    type=["csv"],
                    key="traffic_history_csv",
                    label_visibility="collapsed",
                )
                if traffic_csv is not None:
                    try:
                        hist_df = pd.read_csv(traffic_csv)
                        hist_stats = analyze_traffic_history_csv(hist_df)
                        st.session_state.traffic_history_stats = hist_stats
                        daily_traffic = hist_stats["mean_daily"]

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("统计天数", f"{hist_stats['n_days']} 天")
                        c2.metric("日均流量", f"{hist_stats['mean_daily']:,.0f}")
                        c3.metric(
                            "波动范围",
                            f"{hist_stats['min_daily']:,.0f} ~ {hist_stats['max_daily']:,.0f}",
                        )
                        c4.metric("标准差", f"{hist_stats['std_daily']:,.1f}")

                        st.caption(
                            f"识别列：**{hist_stats['date_col']}**（日期）· "
                            f"**{hist_stats['visit_col']}**（访问量）· "
                            f"变异系数 **{hist_stats['cv_pct']:.1f}%** · "
                            f"实验周期将按日均 **{hist_stats['mean_daily']:,.0f}** 计算"
                        )

                        daily_series = hist_stats["daily_series"]
                        plot_style.configure_matplotlib_cjk()
                        fig, ax = plt.subplots(figsize=(8, 3))
                        ax.plot(
                            range(len(daily_series)),
                            daily_series.values,
                            color="#4C78A8",
                            linewidth=1.5,
                        )
                        ax.axhline(
                            hist_stats["mean_daily"],
                            color="#F58518",
                            linestyle="--",
                            linewidth=1,
                            label="日均",
                        )
                        ax.fill_between(
                            range(len(daily_series)),
                            hist_stats["mean_daily"] - hist_stats["std_daily"],
                            hist_stats["mean_daily"] + hist_stats["std_daily"],
                            alpha=0.15,
                            color="#F58518",
                            label="±1 标准差",
                        )
                        ax.set_xlabel("历史天数序号")
                        ax.set_ylabel("访问量")
                        ax.set_title("历史日访问量及波动")
                        ax.legend(loc="upper right", fontsize=8)
                        ax.grid(True, alpha=0.3)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"解析 CSV 失败：{e}")
                else:
                    st.caption("请上传 CSV 后再计算实验周期。")

        # 缓存上次结果
        prev = st.session_state.get("sample_result") or {}

        if st.button("计算实验周期", type="secondary", key="btn_calc_duration"):
            if total_sample is None:
                st.warning("多实验组请填写版本数后重新计算样本量。")
            elif daily_traffic is None or daily_traffic <= 0:
                if traffic_source == "手动输入预估流量":
                    st.warning("请填写有效的预估平均每天流量。")
                else:
                    st.warning("请先上传历史流量 CSV，并确保数据可解析。")
            else:
                # 考虑流量占比
                effective_daily = daily_traffic * traffic_pct / 100.0
                experiment_days, raw_days = calc_experiment_duration(
                    total_sample, effective_daily
                )
                sample = dict(st.session_state.get("sample_result") or {})
                sample["experiment_days"] = experiment_days
                sample["raw_experiment_days"] = raw_days
                sample["daily_traffic"] = daily_traffic
                sample["traffic_pct"] = traffic_pct
                sample["total_sample"] = total_sample
                st.session_state.sample_result = sample
                ceil_raw = math.ceil(raw_days)

                st.caption(
                    f"{total_sample:,} ÷（{daily_traffic:,.0f} × {traffic_pct}%）"
                    f" = {raw_days:.1f} 天 → max({ceil_raw}, 7) = **{experiment_days} 天**"
                )

                st.markdown(
                    f'<span style="font-size:0.85rem;color:#64748B;">📅 建议实验周期 </span>'
                    f'<span style="font-size:1.6rem;font-weight:700;color:#0369A1;">{experiment_days} 天</span>',
                    unsafe_allow_html=True,
                )
                if ceil_raw > 7:
                    st.info(
                        f"按流量折算约 **{ceil_raw}** 天，建议实验周期 **{experiment_days} 天**。"
                    )
                else:
                    st.info(
                        f"按流量折算仅约 **{ceil_raw}** 天，已按最短 **7 天** 建议。"
                        f" {EXPERIMENT_DURATION_HELP}"
                    )
        elif prev.get("experiment_days"):
            # 参数未变，直接显示缓存结果
            raw_days = prev.get("raw_experiment_days", prev["experiment_days"])
            experiment_days = prev["experiment_days"]
            ceil_raw = math.ceil(raw_days)
            st.caption(
                f"{prev.get('total_sample', '—'):,} ÷（{prev['daily_traffic']:,.0f} × {prev['traffic_pct']}%）"
                f" = {raw_days:.1f} 天 → max({ceil_raw}, 7) = **{experiment_days} 天**"
            )
            st.markdown(
                f'<span style="font-size:0.85rem;color:#64748B;">📅 建议实验周期 </span>'
                f'<span style="font-size:1.6rem;font-weight:700;color:#0369A1;">{experiment_days} 天</span>',
                unsafe_allow_html=True,
            )


def _unit_column_name(experiment_unit: str) -> str:
    return experiment_unit


def _required_total_sample(
    sample_result: Optional[Dict],
    version_count: int,
) -> Optional[int]:
    """从样本量计算结果得到所需总样本量；无样本量结果时返回 None。"""
    if not sample_result or sample_result.get("n") is None:
        return None
    n_per_group = int(sample_result["n"])
    vc = version_count
    if sample_result.get("exp_design") == "标准 AB 实验":
        vc = 2
    return calc_total_sample(n_per_group, vc)


def _strata_from_csv_df(
    df: pd.DataFrame,
    dimension_labels: List[str],
) -> Optional[np.ndarray]:
    """从 stratum 列或所选维度列构建分层标签。"""
    if "stratum" in df.columns:
        return df["stratum"].astype(str).values
    presets = [stratum_preset_by_label(label) for label in dimension_labels]
    for preset in presets:
        if preset["col"] not in df.columns:
            return None
    if len(presets) == 1:
        return df[presets[0]["col"]].astype(str).values
    combined: List[str] = []
    for _, row in df.iterrows():
        combined.append(
            combine_stratum_parts([str(row[preset["col"]]) for preset in presets])
        )
    return np.array(combined)


def _resolve_variant_labels(default_labels: List[str], n_variants: int) -> List[str]:
    if not st.session_state.get(f"split_custom_variant_names_{n_variants}", False):
        return list(default_labels)
    names: List[str] = []
    for i, default in enumerate(default_labels):
        state_key = f"split_variant_name_{n_variants}_{i}"
        val = st.session_state.get(state_key, default)
        names.append((str(val) if val is not None else "").strip() or default)
    return names


def _effective_split_ratios(n_variants: int, auto_ratios: List[float]) -> List[float]:
    if not st.session_state.get("split_use_manual_ratios", False):
        return auto_ratios
    ratios: List[float] = []
    for i in range(n_variants):
        state_key = f"split_ratio_pct_{n_variants}_{i}"
        ratios.append(float(st.session_state.get(state_key, auto_ratios[i])))
    return ratios


def _render_split_overview(
    labels: List[str],
    n_variants: int,
    ratios: List[float],
) -> None:
    st.markdown("**分流概览（当前配置）**")
    if st.session_state.get("split_use_manual_ratios", False):
        total = sum(ratios)
        st.caption(f"当前手动配置分流比例，合计 **{total:.1f}%**。")
    else:
        st.caption(
            f"已根据 **{n_variants}** 个版本（对照组 + 实验组）自动均分，合计 **100%**。"
        )
    cols = st.columns(min(n_variants, 4))
    for i, label in enumerate(labels):
        with cols[i % len(cols)]:
            st.markdown(
                version_metric_html(label, f"{ratios[i]:.0f}%"),
                unsafe_allow_html=True,
            )


def _render_split_basic_config() -> Tuple[str, str, str]:
    st.markdown("**分流基础配置（必填）**")

    unit_labels = [label for _, label in EXPERIMENT_UNITS]
    unit_keys = [key for key, _ in EXPERIMENT_UNITS]
    # 兜底：旧 session 可能存了 key 值而非 label，先修正
    old = st.session_state.get("split_experiment_unit", "")
    if old not in unit_labels:
        st.session_state.split_experiment_unit = unit_labels[0]
    unit_choice = st.radio(
        "实验单位",
        unit_labels,
        horizontal=True,
        help="哈希键基于该 ID 计算，同一单位 ID 始终进入同一版本。",
        key="split_experiment_unit",
    )
    experiment_unit = unit_keys[unit_labels.index(unit_choice)]

    hash_algorithm = st.selectbox(
        "哈希算法",
        HASH_ALGORITHMS,
        index=0,
        help="MurmurHash 需安装 mmh3（见 requirements.txt）。",
        key="split_hash_algorithm",
    )
    st.caption(
        "**MD5**：加密哈希，非常稳定、输出均匀，但计算速度慢，"
        "主要用于安全场景（如校验文件完整性）。  \n"
        "**MurmurHash**：非加密哈希，专为快速、均匀分布设计，"
        "是 A/B 测试和大数据分流的首选。"
    )

    experiment_salt = st.text_input(
        "实验盐值",
        value="ab_exp_001",
        help="参与哈希的实验标识；更换盐值会改变分流结果，同一盐值下结果可复现。",
        key="split_experiment_salt",
    )

    return experiment_unit, hash_algorithm, experiment_salt


def _render_manual_ratio_inputs(
    labels: List[str],
    n_variants: int,
    auto_ratios: List[float],
) -> Optional[List[float]]:
    st.caption("请为各版本填写流量占比，**合计须为 100%**（并非所有实验都需 50/50）。")
    fine_step = st.checkbox(
        "精细调节（0.1% 步长）",
        value=False,
        key="split_ratio_fine_step",
        help="默认 ± 按钮按 1% 调整；勾选后改为 0.1%，也可直接键入带小数的比例。",
    )
    ratio_step = 0.1 if fine_step else 1.0
    st.caption(
        f"± 按钮步长 **{ratio_step:g}%** · 亦可直接在输入框键入（如 33.3）"
    )
    cols = st.columns(min(n_variants, 4))
    ratios: List[float] = []
    for i, label in enumerate(labels):
        state_key = f"split_ratio_pct_{n_variants}_{i}"
        if state_key not in st.session_state:
            st.session_state[state_key] = auto_ratios[i]
        with cols[i % len(cols)]:
            ratios.append(
                float(
                    st.number_input(
                        f"{version_display_label(label)} (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=ratio_step,
                        format="%.1f",
                        key=state_key,
                    )
                )
            )

    total = sum(ratios)
    st.caption(f"当前合计：**{total:.1f}%**")
    if any(r <= 0 for r in ratios):
        st.error("每个版本比例须大于 **0%**。")
        return None
    if abs(total - 100.0) > 0.01:
        st.error(f"当前合计 **{total:.1f}%**，请调整为 **100%**。")
        return None
    return ratios


def render_advanced_split_panel(
    default_labels: List[str],
    n_variants: int,
) -> Tuple[List[str], Optional[List[float]], bool, List[str], bool]:
    """高级实验配置：分流比例、分层分流。"""
    auto_ratios = default_ratios(n_variants)

    manual_ratios: Optional[List[float]] = None
    use_stratified = False
    stratum_dimensions: List[str] = []
    strata_config_valid = True

    with st.expander("实验配置（高级）"):
        use_manual = st.checkbox(
            "手动调整分流比例",
            key="split_use_manual_ratios",
            help="默认自动均分；勾选后可设置非均分比例（如对照组 30%、实验组 70%）。",
        )
        if use_manual:
            labels_for_ratio = _resolve_variant_labels(default_labels, n_variants)
            manual_ratios = _render_manual_ratio_inputs(
                labels_for_ratio, n_variants, auto_ratios
            )

        use_stratified, stratum_dimensions, strata_config_valid = (
            render_stratified_split_config()
        )

    labels = _resolve_variant_labels(default_labels, n_variants)
    if st.session_state.get(f"split_custom_variant_names_{n_variants}", False):
        if len(set(labels)) != len(labels):
            return labels, None, use_stratified, stratum_dimensions, strata_config_valid

    if st.session_state.get("split_use_manual_ratios", False):
        return labels, manual_ratios, use_stratified, stratum_dimensions, strata_config_valid

    return labels, auto_ratios, use_stratified, stratum_dimensions, strata_config_valid


def render_traffic_splitting():
    sample_result = st.session_state.get("sample_result")
    exp_design, _, version_count, design_err = _parse_experiment_design_from_state()

    if design_err:
        st.error(f"请先在 **实验基础配置** 中完成设置：{design_err}")
        return

    if sample_result:
        base = f"已读取实验设计：**{exp_design}**（{version_count} 个版本）"
        if sample_result.get("n"):
            st.info(f"{base} · 样本量已计算（每组 {sample_result['n']:,}）")
        else:
            st.info(base)
            st.warning("建议先在「样本量计算」中完成样本量计算。")
    else:
        st.warning("建议先在「样本量计算」中完成样本量计算。")
        st.info(f"已读取实验基础配置：**{exp_design}**（{version_count} 个版本）")

    is_multi_arm = exp_design == "多实验组 AB 实验"
    if is_multi_arm and not version_count:
        st.error("多实验组请先在 **实验基础配置** 中填写版本数。")
        return

    n_variants = version_count or 2
    required_total = _required_total_sample(sample_result, n_variants)
    default_labels = default_variant_labels(n_variants)

    st.markdown("##### 分流配置")
    labels = _resolve_variant_labels(default_labels, n_variants)
    st.info(f"版本命名：**{' / '.join(labels)}**（在 **实验基础配置** 中设置）")
    experiment_unit, hash_algorithm, experiment_salt = _render_split_basic_config()

    auto_ratios = default_ratios(n_variants)
    overview_ratios = _effective_split_ratios(n_variants, auto_ratios)
    _render_split_overview(labels, n_variants, overview_ratios)

    (
        labels,
        split_ratios,
        use_stratified,
        stratum_dimensions,
        strata_config_valid,
    ) = render_advanced_split_panel(default_labels, n_variants)
    ratios_valid = split_ratios is not None

    if use_stratified:
        st.caption(
            f"策略：**哈希分层分流** · 算法 **{hash_algorithm}** · "
            f"键 = `{experiment_unit}` + 分层 + 盐值，按设定比例落入各版本。"
        )
    else:
        st.caption(
            f"策略：**哈希分流** · 算法 **{hash_algorithm}** · "
            f"键 = `{experiment_unit}` + 盐值，按设定比例分配。"
        )

    st.warning(
        "生产分流须 **hash(实验单位 ID + 盐值) → 桶号 → 版本**，同一用户始终同组。"
        "禁止按请求到达顺序轮询、禁止每请求 `random()`，否则 AA 会出现假性的「随机分流不均」。"
    )

    with st.container(border=True):
        st.markdown("**用户数据**")
        data_source = st.radio(
            "数据来源",
            ["手动输入用户数", "上传 CSV"],
            horizontal=True,
            key="split_data_source",
            label_visibility="collapsed",
        )

        user_ids: np.ndarray
        strata: Optional[np.ndarray] = None
        user_count_sufficient = True

        if data_source == "手动输入用户数":
            if required_total is not None:
                if "split_n_users" not in st.session_state:
                    st.session_state.split_n_users = required_total
                st.caption(
                    f"待分流用户数须 **≥ {required_total:,}**（与样本量计算器「总样本量」一致）。"
                    f"建议直接填写 **{required_total:,}** 或更大。"
                )
            else:
                st.caption("请填写参与哈希分流的用户总数。")

            col_n, col_seed = st.columns(2)
            with col_n:
                n_users = st.number_input(
                    "待分流用户数",
                    min_value=0,
                    max_value=1_000_000,
                    step=1,
                    key="split_n_users",
                )
            with col_seed:
                st.number_input(
                    "随机种子",
                    min_value=0,
                    max_value=999_999,
                    value=42,
                    step=1,
                    key="split_seed",
                    help="用于模拟分层数据等随机过程；哈希分流本身由盐值决定，可复现。",
                )
            if required_total is not None and int(n_users) < required_total:
                shortage = required_total - int(n_users)
                st.error(
                    f"当前 **{int(n_users):,}** 人，不足要求的 **{required_total:,}** 人。"
                    f"请将待分流用户数调整为 **≥ {required_total:,}**"
                    f"（还需至少 **{shortage:,}** 人），或返回样本量计算器降低样本量要求。"
                )
                user_count_sufficient = False
            user_ids = np.array([f"user_{i+1}" for i in range(int(n_users))])
            if use_stratified:
                if not strata_config_valid or not stratum_dimensions:
                    st.warning("请先在上方配置有效的分层维度。")
                    return
                rng = np.random.default_rng(int(st.session_state.get("split_seed", 42)))
                strata = simulate_strata(len(user_ids), stratum_dimensions, rng)
        else:
            unit_col = _unit_column_name(experiment_unit)
            csv_hint = f"上传 CSV（需含 **{unit_col}** 列"
            if use_stratified:
                dim_cols = [stratum_preset_by_label(d)["col"] for d in stratum_dimensions]
                csv_hint += f"、**stratum** 或维度列（{' / '.join(dim_cols)}）"
            csv_hint += "）"
            uploaded = st.file_uploader(
                csv_hint,
                type=["csv"],
                key="split_csv_upload",
            )
            if uploaded is None:
                st.caption("请上传 CSV 后再执行分流。")
                return
            df = pd.read_csv(uploaded)
            if unit_col not in df.columns:
                st.error(f"CSV 必须包含实验单位列 **{unit_col}**。")
                return
            user_ids = df[unit_col].astype(str).values
            if use_stratified:
                if not strata_config_valid or not stratum_dimensions:
                    st.warning("请先在上方配置有效的分层维度。")
                    return
                strata = _strata_from_csv_df(df, stratum_dimensions)
                if strata is None:
                    dim_cols = [
                        stratum_preset_by_label(d)["col"] for d in stratum_dimensions
                    ]
                    st.error(
                        "启用分层分流时，CSV 需包含 **stratum** 列"
                        f"或所选维度列：**{' / '.join(dim_cols)}**。"
                    )
                    return

    if st.button("执行随机分流", type="primary", key="btn_run_split"):
        if not ratios_valid or split_ratios is None:
            st.error("请先修正分流比例，确保各版本合计为 100%。")
            return
        if not experiment_salt.strip():
            st.error("请填写实验盐值。")
            return
        if required_total is not None and len(user_ids) < required_total:
            shortage = required_total - len(user_ids)
            st.error(
                f"当前 **{len(user_ids):,}** 人，不足要求的 **{required_total:,}** 人。"
                f"请调整为 **≥ {required_total:,}**（还需至少 **{shortage:,}** 人）。"
            )
            return
        salt = experiment_salt.strip()
        if use_stratified:
            if strata is None:
                st.error("缺少分层信息。")
                return
            variant_idx = hash_assign(
                user_ids,
                n_variants,
                salt,
                ratios=split_ratios,
                algorithm=hash_algorithm,
                experiment_unit=experiment_unit,
                strata=strata,
            )
        else:
            variant_idx = hash_assign(
                user_ids,
                n_variants,
                salt,
                ratios=split_ratios,
                algorithm=hash_algorithm,
                experiment_unit=experiment_unit,
            )

        assigned_labels = [labels[i] for i in variant_idx]
        rows = []
        for i, uid in enumerate(user_ids):
            row = {
                "unit_id": uid,
                "experiment_unit": experiment_unit,
                "version": assigned_labels[i],
            }
            if strata is not None:
                row["stratum"] = strata[i]
            rows.append(row)

        split_seed = int(st.session_state.get("split_seed", 42))
        split_data_source = st.session_state.get("split_data_source", "手动输入用户数")
        st.session_state.split_result = split_result_payload(
            rows,
            exp_design=exp_design,
            labels=labels,
            ratios=split_ratios,
            algorithm=hash_algorithm,
            experiment_unit=experiment_unit,
            is_stratified=use_stratified,
            seed=split_seed,
            data_source=split_data_source,
            stratum_dimensions=stratum_dimensions if use_stratified else None,
        )
        st.session_state.formal_split_result = st.session_state.split_result
        st.rerun()

    split_result = get_formal_split_result() or st.session_state.get("split_result")
    can_show_split = (
        split_result
        and user_count_sufficient
        and (
            required_total is None
            or len(split_result.get("rows", [])) >= required_total
        )
    )
    if can_show_split:
        rows = split_result.get("rows", [])
        if not rows:
            st.warning("分流结果为空，请先执行随机分流。")
            return
        df_out = pd.DataFrame(rows)

        st.markdown("##### 分流结果")
        ratios_cfg = split_result.get("ratios", [])
        ratio_text = " / ".join(
            f"{version_display_label(lb)} {r:.0f}%"
            for lb, r in zip(split_result.get("labels", []), ratios_cfg)
        )
        st.success(
            f"**{split_result['exp_design']}** · {split_result['method']} · "
            f"共 {len(rows):,} 个 {split_result.get('experiment_unit', 'user_id')}"
        )
        st.caption(
            f"哈希：**{split_result.get('algorithm', 'MD5')}** · 预设比例：{ratio_text}"
        )

        preview = df_out.head(100).copy()
        if "version" in preview.columns:

            def _style_version(val: str) -> str:
                v = version_visual(str(val))
                return (
                    f"background-color: {v['bg']}; color: {v['color']}; "
                    f"font-weight: 600; border-left: 3px solid {v['border']};"
                )

            styled_preview = preview.style.map(_style_version, subset=["version"])
            st.dataframe(styled_preview, use_container_width=True)
        else:
            st.dataframe(preview, use_container_width=True)
        if len(rows) > 100:
            st.caption(f"仅展示前 100 行，共 {len(rows):,} 行。")

        st.markdown("##### 各版本人数 vs 预设比例")
        if "version" not in df_out.columns:
            st.warning("分流结果数据异常，请重新执行随机分流。")
        else:
            counts = df_out["version"].value_counts().reindex(split_result["labels"], fill_value=0)
            total_n = len(df_out)
            ccols = st.columns(len(counts))
            for col, (name, cnt) in zip(ccols, counts.items()):
                actual_pct = cnt / total_n * 100 if total_n else 0
                target = 0.0
                if name in split_result.get("labels", []):
                    idx = split_result["labels"].index(name)
                    if idx < len(ratios_cfg):
                        target = ratios_cfg[idx]
                col.markdown(
                    version_metric_html(
                        name,
                        f"{int(cnt):,}",
                        f"实际 {actual_pct:.1f}% / 预设 {target:.0f}%",
                    ),
                    unsafe_allow_html=True,
                )

            if "stratum" in df_out.columns:
                st.markdown("##### 分层 × 版本 交叉表")
                cross = pd.crosstab(df_out["stratum"], df_out["version"])
                st.dataframe(cross, use_container_width=True)

            fig, ax = plt.subplots(figsize=(8, 4))
            bar_colors = [version_visual(str(name))["bar"] for name in counts.index]
            counts.plot(kind="bar", ax=ax, color=bar_colors, edgecolor="white")
            ax.set_xlabel("版本")
            ax.set_ylabel("用户数")
            ax.set_title("分流后各版本样本量")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if len(rows) > 0:
            st.download_button(
                "下载分流结果 CSV",
                data=assignments_to_csv(rows).encode("utf-8-sig"),
                file_name="ab_split_assignments.csv",
                mime="text/csv",
                key="download_split_csv",
            )


def render_simulation():
    if st.session_state.get("gray_validation_passed") and not st.session_state.get(
        "ab_transition_mode"
    ):
        from ab_transition import render_ab_transition_choice

        render_ab_transition_choice()
        return

    ab_exp = st.session_state.get("ab_experiment")
    if not ab_exp and st.session_state.get("ab_transition_mode"):
        from ab_transition import apply_ab_transition

        ab_exp = apply_ab_transition(
            st.session_state.ab_transition_mode,
            st.session_state.get("sample_result"),
        )
        st.session_state.ab_experiment = ab_exp

    if ab_exp:
        render_ab_experiment_simulation(ab_exp)
        return

    st.info("请先完成 **灰度启动** 并通过验证，选择 A/B 衔接方式后再 **开启 A/B 实验**。")


def _next_workflow_step(step_key: str) -> Optional[str]:
    keys = _all_workflow_step_keys()
    try:
        idx = keys.index(step_key)
    except ValueError:
        return None
    if idx + 1 < len(keys):
        return keys[idx + 1]
    return None


def _workflow_step_ready(step_key: str) -> Tuple[bool, str]:
    """当前步骤是否已完成，可进入下一步。"""
    if step_key == "basic":
        _, is_multi_arm, _, design_err = _parse_experiment_design_from_state()
        if is_multi_arm and design_err:
            return False, design_err
        n = _n_variants_for_version_naming()
        if st.session_state.get(f"split_custom_variant_names_{n}", False):
            defaults = default_variant_labels(n)
            labels = _resolve_variant_labels(defaults, n)
            if len(set(labels)) != len(labels):
                return False, "版本名称不能重复，请修改后再继续。"
        return True, ""

    if step_key == "metrics":
        ready, msg = get_metrics_step_status()
        if not ready:
            return False, msg
        from metric_config import metrics_config_has_unsaved_changes

        if metrics_config_has_unsaved_changes():
            return False, "您有未保存的修改，请先点击「保存指标配置」。"
        return True, ""

    if step_key == "calc":
        if not st.session_state.get("metrics_configured"):
            return False, "请先在「指标配置」中保存指标。"
        if not st.session_state.get("core_metrics_list"):
            return False, "请先在「指标配置」中选择至少 1 个核心指标。"
        if not st.session_state.get("core_metric"):
            return False, "请填写决策指标参数并点击「保存决策指标参数」。"
        sample = st.session_state.get("sample_result") or {}
        if not sample.get("n"):
            return False, "请填写统计参数并点击「计算样本量」。"
        return True, ""

    if step_key == "split":
        if not (st.session_state.get("sample_result") or {}).get("n"):
            return False, "请先在「样本量计算」中完成样本量计算。"
        split = get_formal_split_result()
        if not split.get("rows"):
            return False, "请配置分流参数并点击「执行随机分流」。"
        return True, ""

    if step_key == "aa":
        if not get_formal_split_result().get("rows"):
            return False, "请先在「分流设置」中执行随机分流。"
        report = st.session_state.get("aa_report")
        if not report:
            return False, "请先运行 AA 测试。"
        if not report.get("overall_pass"):
            return False, (
                "AA 测试未通过（样本量或核心指标存在显著差异），"
                "请排查分流配置后重新运行。"
            )
        if report.get("covariate_enabled") and not report.get(
            "covariate_balance_pass", True
        ):
            return False, (
                "协变量在组间分布不均衡，请检查分流单位或启用分层分流后重新验证。"
            )
        return True, ""

    if step_key == "launch":
        if not st.session_state.get("aa_report", {}).get("overall_pass"):
            return False, "请先在「AA 测试」中通过验证。"
        if st.session_state.get("ab_experiment"):
            return True, ""
        if st.session_state.get("experiment_launched"):
            if st.session_state.get("gray_validation_passed") and not st.session_state.get(
                "ab_transition_mode"
            ):
                return False, "请前往「开启 A/B 实验」选择后续实验方式。"
            return False, "请完成灰度验证。"
        return False, "请先完成灰度启动（制定放量计划 → 监控 → 确认启动）。"

    if step_key == "sim":
        if st.session_state.get("gray_validation_passed") and not st.session_state.get(
            "ab_transition_mode"
        ):
            return False, "请选择后续实验方式并确认。"
        if not st.session_state.get("ab_experiment"):
            return False, "请先在「灰度启动」中完成验证，再在本页选择实验方式。"
        if st.session_state.get("ab_experiment_status") != "completed":
            return False, "请先完成数据配置、推进至实验周期，并点击「结束实验开始决策」。"
        if not st.session_state.get("ab_analysis_completed"):
            return False, "请生成或上传实验数据，推进实验天数并完成累计分析。"
        return True, ""

    if step_key == "stats":
        if not st.session_state.get("ab_analysis_result"):
            return False, "请先在「开启 A/B 实验」中完成实验、推进样本并完成累计分析。"
        return True, ""

    if step_key == "export":
        if not st.session_state.get("ab_analysis_result"):
            return False, "请先在「统计检验」中查看分析结果，再导出报告。"
        return True, ""

    return False, "请先完成当前步骤。"


def render_workflow_next_step(current_step: str):
    """页面底部：进入下一步（未完成时禁用）。"""
    next_step = _next_workflow_step(current_step)
    st.markdown("---")
    if not next_step:
        st.success("已到达最后一步，可在本页汇总并导出各环节产出。")
        return

    ready, reason = _workflow_step_ready(current_step)
    next_title = STEP_TITLES.get(next_step, next_step)

    if ready:
        if st.button(
            f"进入下一步：{next_title} →",
            type="primary",
            use_container_width=True,
            key=f"workflow_next_{current_step}",
        ):
            if request_metrics_safe_navigation(
                next_step, group_id=_workflow_group_id(next_step)
            ):
                go_to_workflow_step(next_step, group_id=_workflow_group_id(next_step))
    else:
        st.button(
            f"进入下一步：{next_title} →",
            type="primary",
            use_container_width=True,
            disabled=True,
            key=f"workflow_next_{current_step}_disabled",
        )
        st.warning(reason)


def _workflow_page_title(step_key: str) -> str:
    return STEP_TITLES.get(step_key, step_key)


def render_report_export():
    has_any = False

    if render_experiment_report_sections():
        has_any = True
    elif st.session_state.get("ab_experiment"):
        st.info(
            "完成 **开启 A/B 实验** 并在 **统计检验** 中确认结果后，"
            "本页将汇总北极星趋势、护栏与 **最终决策**。"
        )

    history = st.session_state.get("final_decision_history") or []
    if history:
        has_any = True
        st.markdown("##### 决策记录")
        for item in reversed(history[-5:]):
            st.caption(
                f"- **{item.get('label', '—')}** · {item.get('confirmed_at', '—')}"
            )

    if st.session_state.get("ab_analysis_result"):
        st.markdown("---")
        st.markdown("##### 📥 导出分析结果")

        blocked = st.session_state.get("_data_quality_blocked", False)
        if blocked:
            st.error(
                "🚫 数据质量存在红灯阻断项，结论可能不可靠。"
                " 请先在 **统计检验** 页查看数据质量报告并修复问题。"
            )
        else:
            export_json = json.dumps(
                {"analysis": st.session_state.ab_analysis_result,
                 "core_metrics": st.session_state.get("ab_core_metrics_analyses", []),
                 "guardrails": st.session_state.get("ab_guardrail_display_rows", []),
                 "decision": st.session_state.get("final_decision_history", [])},
                ensure_ascii=False, default=str, indent=2,
            )
            st.download_button(
                "下载分析结果 (JSON)",
                data=export_json,
                file_name=f"ab_analysis_{datetime.date.today().isoformat()}.json",
                mime="application/json",
                use_container_width=True,
            )
        has_any = True

    if not has_any:
        st.info("暂无可展示内容。请先在 **开启 A/B 实验** 中完成分析，并在 **统计检验** 中查看结果。")


def render_statistical_analysis():
    if not render_statistical_analysis_page():
        return
    st.caption("确认统计结论后，可进入 **报告导出** 汇总业务决策与实验记录。")


def render_workflow_sidebar() -> str:
    """左侧：分组标题 + 子流程（仅子项可点击）。"""
    valid_keys = _all_workflow_step_keys()
    if st.session_state.get("workflow_step") not in valid_keys:
        st.session_state.workflow_step = valid_keys[0]

    current_step = st.session_state.workflow_step

    for gid, group_title, steps in WORKFLOW_GROUPS:
        st.sidebar.markdown(
            f'<p class="workflow-section-title">{group_title}</p>',
            unsafe_allow_html=True,
        )
        for key, nav_label in steps:
            is_current = key == current_step
            st.sidebar.markdown('<div class="workflow-nav-item">', unsafe_allow_html=True)
            if st.sidebar.button(
                nav_label,
                key=f"workflow_nav_{key}",
                use_container_width=True,
                type="primary" if is_current else "secondary",
            ):
                if not is_current:
                    if request_metrics_safe_navigation(key, group_id=gid):
                        go_to_workflow_step(key, group_id=gid)
            st.sidebar.markdown("</div>", unsafe_allow_html=True)

    st.session_state.workflow_group = _workflow_group_id(current_step)
    st.sidebar.markdown("---")
    _render_persistence_sidebar()
    return current_step


def _render_persistence_sidebar():
    """侧边栏：实验存档（保存/加载）。"""
    from persistence import delete_experiment, list_experiments, load_experiment, save_experiment

    has_saved = bool(list_experiments())
    with st.sidebar.expander("💾 实验存档", expanded=not has_saved):
        name = st.text_input("实验名称", key="persist_exp_name", placeholder="输入名称后保存")
        desc = st.text_input("备注（可选）", key="persist_exp_desc", placeholder="例如：推荐算法 v2 AB测试")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 保存", use_container_width=True, disabled=not name, key="persist_save"):
                exp_id = save_experiment(name, desc)
                st.session_state.persist_exp_name = ""
                st.session_state.persist_exp_desc = ""
                st.success(f"已保存 (ID: {exp_id})")
                st.rerun()

        experiments = list_experiments()
        if experiments:
            with col2:
                if st.button("🔄 刷新列表", use_container_width=True, key="persist_refresh"):
                    st.rerun()
            opts = {f"#{e['id']} {e['name']} ({e['updated_at'][:10]})": e["id"] for e in experiments}
            selected = st.selectbox("已保存的实验", list(opts.keys()), key="persist_select")
            exp_id = opts[selected]
            lc1, lc2 = st.columns(2)
            with lc1:
                if st.button("📂 加载", use_container_width=True, key="persist_load"):
                    if load_experiment(exp_id):
                        st.success("已加载！页面即将刷新。")
                        st.rerun()
                    else:
                        st.error("加载失败。")
            with lc2:
                if st.button("🗑 删除", use_container_width=True, key="persist_delete"):
                    delete_experiment(exp_id)
                    st.rerun()


def render_app():
    _render_sidebar_header()
    step_key = render_workflow_sidebar()
    render_workflow_scroll_anchor()
    st.title(_workflow_page_title(step_key))

    if step_key == "basic":
        render_experiment_basic_config()
    elif step_key == "metrics":
        render_metric_config()
    elif step_key == "calc":
        render_sample_calculator()
    elif step_key == "split":
        render_traffic_splitting()
    elif step_key == "aa":
        render_aa_test()
    elif step_key == "launch":
        render_experiment_launch()
    elif step_key == "sim":
        render_simulation()
    elif step_key == "stats":
        render_statistical_analysis()
    elif step_key == "export":
        render_report_export()

    render_workflow_next_step(step_key)
    render_workflow_scroll_to_top_if_needed()


def render_experiment_management():
    """实验管理页面：列表、搜索、对比、状态管理。"""
    from persistence import (
        list_experiments, load_experiment, delete_experiment,
        search_experiments, set_experiment_status, get_experiment_stats,
        compare_experiments, get_events_count, get_events_user_count,
        save_experiment,
    )

    st.markdown("### 实验管理")

    # 返回按钮
    if st.button("← 返回 A/B 平台", key="back_to_app"):
        st.session_state.page = "app"
        st.rerun()

    # — 快速保存 —
    with st.expander("💾 保存当前实验配置", expanded=False):
        save_name = st.text_input("实验名称", key="mgmt_save_name", placeholder="输入名称后保存")
        save_desc = st.text_input("备注（可选）", key="mgmt_save_desc", placeholder="例如：推荐算法 v2 AB测试")
        if st.button("💾 保存", disabled=not save_name, key="mgmt_save_btn"):
            exp_id = save_experiment(save_name, save_desc)
            st.success(f"已保存 (ID: {exp_id})")
            st.rerun()

    st.markdown("---")

    # 统计概览
    stats = get_experiment_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("总实验数", sum(stats.values()))
    with c2:
        st.metric("运行中", stats.get("active", 0))
    with c3:
        st.metric("已暂停", stats.get("paused", 0))
    with c4:
        st.metric("已完成", stats.get("completed", 0))

    st.markdown("---")

    # 搜索
    query = st.text_input("🔍 搜索实验（名称/描述）", key="exp_mgmt_search", placeholder="输入关键词筛选...")
    experiments = search_experiments(query) if query else list_experiments()

    if not experiments:
        st.info("暂无实验记录。在 A/B 平台侧边栏「实验存档」中保存实验配置即可。")
        return

    # 实验列表
    st.caption(f"共 {len(experiments)} 个实验")
    for e in experiments:
        exp_id = e["id"]
        events_count = get_events_count(exp_id)
        users_count = get_events_user_count(exp_id)

        status_icon = {"active": "🟢", "paused": "🟡", "completed": "⚫"}.get(e["status"], "⚪")
        status_label = {"active": "运行中", "paused": "已暂停", "completed": "已完成"}.get(e["status"], "未知")

        with st.expander(
            f"{status_icon} #{exp_id} {e['name']} — {status_label} "
            f"({e['updated_at'][:10]}) | 事件: {events_count} | 用户: {users_count}",
            expanded=False,
        ):
            st.caption(f"描述：{e['description'] or '（无）'}")
            st.caption(f"创建：{e['created_at'][:19]} | 更新：{e['updated_at'][:19]}")

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                if st.button("📂 加载实验", key=f"mgmt_load_{exp_id}",
                             help="加载实验配置到当前工作区"):
                    if load_experiment(exp_id):
                        st.session_state._live_experiment_id = exp_id
                        st.session_state.page = "app"
                        st.success(f"已加载实验 #{exp_id}")
                        st.rerun()
                    else:
                        st.error("加载失败")
            with c2:
                status_opts = ["active", "paused", "completed"]
                cur_idx = status_opts.index(e["status"]) if e["status"] in status_opts else 0
                new_status = st.selectbox(
                    "状态", status_opts, index=cur_idx,
                    format_func=lambda s: {"active": "运行中", "paused": "已暂停", "completed": "已完成"}[s],
                    key=f"mgmt_status_{exp_id}",
                )
                if new_status != e["status"]:
                    set_experiment_status(exp_id, new_status)
                    st.rerun()
            with c3:
                if st.button("🔗 API 信息", key=f"mgmt_api_{exp_id}"):
                    st.session_state._mgmt_show_api = exp_id
                    st.rerun()
            with c4:
                if st.button("🗑 删除", key=f"mgmt_delete_{exp_id}"):
                    st.session_state._mgmt_confirm_delete = exp_id
                    st.rerun()

            # 删除确认
            if st.session_state.get("_mgmt_confirm_delete") == exp_id:
                st.error(f"确认删除实验 #{exp_id}「{e['name']}」？此操作不可撤销。")
                dc1, dc2 = st.columns(2)
                with dc1:
                    if st.button("✅ 确认删除", key=f"mgmt_del_confirm_{exp_id}"):
                        delete_experiment(exp_id)
                        st.session_state.pop("_mgmt_confirm_delete", None)
                        st.rerun()
                with dc2:
                    if st.button("↩ 取消", key=f"mgmt_del_cancel_{exp_id}"):
                        st.session_state.pop("_mgmt_confirm_delete", None)
                        st.rerun()

            # API 使用说明
            if st.session_state.get("_mgmt_show_api") == exp_id:
                st.markdown("##### API 使用说明")
                st.caption("在你的应用中调用以下 API 实现实时分流和数据上报：")
                st.code(
                    f"# 1. 用户分流（应用启动/页面加载时调用）\n"
                    f"POST http://localhost:8502/api/assign\n"
                    f'Content-Type: application/json\n\n'
                    f'{{\n'
                    f'  "experiment_id": {exp_id},\n'
                    f'  "user_id": "user_123"\n'
                    f'}}\n\n'
                    f'# 响应示例\n'
                    f'{{\n'
                    f'  "experiment_id": {exp_id},\n'
                    f'  "user_id": "user_123",\n'
                    f'  "variant": "B 实验组",\n'
                    f'  "variant_index": 1\n'
                    f'}}\n\n'
                    f'# 2. 上报事件/指标（用户行为触发时调用）\n'
                    f"POST http://localhost:8502/api/events\n"
                    f'Content-Type: application/json\n\n'
                    f'{{\n'
                    f'  "experiment_id": {exp_id},\n'
                    f'  "user_id": "user_123",\n'
                    f'  "variant": "B 实验组",\n'
                    f'  "event_name": "conversion",\n'
                    f'  "event_value": 1\n'
                    f'}}',
                    language="json",
                )
                if st.button("关闭", key=f"mgmt_api_close_{exp_id}"):
                    st.session_state.pop("_mgmt_show_api", None)
                    st.rerun()

    # 实验对比
    st.markdown("---")
    st.markdown("##### 实验对比")
    exp_opts = {f"#{e['id']} {e['name']}": e["id"] for e in experiments}
    if len(exp_opts) >= 2:
        cc1, cc2 = st.columns(2)
        with cc1:
            sel_a = st.selectbox("实验 A", list(exp_opts.keys()), key="cmp_exp_a")
        with cc2:
            sel_b = st.selectbox("实验 B", list(exp_opts.keys()),
                                 index=min(1, len(exp_opts) - 1), key="cmp_exp_b")
        if st.button("对比", key="cmp_btn"):
            comparison = compare_experiments(exp_opts[sel_a], exp_opts[sel_b])
            ca, cb = comparison["a"], comparison["b"]
            if ca and cb:
                rows = [
                    ("名称", ca["name"], cb["name"]),
                    ("状态", ca["status"], cb["status"]),
                    ("创建时间", ca["created_at"][:19], cb["created_at"][:19]),
                    ("事件数", str(comparison["events_a"]), str(comparison["events_b"])),
                    ("用户数", str(comparison["users_a"]), str(comparison["users_b"])),
                ]
                st.dataframe(
                    pd.DataFrame(rows, columns=["维度", sel_a, sel_b]),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.error("无法加载对比实验。")
    else:
        st.caption("需要至少 2 个实验才能对比。")


if st.session_state.page == "welcome":
    render_welcome()
elif st.session_state.page == "experiments":
    # 独立页（返回流程页）
    with st.sidebar:
        if st.button("← 返回流程页", key="sidebar_back_app"):
            st.session_state.page = "app"
            st.rerun()
    render_experiment_management()
else:
    render_app()
