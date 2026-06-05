"""集中式 session_state 管理：key 常量、统一初始化、领域级清理。

使用方式：
    from session_state import K, init_all_session_state, clear_ab_experiment_state

    # 初始化（app 启动时调用一次，幂等）
    init_all_session_state()

    # 读写（替代字符串字面量）
    core_list = st.session_state.get(K.CORE_METRICS_LIST, [])

    # 清理（替代散落的 pop 列表）
    clear_ab_experiment_state()
"""

import streamlit as st

# ═══════════════════════════════════════════
# Key 常量 — 按领域分组，便于搜索
# ═══════════════════════════════════════════


class K:
    """session_state key 常量。"""

    # ---- Workflow / App Shell ----
    PAGE = "page"
    WORKFLOW_STEP = "workflow_step"
    WORKFLOW_GROUP = "workflow_group"
    WELCOME_PANEL_OPEN = "welcome_panel_open"
    WELCOME_TOAST_PENDING = "welcome_toast_pending"

    # ---- Experiment Basic Config ----
    EXP_DESIGN_FINAL = "exp_design_final"
    VERSION_COUNT_NUM = "version_count_num"
    EXP_BASIC_VARIANT_LABELS = "experiment_basic_variant_labels"
    EXP_BASIC_TREATMENT_CONFIGS = "experiment_basic_treatment_configs"

    # ---- Metrics Config ----
    NORTH_STAR = "north_star"
    CORE_METRICS_LIST = "core_metrics_list"
    GUARDRAIL_METRICS_LIST = "guardrail_metrics_list"
    GUARDRAIL_RULES = "guardrail_rules"
    CORE_METRIC_INFERENCE_CONFIG = "core_metric_inference_config"
    CORE_METRIC = "core_metric"
    METRICS_CONFIGURED = "metrics_configured"
    METRICS_SAVED_SNAPSHOT = "metrics_saved_snapshot"
    METRICS_NAV_PENDING = "metrics_nav_pending"
    METRICS_SAVE_SUCCESS = "metrics_save_success"
    METRIC_WIDGETS_SYNCED = "_metric_widgets_synced"

    # (ephemeral UI state — preset selections)
    NORTH_STAR_SELECTION = "north_star_selection"
    NORTH_STAR_USE_CUSTOM = "north_star_use_custom"
    NORTH_STAR_CUSTOM_TEXT = "north_star_custom_text"
    CORE_SELECTED_PRESETS = "core_selected_presets"
    GUARDRAIL_SELECTED_PRESETS = "guard_selected_presets"
    CORE_CUSTOM_METRICS = "core_custom_metrics"
    GUARDRAIL_CUSTOM_METRICS = "guardrail_custom_metrics"

    # ---- Sample Size ----
    SAMPLE_RESULT = "sample_result"
    TRAFFIC_HISTORY_STATS = "traffic_history_stats"

    # ---- Splitting ----
    SPLIT_RESULT = "split_result"
    FORMAL_SPLIT_RESULT = "formal_split_result"
    SPLIT_N_USERS = "split_n_users"
    SPLIT_SEED = "split_seed"
    SPLIT_DATA_SOURCE = "split_data_source"
    SPLIT_EXPERIMENT_UNIT = "split_experiment_unit"
    SPLIT_HASH_ALGORITHM = "split_hash_algorithm"
    SPLIT_EXPERIMENT_SALT = "split_experiment_salt"
    SPLIT_USE_STRATIFIED = "split_use_stratified"
    SPLIT_USE_MANUAL_RATIOS = "split_use_manual_ratios"

    # ---- AA Test ----
    AA_REPORT = "aa_report"
    AA_DIAGNOSTIC_MODE = "aa_diagnostic_mode"
    AA_P_DIST_RUNS = "aa_p_dist_runs"

    # ---- Experiment Launch / Rollout ----
    ROLLOUT_STAGES = "rollout_stages"
    ROLLOUT_MODE = "rollout_mode"
    LAUNCH_STEP = "launch_step"
    GRAY_VALIDATION_PASSED = "gray_validation_passed"
    AB_TRANSITION_MODE = "ab_transition_mode"
    ROLLOUT_STAGE_ELAPSED_HOURS = "rollout_stage_elapsed_hours"
    ROLLOUT_TOTAL_ELAPSED_HOURS = "rollout_total_elapsed_hours"
    ROLLOUT_CURRENT_STAGE = "rollout_current_stage"
    ROLLOUT_GRAY_PAUSED = "rollout_gray_paused"
    ROLLOUT_SIM_SEED = "rollout_sim_seed"
    ROLLOUT_RPU_PH = "rollout_rpu_ph"
    ROLLOUT_DATA_SOURCE = "rollout_data_source"
    ROLLOUT_SIM_REQUESTS = "rollout_sim_requests"
    ROLLOUT_SIM_CONFIG = "rollout_sim_config"
    ROLLOUT_AUTO_ADVANCE = "rollout_auto_advance"
    ROLLOUT_AUTO_PAUSE_SEVERE = "rollout_auto_pause_severe"
    EXPERIMENT_LAUNCH_CONFIG = "experiment_launch_config"
    EXPERIMENT_LAUNCHED = "experiment_launched"
    EXPERIMENT_LAUNCH_TIME = "experiment_launch_time"

    # ---- A/B Experiment Simulation ----
    AB_EXPERIMENT = "ab_experiment"
    AB_METRIC_DATA = "ab_metric_data"
    AB_EXPERIMENT_TARGET_DAYS = "ab_experiment_target_days"
    AB_EXPERIMENT_CURRENT_DAY = "ab_experiment_current_day"
    AB_EXPERIMENT_STATUS = "ab_experiment_status"
    AB_ANALYSIS_COMPLETED = "ab_analysis_completed"
    AB_ANALYSIS_RESULT = "ab_analysis_result"
    AB_CORE_METRICS_ANALYSES = "ab_core_metrics_analyses"
    AB_ANALYSIS_ERROR = "ab_analysis_error"
    AB_INFERENCE_OVERRIDES = "ab_inference_overrides"
    AB_GUARDRAIL_SUMMARIES = "ab_guardrail_summaries"
    AB_GUARDRAIL_DISPLAY_ROWS = "ab_guardrail_display_rows"
    AB_NORTH_STAR_TREND = "ab_north_star_trend"
    AB_DECISION = "ab_decision"
    AB_FULL_ROLLOUT = "ab_full_rollout"
    AB_SIM_SEED = "ab_sim_seed"
    AB_SIM_DATA_SOURCE = "ab_sim_data_source"
    AB_TRAFFIC_EXPAND_FLASH = "ab_traffic_expand_flash"

    # ---- Final Decision / Report ----
    FINAL_DECISION_CHOICE = "final_decision_choice"
    FINAL_DECISION_CONFIRMED = "final_decision_confirmed"
    FINAL_DECISION_RECOMMENDATION = "final_decision_recommendation"
    FINAL_DECISION_HISTORY = "final_decision_history"


# ═══════════════════════════════════════════
# 统一初始化
# ═══════════════════════════════════════════


def _setdefault(key: str, default):
    """如果 key 不存在则设默认值。"""
    if key not in st.session_state:
        st.session_state[key] = default


def init_all_session_state():
    """幂等的全局初始化。应在 app 启动时调用。"""
    _setdefault(K.PAGE, "welcome")
    _setdefault(K.WORKFLOW_STEP, "basic")
    _setdefault(K.WORKFLOW_GROUP, "design")
    _setdefault(K.WELCOME_PANEL_OPEN, True)
    _setdefault(K.WELCOME_TOAST_PENDING, False)

    _setdefault(K.EXP_DESIGN_FINAL, "标准 AB 实验")
    _setdefault(K.VERSION_COUNT_NUM, 2)

    _setdefault(K.NORTH_STAR, None)
    _setdefault(K.CORE_METRICS_LIST, [])
    _setdefault(K.GUARDRAIL_METRICS_LIST, [])
    _setdefault(K.GUARDRAIL_RULES, {})
    _setdefault(K.CORE_METRIC_INFERENCE_CONFIG, {})
    _setdefault(K.CORE_METRIC, None)
    _setdefault(K.METRICS_CONFIGURED, False)
    _setdefault(K.METRICS_SAVED_SNAPSHOT, None)
    _setdefault(K.METRICS_NAV_PENDING, False)
    _setdefault(K.METRIC_WIDGETS_SYNCED, False)
    _setdefault(K.NORTH_STAR_SELECTION, None)
    _setdefault(K.NORTH_STAR_USE_CUSTOM, False)
    _setdefault(K.CORE_SELECTED_PRESETS, [])
    _setdefault(K.GUARDRAIL_SELECTED_PRESETS, [])
    _setdefault(K.CORE_CUSTOM_METRICS, [])
    _setdefault(K.GUARDRAIL_CUSTOM_METRICS, [])

    _setdefault(K.SAMPLE_RESULT, None)
    _setdefault(K.TRAFFIC_HISTORY_STATS, None)

    _setdefault(K.SPLIT_RESULT, None)
    _setdefault(K.FORMAL_SPLIT_RESULT, None)
    _setdefault(K.SPLIT_USE_STRATIFIED, False)
    _setdefault(K.SPLIT_USE_MANUAL_RATIOS, False)
    _setdefault(K.SPLIT_N_USERS, 10000)
    _setdefault(K.SPLIT_SEED, 42)
    _setdefault(K.SPLIT_DATA_SOURCE, "手动输入用户数")
    _setdefault(K.SPLIT_EXPERIMENT_UNIT, "user_id")
    _setdefault(K.SPLIT_HASH_ALGORITHM, "MD5")
    _setdefault(K.SPLIT_EXPERIMENT_SALT, "ab_exp_001")

    _setdefault(K.AA_REPORT, None)
    _setdefault(K.AA_DIAGNOSTIC_MODE, False)

    _setdefault(K.GRAY_VALIDATION_PASSED, False)
    _setdefault(K.AB_TRANSITION_MODE, None)
    _setdefault(K.ROLLOUT_STAGE_ELAPSED_HOURS, 0.0)
    _setdefault(K.ROLLOUT_TOTAL_ELAPSED_HOURS, 0.0)
    _setdefault(K.ROLLOUT_GRAY_PAUSED, False)
    _setdefault(K.ROLLOUT_SIM_SEED, 42)
    _setdefault(K.ROLLOUT_RPU_PH, 10.0)
    _setdefault(K.ROLLOUT_DATA_SOURCE, "模拟数据")
    _setdefault(K.ROLLOUT_SIM_REQUESTS, None)
    _setdefault(K.ROLLOUT_SIM_CONFIG, {})
    _setdefault(K.ROLLOUT_AUTO_ADVANCE, True)
    _setdefault(K.ROLLOUT_AUTO_PAUSE_SEVERE, True)
    _setdefault(K.EXPERIMENT_LAUNCH_CONFIG, None)
    _setdefault(K.EXPERIMENT_LAUNCHED, False)

    _setdefault(K.AB_EXPERIMENT, None)
    _setdefault(K.AB_EXPERIMENT_CURRENT_DAY, 0)
    _setdefault(K.AB_EXPERIMENT_STATUS, "ready")
    _setdefault(K.AB_ANALYSIS_COMPLETED, False)
    _setdefault(K.AB_ANALYSIS_RESULT, None)
    _setdefault(K.AB_CORE_METRICS_ANALYSES, [])
    _setdefault(K.AB_ANALYSIS_ERROR, None)
    _setdefault(K.AB_GUARDRAIL_SUMMARIES, [])
    _setdefault(K.AB_GUARDRAIL_DISPLAY_ROWS, [])
    _setdefault(K.AB_INFERENCE_OVERRIDES, {})
    _setdefault(K.AB_SIM_SEED, 42)
    _setdefault(K.AB_SIM_DATA_SOURCE, "生成模拟数据")

    _setdefault(K.FINAL_DECISION_HISTORY, [])

    # 委托给已有详细初始化
    from metric_config import init_metric_state
    init_metric_state()
    from experiment_launch import init_launch_state
    init_launch_state()


# ═══════════════════════════════════════════
# 领域级清理函数
# ═══════════════════════════════════════════

# 实验模拟相关的所有 key
_AB_KEYS = [
    K.AB_EXPERIMENT,
    K.AB_METRIC_DATA,
    K.AB_ANALYSIS_COMPLETED,
    K.AB_ANALYSIS_RESULT,
    K.AB_CORE_METRICS_ANALYSES,
    K.AB_ANALYSIS_ERROR,
    K.AB_INFERENCE_OVERRIDES,
    K.AB_GUARDRAIL_SUMMARIES,
    K.AB_GUARDRAIL_DISPLAY_ROWS,
    K.AB_NORTH_STAR_TREND,
    K.AB_DECISION,
    K.AB_FULL_ROLLOUT,
    K.AB_EXPERIMENT_CURRENT_DAY,
    K.AB_EXPERIMENT_TARGET_DAYS,
    K.AB_EXPERIMENT_STATUS,
    K.AB_TRAFFIC_EXPAND_FLASH,
]


def clear_ab_experiment_state():
    """重置 A/B 实验模拟状态（替代 ab_transition.reset_ab_transition_choice 中的散落 pop）。"""
    for key in _AB_KEYS:
        st.session_state.pop(key, None)
    # 同时清除 transition 模式
    st.session_state[K.AB_TRANSITION_MODE] = None
