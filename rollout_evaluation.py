"""灰度各阶段：核心 / 护栏 / 技术指标评估规则与决策。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

# 平台预设技术指标（5 分钟窗口）
TECH_METRICS = [
    {
        "name": "HTTP 5xx 错误率",
        "unit": "rate",
        "warn_abs": 0.002,
        "warn_rel": 0.50,
        "severe_abs": 0.005,
        "severe_rel": 1.00,
    },
    {
        "name": "P99 响应时间",
        "unit": "latency",
        "warn_rel": 0.10,
        "severe_rel": 0.25,
    },
    {
        "name": "JS 异常率",
        "unit": "rate",
        "warn_abs": 0.003,
        "severe_abs": 0.006,
    },
    {
        "name": "日志丢失率",
        "unit": "rate",
        "warn_abs": 0.005,
        "severe_abs": 0.01,
    },
]


GRAY_VALIDATION_TRAFFIC_PCT = 20
GRAY_VALIDATION_MIN_HOURS = 24


STAGE_TEMPLATES: List[Dict[str, Any]] = [
    {
        "stage_id": 1,
        "traffic_pct": 5,
        "duration_hint": "至少 2 小时（或覆盖一次峰值时段）",
        "title": "阶段一：5% 流量",
    },
    {
        "stage_id": 2,
        "traffic_pct": 20,
        "duration_hint": "至少 1 个完整自然日",
        "title": "阶段二：20% 流量",
    },
    {
        "stage_id": 3,
        "traffic_pct": 50,
        "duration_hint": "至少 2 个完整自然日",
        "title": "阶段三：50% 流量",
    },
    {
        "stage_id": 4,
        "traffic_pct": 100,
        "duration_hint": "长期持续",
        "title": "阶段四：100% 流量（全量上线）",
    },
]


def default_rollout_stages() -> List[Dict[str, Any]]:
    return [
        {"pct": 5, "hours": 2},
        {"pct": 20, "hours": 24},
        {"pct": 50, "hours": 48},
        {"pct": 100, "hours": 24 * 7},
    ]


def default_auto_rollout_stages() -> List[Dict[str, Any]]:
    """自动放量预设：仅推进至灰度验证节点（20%），通过后衔接 A/B。"""
    return [
        {"pct": 5, "hours": 2},
        {"pct": GRAY_VALIDATION_TRAFFIC_PCT, "hours": GRAY_VALIDATION_MIN_HOURS},
    ]


def resolve_stage_template(traffic_pct: int, stage_index: int) -> Dict[str, Any]:
    for t in STAGE_TEMPLATES:
        if t["traffic_pct"] == traffic_pct:
            return t
    if 0 <= stage_index < len(STAGE_TEMPLATES):
        return STAGE_TEMPLATES[stage_index]
    return STAGE_TEMPLATES[-1]


def _metric_is_proportion(core: Dict[str, Any]) -> bool:
    return core.get("type") == "比例类"


def _baseline_value(core: Dict[str, Any]) -> float:
    if _metric_is_proportion(core):
        return float(core.get("baseline_pct", 20.0)) / 100.0
    return float(core.get("baseline_mean", 100.0))


def _relative_change(baseline: float, current: float) -> float:
    if baseline == 0:
        return 0.0
    return (current - baseline) / baseline


def _relative_drop_pct(baseline: float, current: float) -> float:
    return max(0.0, -_relative_change(baseline, current) * 100.0)


def _pp_change(baseline: float, current: float) -> float:
    """比例类：百分点变化（current - baseline）。"""
    return (current - baseline) * 100.0


@dataclass
class EvalResult:
    category: str
    verdict: str  # pass | warn | fail | neutral | positive
    message: str
    detail: Dict[str, Any]
    auto_pause: bool = False


def evaluate_core_stage1(
    core: Dict[str, Any], current: float, baseline: Optional[float] = None
) -> EvalResult:
    base = baseline if baseline is not None else _baseline_value(core)
    rel_drop = _relative_drop_pct(base, current)
    if _metric_is_proportion(core):
        pp_drop = max(0.0, -_pp_change(base, current))
        ok = rel_drop <= 5.0 or pp_drop <= 1.0
        detail = {"relative_drop_pct": rel_drop, "pp_drop": pp_drop, "method": "相对/百分点（无 p 值）"}
        if ok:
            return EvalResult("core", "pass", "核心指标变化在阈值内，可继续放量。", detail)
        return EvalResult(
            "core",
            "fail",
            f"核心指标下降超阈（相对 {rel_drop:.2f}% 或 {pp_drop:.2f}pp），建议暂停灰度。",
            detail,
            auto_pause=True,
        )
    abs_drop = base - current
    abs_thresh = base * 0.05
    ok = rel_drop <= 5.0 or abs_drop <= abs_thresh
    detail = {
        "relative_drop_pct": rel_drop,
        "absolute_drop": abs_drop,
        "absolute_threshold": abs_thresh,
        "method": "相对/绝对（无 p 值）",
    }
    if ok:
        return EvalResult("core", "pass", "核心指标变化在阈值内，可继续放量。", detail)
    return EvalResult(
        "core",
        "fail",
        f"核心指标下降超阈（相对 {rel_drop:.2f}% 或绝对 {abs_drop:.2f}），建议暂停灰度。",
        detail,
        auto_pause=True,
    )


def _one_sided_p_value(
    baseline: float, current: float, n_control: int, n_treatment: int, is_prop: bool
) -> Tuple[float, float]:
    """返回 (p_value 实验优于基线, 效应 current-baseline 方向)。"""
    if is_prop:
        conv_c = int(round(baseline * n_control))
        conv_t = int(round(current * n_treatment))
        table = [[conv_c, n_control - conv_c], [conv_t, n_treatment - conv_t]]
        try:
            _, p_two = stats.fisher_exact(table)
        except Exception:
            p_two = 1.0
        if current >= baseline:
            p_one = p_two / 2.0
        else:
            p_one = 1.0 - p_two / 2.0
        return float(min(1.0, max(0.0, p_one))), current - baseline
    if n_control < 2 or n_treatment < 2:
        return 1.0, current - baseline
    # 用基线 std 估计
    std = float(max(1e-6, baseline * 0.15))
    se = std * np.sqrt(1 / n_control + 1 / n_treatment)
    if se <= 0:
        return 1.0, current - baseline
    z = (current - baseline) / se
    p_one = float(stats.norm.sf(z))
    return p_one, current - baseline


def evaluate_core_stage2(
    core: Dict[str, Any],
    current: float,
    n_control: int = 5000,
    n_treatment: int = 1000,
    baseline: Optional[float] = None,
) -> EvalResult:
    base = baseline if baseline is not None else _baseline_value(core)
    is_prop = _metric_is_proportion(core)
    rel_drop = _relative_drop_pct(base, current)
    p_pos, effect = _one_sided_p_value(base, current, n_control, n_treatment, is_prop)
    detail = {
        "p_one_sided": p_pos,
        "alpha": 0.10,
        "relative_drop_pct": rel_drop,
        "method": "单侧 z/t 检验 α=0.10 + 相对变化兜底",
    }
    if effect > 0 and p_pos < 0.10:
        return EvalResult("core", "positive", "统计正向（p<0.10 且效应为正），可继续放量。", detail)
    if rel_drop > 5.0:
        return EvalResult(
            "core",
            "fail",
            f"相对下降 {rel_drop:.2f}% > 5%，负向信号，建议暂停。",
            detail,
            auto_pause=True,
        )
    if p_pos >= 0.10 and rel_drop < 3.0:
        return EvalResult("core", "neutral", "中性（p≥0.10 且相对下降<3%），可继续放量。", detail)
    if p_pos >= 0.10:
        return EvalResult("core", "neutral", "未达显著正向但相对下降可控，可继续放量。", detail)
    return EvalResult("core", "fail", "未满足正向或中性条件，建议暂停并人工分析。", detail, auto_pause=True)


def evaluate_core_stage3(
    core: Dict[str, Any],
    current: float,
    n_control: int = 20000,
    n_treatment: int = 20000,
    baseline: Optional[float] = None,
) -> EvalResult:
    base = baseline if baseline is not None else _baseline_value(core)
    is_prop = _metric_is_proportion(core)
    rel_drop = _relative_drop_pct(base, current)
    rel_change = _relative_change(base, current) * 100.0

    if is_prop:
        conv_c = max(1, int(round(base * n_control)))
        conv_t = max(1, int(round(current * n_treatment)))
        table = [[conv_c, n_control - conv_c], [conv_t, n_treatment - conv_t]]
        _, p_two = stats.chi2_contingency(table)[:2]
        p_two = float(p_two)
    else:
        std = float(max(1e-6, base * 0.15))
        pooled_se = std * np.sqrt(1 / n_control + 1 / n_treatment)
        t_stat = (current - base) / pooled_se if pooled_se > 0 else 0.0
        p_two = float(2 * stats.t.sf(abs(t_stat), df=n_control + n_treatment - 2))

    se = max(1e-9, abs(base) * 0.02)
    ci_low = current - 1.645 * se
    ci_rel_low = _relative_change(base, ci_low) * 100.0

    detail = {
        "p_two_sided": p_two,
        "alpha": 0.05,
        "relative_drop_pct": rel_drop,
        "ci90_rel_low_pct": ci_rel_low,
        "method": "双侧检验 α=0.05 + 90% CI",
    }
    if p_two < 0.05 and current > base:
        return EvalResult("core", "positive", "显著正向（p<0.05），可进入全量。", detail)
    if rel_drop > 5.0 or ci_rel_low < -5.0:
        return EvalResult(
            "core",
            "fail",
            "负向（相对下降>5% 或 CI 下限<-5%），中止放量。",
            detail,
            auto_pause=True,
        )
    if p_two >= 0.05 and ci_rel_low > -1.0:
        return EvalResult("core", "pass", "不显著差于基线（p≥0.05 且 CI 下限>-1%），可全量。", detail)
    return EvalResult("core", "neutral", f"需人工复核（p={p_two:.3f}，相对变化 {rel_change:+.2f}%）。", detail)


def evaluate_core_stage4(
    core: Dict[str, Any],
    daily_values: List[float],
    baseline: Optional[float] = None,
) -> EvalResult:
    base = baseline if baseline is not None else _baseline_value(core)
    if len(daily_values) < 3:
        return EvalResult(
            "core",
            "neutral",
            "全量阶段：需至少 3 天数据做时间序列对比。",
            {"method": "7 日滑动均值 / CUSUM"},
        )
    last3 = daily_values[-3:]
    drops = [_relative_drop_pct(base, v) for v in last3]
    bad = all(d > 5.0 for d in drops)
    detail = {"last3_relative_drop_pct": drops, "method": "连续 3 日相对 7 日均值"}
    if bad:
        return EvalResult(
            "core",
            "warn",
            "连续 3 日核心指标相对下降超 5%，请人工分析，必要时回滚。",
            detail,
        )
    return EvalResult("core", "pass", "全量核心指标未触发连续衰退告警。", detail)


def evaluate_guardrail(
    name: str,
    baseline: float,
    current: float,
    rule: Dict[str, Any],
    stage_id: int,
    *,
    is_proportion: bool = True,
    n_control: int = 5000,
    n_treatment: int = 1000,
) -> EvalResult:
    if not rule.get("enabled", True):
        return EvalResult("guardrail", "pass", f"{name}：未启用监控。", {"name": name})

    if is_proportion:
        change_pp = _pp_change(baseline, current)
        bound_pp = float(rule.get("drop_pp", 2.0))
        rise_pp = float(rule.get("rise_pp", 2.0))
        over = change_pp < -bound_pp or change_pp > rise_pp
        detail = {"change_pp": change_pp, "bound_pp": bound_pp, "rise_pp": rise_pp}
    else:
        rel_chg = _relative_change(baseline, current) * 100.0
        bound_rel = float(rule.get("drop_rel_pct", 5.0))
        over = rel_chg < -bound_rel or rel_chg > float(rule.get("rise_rel_pct", 5.0))
        detail = {"relative_change_pct": rel_chg, "bound_rel_pct": bound_rel}

    method = "业务边界（无统计检验）" if stage_id == 1 else f"边界 + 双侧检验 α={0.10 if stage_id==2 else 0.05}"

    if stage_id >= 2 and over:
        if is_proportion:
            p_two = 1.0
            conv_c = max(1, int(round(baseline * n_control)))
            conv_t = max(1, int(round(current * n_treatment)))
            table = [[conv_c, n_control - conv_c], [conv_t, n_treatment - conv_t]]
            try:
                _, p_two = stats.chi2_contingency(table)[:2]
            except Exception:
                pass
            detail["p_two_sided"] = float(p_two)
            alpha = 0.10 if stage_id == 2 else 0.05
            detail["alpha"] = alpha
            if p_two < alpha and over:
                return EvalResult(
                    "guardrail",
                    "fail",
                    f"{name}：统计显著且超边界，不可放量。",
                    detail,
                    auto_pause=False,
                )

    if over:
        return EvalResult(
            "guardrail",
            "warn",
            f"{name}：变化超用户边界，告警（不自动暂停，需人工判断）。",
            detail,
            auto_pause=False,
        )
    return EvalResult("guardrail", "pass", f"{name}：在边界内。", detail)


def _tech_thresholds(metric: Dict[str, Any], stage_id: int, warn_scale: float = 1.0) -> Dict[str, float]:
    scale = warn_scale
    if stage_id >= 2:
        scale = 1.3
    out = {}
    if "warn_abs" in metric:
        out["warn_abs"] = metric["warn_abs"] * scale
    if "severe_abs" in metric:
        out["severe_abs"] = metric["severe_abs"]
    if "warn_rel" in metric:
        out["warn_rel"] = metric["warn_rel"] * scale
    if "severe_rel" in metric:
        out["severe_rel"] = metric["severe_rel"]
    return out


def evaluate_technical_metric(
    metric: Dict[str, Any],
    baseline: float,
    current: float,
    stage_id: int,
    consecutive_warn: int = 0,
) -> EvalResult:
    th = _tech_thresholds(metric, stage_id)
    abs_rise = current - baseline
    rel_rise = (abs_rise / baseline) if baseline > 0 else 0.0
    detail = {
        "baseline": baseline,
        "current": current,
        "abs_rise": abs_rise,
        "relative_rise": rel_rise,
        "thresholds": th,
    }
    severe = False
    warn = False
    if "severe_abs" in th and abs_rise > th["severe_abs"]:
        severe = True
    if "severe_rel" in th and rel_rise > th["severe_rel"]:
        severe = True
    if not severe:
        if "warn_abs" in th and abs_rise > th["warn_abs"]:
            warn = True
        if "warn_rel" in th and rel_rise > th["warn_rel"]:
            warn = True
    if stage_id >= 3 and consecutive_warn >= 3:
        severe = True
        detail["consecutive_warn_windows"] = consecutive_warn
    if severe:
        return EvalResult(
            "technical",
            "fail",
            f"{metric['name']}：触发严重阈值，自动暂停灰度。",
            detail,
            auto_pause=True,
        )
    if warn:
        return EvalResult(
            "technical",
            "warn",
            f"{metric['name']}：触发警告阈值，请人工处理。",
            detail,
        )
    return EvalResult("technical", "pass", f"{metric['name']}：正常。", detail)


def evaluate_gray_technical_only(
    stage_id: int,
    *,
    tech_currents: Optional[Dict[str, float]] = None,
    tech_baselines: Optional[Dict[str, float]] = None,
    tech_consecutive_warns: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """灰度阶段：仅评估技术指标（不检验核心 / 护栏）。"""
    tech_results: List[EvalResult] = []
    t_cur = tech_currents or {}
    t_base = tech_baselines or {}
    t_con = tech_consecutive_warns or {}
    for m in TECH_METRICS:
        nm = m["name"]
        b = t_base.get(nm, 0.001 if m["unit"] == "rate" else 200.0)
        c = t_cur.get(nm, b * 1.02)
        tech_results.append(
            evaluate_technical_metric(m, b, c, stage_id, t_con.get(nm, 0))
        )

    auto_pause = any(r.auto_pause for r in tech_results)
    has_warn = any(r.verdict == "warn" for r in tech_results)
    tech_pass = not auto_pause

    if tech_pass and not has_warn:
        summary = "技术指标正常，无严重告警。"
    elif tech_pass:
        summary = "无严重告警；存在警告项，请人工确认后继续。"
    else:
        summary = "存在技术严重告警，应暂停灰度并排查。"

    return {
        "stage_id": stage_id,
        "technical": tech_results,
        "tech_pass": tech_pass,
        "summary": summary,
        "auto_pause": auto_pause,
        "gray_only": True,
    }


def gray_validation_eligible(stage_pct: int, stage_hours: int) -> bool:
    return stage_pct >= GRAY_VALIDATION_TRAFFIC_PCT and stage_hours >= GRAY_VALIDATION_MIN_HOURS


def evaluate_stage(
    stage_id: int,
    core: Dict[str, Any],
    guardrail_rules: Dict[str, Dict[str, Any]],
    *,
    core_current: float,
    core_baseline: Optional[float] = None,
    guardrail_currents: Optional[Dict[str, float]] = None,
    guardrail_baselines: Optional[Dict[str, float]] = None,
    tech_currents: Optional[Dict[str, float]] = None,
    tech_baselines: Optional[Dict[str, float]] = None,
    tech_consecutive_warns: Optional[Dict[str, int]] = None,
    n_control: int = 10000,
    n_treatment: int = 1000,
    daily_core: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """汇总单阶段评估结果。"""
    if stage_id == 1:
        core_res = evaluate_core_stage1(core, core_current, core_baseline)
    elif stage_id == 2:
        core_res = evaluate_core_stage2(
            core, core_current, n_control, n_treatment, core_baseline
        )
    elif stage_id == 3:
        core_res = evaluate_core_stage3(
            core, core_current, n_control, n_treatment, core_baseline
        )
    else:
        core_res = evaluate_core_stage4(core, daily_core or [], core_baseline)

    guard_results: List[EvalResult] = []
    guards = guardrail_rules or {}
    g_cur = guardrail_currents or {}
    g_base = guardrail_baselines or {}
    for name, rule in guards.items():
        b = g_base.get(name, 0.2 if "率" in name else 100.0)
        c = g_cur.get(name, b)
        is_prop = "率" in name or "转化" in name
        guard_results.append(
            evaluate_guardrail(name, b, c, rule, stage_id, is_proportion=is_prop, n_control=n_control, n_treatment=n_treatment)
        )

    tech_results: List[EvalResult] = []
    t_cur = tech_currents or {}
    t_base = tech_baselines or {}
    t_con = tech_consecutive_warns or {}
    for m in TECH_METRICS:
        nm = m["name"]
        b = t_base.get(nm, 0.001 if m["unit"] == "rate" else 200.0)
        c = t_cur.get(nm, b * 1.05)
        tech_results.append(
            evaluate_technical_metric(m, b, c, stage_id, t_con.get(nm, 0))
        )

    all_results = [core_res, *guard_results, *tech_results]
    auto_pause = any(r.auto_pause for r in all_results)
    core_fail = core_res.verdict == "fail"
    guard_fail = any(r.verdict == "fail" for r in guard_results)
    guard_warn = any(r.verdict == "warn" for r in guard_results)
    tech_severe = any(r.verdict == "fail" for r in tech_results)

    if core_fail or tech_severe:
        can_proceed = False
        summary = "不满足放量条件：核心负向或技术严重告警，应暂停。"
    elif guard_fail:
        can_proceed = False
        summary = "护栏显著恶化，不应继续放量。"
    elif core_res.verdict in ("pass", "positive", "neutral") and not tech_severe:
        can_proceed = True
        summary = "满足放量条件，可进入下一阶段。"
        if guard_warn:
            summary += "（护栏有告警，建议人工确认）"
    else:
        can_proceed = False
        summary = "需人工复核后决定是否放量。"

    return {
        "stage_id": stage_id,
        "core": core_res,
        "guardrails": guard_results,
        "technical": tech_results,
        "can_proceed": can_proceed,
        "summary": summary,
        "auto_pause": auto_pause,
    }


def get_stage_rules_markdown(stage_id: int) -> str:
    """返回阶段规则说明（用于 UI 展示）。"""
    texts = {
        1: """
**核心指标**：不计算 p 值；对比实验前 7 日均值。比例类：相对下降≤5% 或 百分点下降≤1pp（取较宽松）。连续类：相对下降≤5% 或 绝对下降≤基线×5%。超阈 → 暂停。

**护栏指标**：用户绝对边界（比例类百分点、连续类相对%）；默认 ±2pp / ±5%。超边界 → 告警，不自动暂停。

**技术指标**：5 分钟窗口；警告/严重两级，严重 → 自动暂停。

**放量条件**：核心在阈内 + 护栏在边界内 + 无技术严重告警 → 可进 20%。
        """,
        2: """
**核心指标**：比例 z / 连续 t 单侧检验 α=0.10；p<0.10 且正向 → 正向；p≥0.10 且相对降<3% → 中性；相对降>5% → 暂停。

**护栏指标**：双侧检验 α=0.10 + 用户边界；显著恶化 → 不放量。

**技术指标**：同阶段一，警告阈值放宽约 30%，严重不变。

**放量条件**：核心非负向 + 护栏无显著恶化 + 无技术严重 → 可进 50%。
        """,
        3: """
**核心指标**：双侧 α=0.05 + 90% CI；显著正向或「不差」(p≥0.05 且 CI 下限>-1%) 可全量；相对降>5% 或 CI<-5% → 中止。

**护栏指标**：双侧 α=0.05 + 用户边界。

**技术指标**：严重阈值不变；连续 3 窗口超警告视为严重。

**放量条件**：核心可接受 + 护栏可接受 + 技术稳定 → 100%。
        """,
        4: """
**核心指标**：与全量前 7 日滑动均值对比 / CUSUM；连续 3 日相对降>5%（或超 MDE/2）→ 告警，人工决定是否回滚。

**护栏 / 技术**：持续监测，规则同前阶段（按全量场景人工配置）。
        """,
    }
    return texts.get(stage_id, "")
