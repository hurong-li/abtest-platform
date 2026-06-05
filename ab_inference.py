"""A/B 推断类型自动识别与检验方法推荐。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

INFERENCE_METHOD_MAP: Dict[str, Dict[str, Any]] = {
    "proportion": {
        "label": "比例",
        "criteria": "二值字段（0/1）或有明确分母",
        "default": "proportion_z",
        "methods": {
            "proportion_z": "两样本比例 Z 检验",
            "fisher_exact": "Fisher 精确检验",
            "bayesian_beta_binomial": "贝叶斯 Beta-二项",
        },
    },
    "continuous_normal": {
        "label": "连续（近似正态）",
        "criteria": "偏度 |≤2 且 零值比例 ≤30%",
        "default": "welch_t",
        "methods": {
            "welch_t": "Welch's t 检验",
            "bootstrap_t": "Bootstrap t",
            "mann_whitney": "Mann-Whitney U",
        },
    },
    "continuous_skewed": {
        "label": "连续（严重偏态 / 大量 0）",
        "criteria": "偏度 >2 或 零值比例 >30%",
        "default": "bootstrap_t",
        "methods": {
            "bootstrap_t": "Bootstrap t 检验",
            "mann_whitney": "Mann-Whitney U",
            "permutation": "置换检验",
        },
    },
    "count_poisson": {
        "label": "计数（不过分散）",
        "criteria": "非负整数，方差/均值比 ≤3",
        "default": "bootstrap_t",
        "methods": {
            "bootstrap_t": "Bootstrap t 检验",
            "log_transform_t": "t 检验（对数变换后）",
        },
    },
    "count_overdispersed": {
        "label": "计数（过分散）",
        "criteria": "非负整数，方差/均值比 >3",
        "default": "negative_binomial",
        "methods": {
            "negative_binomial": "负二项回归",
            "bootstrap_t": "Bootstrap t",
            "permutation": "置换检验",
        },
    },
    "ratio": {
        "label": "比率（如人均 GMV）",
        "criteria": "分子 = sum(A)，分母 = count(B)",
        "default": "delta_ratio",
        "methods": {
            "delta_ratio": "Delta 方法 t 检验",
            "bootstrap_ratio": "Bootstrap 比率法",
        },
    },
    "ordinal": {
        "label": "有序评分（如 1-5 星）",
        "criteria": "有限有序值（5~10 个），字段名含 rating/star",
        "default": "brunner_munzel",
        "methods": {
            "brunner_munzel": "Brunner-Munzel 检验",
            "wilcoxon": "Wilcoxon 秩和检验",
        },
    },
}


@dataclass
class InferenceResult:
    p_value: float
    control_value: float
    treatment_value: float
    ci_low: float
    ci_high: float
    is_proportion: bool
    inference_type: str
    inference_type_label: str
    test_method: str
    test_method_label: str
    recommended_method: str
    recommended_method_label: str
    detection_summary: str
    control_ci_low: float
    control_ci_high: float
    treatment_ci_low: float
    treatment_ci_high: float
    test_statistic: Optional[float] = None
    test_statistic_label: str = ""
    std_error: Optional[float] = None
    effect_size: Optional[float] = None
    effect_size_label: str = ""


AUTO_INFERENCE_SETTING = "__auto__"


def inference_method_map_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for _key, cfg in INFERENCE_METHOD_MAP.items():
        alts = "、".join(
            label for mid, label in cfg["methods"].items() if mid != cfg["default"]
        )
        rows.append(
            {
                "指标类型": cfg["label"],
                "自动判断依据": cfg.get("criteria", "—"),
                "推荐（默认）": cfg["methods"][cfg["default"]],
                "备选": alts or "—",
            }
        )
    return rows


def resolve_inference_settings(
    config_item: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    item = config_item or {}
    inf_type = item.get("inference_type")
    test_method = item.get("test_method")
    if not inf_type or inf_type == AUTO_INFERENCE_SETTING:
        inf_type = None
    if not test_method or test_method == AUTO_INFERENCE_SETTING:
        test_method = None
    return inf_type, test_method


def _compute_test_diagnostics(
    c: np.ndarray,
    t: np.ndarray,
    *,
    test_method: str,
    is_proportion: bool,
    alpha: float,
) -> Tuple[Optional[float], str, Optional[float], Optional[float], str]:
    m_c, m_t = float(c.mean()), float(t.mean())
    diff = m_t - m_c
    n_c, n_t = len(c), len(t)

    if is_proportion or test_method in ("proportion_z", "fisher_exact", "bayesian_beta_binomial"):
        se = float(
            np.sqrt(m_c * (1 - m_c) / max(n_c, 1) + m_t * (1 - m_t) / max(n_t, 1))
        )
        stat = diff / se if se > 0 else 0.0
        return stat, "Z 统计量", se, diff * 100, "绝对效应 (pp)"

    s_c = float(c.std(ddof=1)) if n_c > 1 else 0.0
    s_t = float(t.std(ddof=1)) if n_t > 1 else 0.0
    se = float(np.sqrt(s_c**2 / max(n_c, 1) + s_t**2 / max(n_t, 1)))
    stat = diff / se if se > 0 else 0.0
    stat_label = "t 统计量"
    if test_method in ("mann_whitney", "wilcoxon", "brunner_munzel", "permutation"):
        stat_label = "检验统计量（非参数）"
    elif test_method in ("bootstrap_t", "bootstrap_ratio"):
        stat_label = "Bootstrap 观测差值"

    pooled = np.sqrt(((n_c - 1) * s_c**2 + (n_t - 1) * s_t**2) / max(n_c + n_t - 2, 1))
    effect = diff / pooled if pooled > 0 else diff
    return stat, stat_label, se, effect, "Cohen's d"


def inference_type_options() -> List[Tuple[str, str]]:
    return [(k, v["label"]) for k, v in INFERENCE_METHOD_MAP.items()]


def method_options(inference_type: str) -> List[Tuple[str, str]]:
    cfg = INFERENCE_METHOD_MAP.get(inference_type, INFERENCE_METHOD_MAP["continuous_normal"])
    return list(cfg["methods"].items())


def method_label(inference_type: str, method_id: str) -> str:
    return INFERENCE_METHOD_MAP.get(inference_type, {}).get("methods", {}).get(method_id, method_id)


def recommend_method(inference_type: str) -> str:
    return INFERENCE_METHOD_MAP.get(inference_type, INFERENCE_METHOD_MAP["continuous_normal"])["default"]


def _distribution_stats(values: np.ndarray) -> Dict[str, float]:
    vals = values.astype(float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return {"skew": 0.0, "zero_ratio": 0.0, "vmr": 0.0, "n_unique": 0}
    mean = float(np.mean(vals))
    var = float(np.var(vals, ddof=1)) if len(vals) > 1 else 0.0
    vmr = var / mean if mean > 0 else 0.0
    sk = float(stats.skew(vals)) if len(vals) > 2 else 0.0
    return {
        "skew": sk,
        "zero_ratio": float(np.mean(vals == 0)),
        "vmr": vmr,
        "n_unique": float(len(np.unique(vals))),
    }


def detect_inference_type(
    values: np.ndarray,
    metric_name: str = "",
    *,
    core_type_hint: str = "",
) -> Tuple[str, Dict[str, float]]:
    """基于数据分布与字段名推断指标类型。"""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    name = str(metric_name or "")
    name_l = name.lower()
    dst = _distribution_stats(vals)
    unique = np.unique(vals)

    if len(vals) == 0:
        return "continuous_normal", dst

    if core_type_hint == "比例类" or (
        len(unique) <= 2 and set(np.round(unique, 6)).issubset({0.0, 1.0})
    ):
        return "proportion", dst

    ordinal_keywords = ("rating", "star", "评分", "星级", "星", "score")
    if 2 <= len(unique) <= 10 and np.all(np.equal(np.mod(unique, 1), 0)):
        if any(k in name for k in ordinal_keywords) or (unique.min() >= 1 and unique.max() <= 10):
            return "ordinal", dst

    ratio_keywords = ("人均", "比率", "ratio", "arpu", "客单价", "gmv/人")
    if any(k in name_l or k in name for k in ratio_keywords):
        return "ratio", dst

    is_integer = len(vals) > 0 and np.all(np.equal(np.mod(vals, 1), 0)) and np.all(vals >= 0)
    if is_integer and not set(unique).issubset({0.0, 1.0}):
        if dst["vmr"] > 3.0:
            return "count_overdispersed", dst
        return "count_poisson", dst

    if abs(dst["skew"]) <= 2.0 and dst["zero_ratio"] <= 0.30:
        return "continuous_normal", dst
    return "continuous_skewed", dst


def format_detection_summary(inference_type: str, dst: Dict[str, float]) -> str:
    label = INFERENCE_METHOD_MAP[inference_type]["label"]
    parts = [f"推断类型：**{label}**"]
    if inference_type.startswith("continuous"):
        parts.append(f"偏度 {dst['skew']:.2f}")
        parts.append(f"零值占比 {dst['zero_ratio']*100:.1f}%")
    if inference_type.startswith("count"):
        parts.append(f"方差/均值比 {dst['vmr']:.2f}")
    parts.append(f"不同取值 {int(dst['n_unique'])} 个")
    return " · ".join(parts)


def _bootstrap_diff_ci(
    c: np.ndarray,
    t: np.ndarray,
    alpha: float,
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        bc = rng.choice(c, size=len(c), replace=True)
        bt = rng.choice(t, size=len(t), replace=True)
        diffs[i] = float(bt.mean() - bc.mean())
    p_value = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    p_value = max(p_value, 1.0 / n_boot)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return p_value, float(lo), float(hi)


def _permutation_test(c: np.ndarray, t: np.ndarray, alpha: float, *, n_perm: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    observed = float(t.mean() - c.mean())
    pooled = np.concatenate([c, t])
    n_c = len(c)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diff = float(pooled[n_c:].mean() - pooled[:n_c].mean())
        if abs(diff) >= abs(observed):
            count += 1
    p_value = float(count / n_perm)
    p_value = max(p_value, 1.0 / n_perm)
    se = float(np.std(pooled, ddof=1) * np.sqrt(1 / len(c) + 1 / len(t)))
    z = stats.norm.ppf(1 - alpha / 2)
    return p_value, observed - z * se, observed + z * se


def _group_mean_ci(values: np.ndarray, alpha: float) -> Tuple[float, float, float]:
    m = float(np.mean(values))
    n = len(values)
    s = float(np.std(values, ddof=1)) if n > 1 else 0.0
    se = s / np.sqrt(max(n, 1))
    if n > 1:
        t_crit = stats.t.ppf(1 - alpha / 2, n - 1)
    else:
        t_crit = stats.norm.ppf(1 - alpha / 2)
    return m, m - t_crit * se, m + t_crit * se


def _proportion_z_test(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    p_c = float(c.mean())
    p_t = float(t.mean())
    diff = p_t - p_c
    se = np.sqrt(p_c * (1 - p_c) / max(len(c), 1) + p_t * (1 - p_t) / max(len(t), 1))
    if se > 1e-12:
        z = diff / se
    elif abs(diff) > 0:
        z = float("inf") if diff > 0 else float("-inf")
    else:
        z = 0.0
    p_value = float(2 * stats.norm.sf(abs(z))) if abs(z) < float("inf") else 0.0
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return p_value, p_c, p_t, diff - z_crit * se, diff + z_crit * se


def _fisher_exact(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    table = [[int(c.sum()), int(len(c) - c.sum())], [int(t.sum()), int(len(t) - t.sum())]]
    _, p_value = stats.fisher_exact(table)
    p_c, p_t = float(c.mean()), float(t.mean())
    diff = p_t - p_c
    p_val, _, _, ci_lo, ci_hi = _proportion_z_test(c, t, alpha)
    return float(p_value), p_c, p_t, ci_lo, ci_hi


def _bayesian_beta_binomial(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    rng = np.random.default_rng(42)
    a_c, b_c = 1 + c.sum(), 1 + len(c) - c.sum()
    a_t, b_t = 1 + t.sum(), 1 + len(t) - t.sum()
    samples_c = rng.beta(a_c, b_c, size=8000)
    samples_t = rng.beta(a_t, b_t, size=8000)
    p_value = float(2 * min(np.mean(samples_t <= samples_c), np.mean(samples_t >= samples_c)))
    p_c, p_t = float(c.mean()), float(t.mean())
    diff_samples = samples_t - samples_c
    lo, hi = np.percentile(diff_samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return p_value, p_c, p_t, float(lo), float(hi)


def _welch_t(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    m_c, m_t = float(c.mean()), float(t.mean())
    s_c, s_t = float(c.std(ddof=1)), float(t.std(ddof=1))
    _, p_value = stats.ttest_ind(c, t, equal_var=False)
    se = np.sqrt(s_c**2 / max(len(c), 1) + s_t**2 / max(len(t), 1))
    num = (s_c**2 / len(c) + s_t**2 / len(t)) ** 2
    den = (s_c**2 / len(c)) ** 2 / max(len(c) - 1, 1) + (s_t**2 / len(t)) ** 2 / max(len(t) - 1, 1)
    df_w = num / den if den > 0 else max(len(c) + len(t) - 2, 1)
    t_crit = stats.t.ppf(1 - alpha / 2, df_w)
    diff = m_t - m_c
    return float(p_value), m_c, m_t, diff - t_crit * se, diff + t_crit * se


def _log_transform_t(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    return _welch_t(np.log1p(c), np.log1p(t), alpha)


def _negative_binomial_test(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    try:
        import statsmodels.api as sm

        y = np.concatenate([c, t])
        g = np.array([0] * len(c) + [1] * len(t))
        X = sm.add_constant(g)
        model = sm.GLM(y, X, family=sm.families.NegativeBinomial())
        fit = model.fit()
        p_value = float(fit.pvalues[1])
        if not np.isfinite(p_value):
            raise ValueError("GLM p_value is NaN/inf; falling back to bootstrap")
        m_c, m_t = float(c.mean()), float(t.mean())
        diff = m_t - m_c
        se = float(fit.bse[1]) if len(fit.bse) > 1 else 0.0
        z = stats.norm.ppf(1 - alpha / 2)
        return p_value, m_c, m_t, diff - z * se, diff + z * se
    except Exception:
        p_value, lo, hi = _bootstrap_diff_ci(c, t, alpha)
        m_c, m_t = float(c.mean()), float(t.mean())
        return p_value, m_c, m_t, lo, hi


def _delta_ratio_test(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    m_c, m_t = float(c.mean()), float(t.mean())
    v_c = float(c.var(ddof=1)) / max(len(c), 1)
    v_t = float(t.var(ddof=1)) / max(len(t), 1)
    diff = m_t - m_c
    se = np.sqrt(v_c + v_t)
    z = diff / se if se > 0 else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return p_value, m_c, m_t, diff - z_crit * se, diff + z_crit * se


def _bootstrap_ratio(c: np.ndarray, t: np.ndarray, alpha: float) -> Tuple[float, float, float, float, float]:
    p_value, lo, hi = _bootstrap_diff_ci(c, t, alpha)
    return p_value, float(c.mean()), float(t.mean()), lo, hi


def run_inference_test(
    c: np.ndarray,
    t: np.ndarray,
    *,
    inference_type: str,
    test_method: str,
    alpha: float = 0.05,
    metric_name: str = "",
    core_type_hint: str = "",
) -> InferenceResult:
    c = np.asarray(c, dtype=float)
    t = np.asarray(t, dtype=float)
    if inference_type not in INFERENCE_METHOD_MAP:
        inference_type, dst = detect_inference_type(np.concatenate([c, t]), metric_name, core_type_hint=core_type_hint)
    else:
        dst = _distribution_stats(np.concatenate([c, t]))

    cfg = INFERENCE_METHOD_MAP[inference_type]
    recommended = cfg["default"]
    if test_method not in cfg["methods"]:
        test_method = recommended

    is_prop = inference_type == "proportion"

    if test_method == "proportion_z":
        p_value, val_c, val_t, ci_lo, ci_hi = _proportion_z_test(c, t, alpha)
    elif test_method == "fisher_exact":
        p_value, val_c, val_t, ci_lo, ci_hi = _fisher_exact(c, t, alpha)
    elif test_method == "bayesian_beta_binomial":
        p_value, val_c, val_t, ci_lo, ci_hi = _bayesian_beta_binomial(c, t, alpha)
    elif test_method == "welch_t":
        p_value, val_c, val_t, ci_lo, ci_hi = _welch_t(c, t, alpha)
    elif test_method == "bootstrap_t":
        p_value, ci_lo, ci_hi = _bootstrap_diff_ci(c, t, alpha)
        val_c, val_t = float(c.mean()), float(t.mean())
    elif test_method == "mann_whitney":
        res = stats.mannwhitneyu(c, t, alternative="two-sided")
        p_value = float(res.pvalue)
        val_c, val_t = float(c.mean()), float(t.mean())
        p_value_b, ci_lo, ci_hi = _bootstrap_diff_ci(c, t, alpha)
        _ = p_value_b
    elif test_method == "permutation":
        p_value, ci_lo, ci_hi = _permutation_test(c, t, alpha)
        val_c, val_t = float(c.mean()), float(t.mean())
    elif test_method == "log_transform_t":
        p_value, _, _, ci_lo, ci_hi = _log_transform_t(c, t, alpha)
        val_c, val_t = float(c.mean()), float(t.mean())
    elif test_method == "negative_binomial":
        p_value, val_c, val_t, ci_lo, ci_hi = _negative_binomial_test(c, t, alpha)
    elif test_method == "delta_ratio":
        p_value, val_c, val_t, ci_lo, ci_hi = _delta_ratio_test(c, t, alpha)
    elif test_method == "bootstrap_ratio":
        p_value, val_c, val_t, ci_lo, ci_hi = _bootstrap_ratio(c, t, alpha)
    elif test_method == "brunner_munzel":
        brunner_failed = False
        try:
            res = stats.brunnermunzel(c, t, alternative="two-sided")
            p_value = float(res.pvalue)
            if not np.isfinite(p_value):
                raise ValueError("brunnermunzel returned NaN p_value")
        except Exception:
            brunner_failed = True
            p_value, ci_lo, ci_hi = _bootstrap_diff_ci(c, t, alpha)
        val_c, val_t = float(c.mean()), float(t.mean())
        if brunner_failed:
            pass  # ci_lo/ci_hi already set above
        else:
            _, ci_lo, ci_hi = _bootstrap_diff_ci(c, t, alpha)
    elif test_method == "wilcoxon":
        res = stats.ranksums(c, t)
        p_value = float(res.pvalue)
        val_c, val_t = float(c.mean()), float(t.mean())
        _, ci_lo, ci_hi = _bootstrap_diff_ci(c, t, alpha)
    else:
        p_value, val_c, val_t, ci_lo, ci_hi = _welch_t(c, t, alpha)

    if is_prop:
        c_lo, c_hi = _group_mean_ci(c, alpha)[1:]
        t_lo, t_hi = _group_mean_ci(t, alpha)[1:]
        display_c, display_t = val_c * 100, val_t * 100
        ci_lo_pp, ci_hi_pp = ci_lo * 100, ci_hi * 100
        c_ci = (c_lo * 100, c_hi * 100)
        t_ci = (t_lo * 100, t_hi * 100)
    else:
        display_c, display_t = val_c, val_t
        ci_lo_pp, ci_hi_pp = ci_lo, ci_hi
        c_ci = _group_mean_ci(c, alpha)[1:]
        t_ci = _group_mean_ci(t, alpha)[1:]

    stat, stat_label, se, effect, effect_label = _compute_test_diagnostics(
        c, t, test_method=test_method, is_proportion=is_prop, alpha=alpha
    )

    return InferenceResult(
        p_value=p_value,
        control_value=display_c,
        treatment_value=display_t,
        ci_low=ci_lo_pp,
        ci_high=ci_hi_pp,
        is_proportion=is_prop,
        inference_type=inference_type,
        inference_type_label=cfg["label"],
        test_method=test_method,
        test_method_label=cfg["methods"][test_method],
        recommended_method=recommended,
        recommended_method_label=cfg["methods"][recommended],
        detection_summary=format_detection_summary(inference_type, dst),
        control_ci_low=c_ci[0],
        control_ci_high=c_ci[1],
        treatment_ci_low=t_ci[0],
        treatment_ci_high=t_ci[1],
        test_statistic=stat,
        test_statistic_label=stat_label,
        std_error=se,
        effect_size=effect,
        effect_size_label=effect_label,
    )


def auto_inference_and_test(
    c: np.ndarray,
    t: np.ndarray,
    *,
    metric_name: str,
    core_type_hint: str,
    alpha: float,
    inference_type: Optional[str] = None,
    test_method: Optional[str] = None,
) -> InferenceResult:
    detected_type, _ = detect_inference_type(
        np.concatenate([c, t]), metric_name, core_type_hint=core_type_hint
    )
    use_type = inference_type or detected_type
    use_method = test_method or recommend_method(use_type)
    return run_inference_test(
        c,
        t,
        inference_type=use_type,
        test_method=use_method,
        alpha=alpha,
        metric_name=metric_name,
        core_type_hint=core_type_hint,
    )


def check_robustness(
    c: np.ndarray,
    t: np.ndarray,
    primary_result,  # InferenceResult
    alpha: float = 0.05,
) -> Tuple[str, str]:
    """Bootstrap 稳健性检查：对比参数检验与 Bootstrap 的结论是否一致。

    Returns:
        (icon, message): 图标和描述文字的元组
    """
    boot_p, boot_lo, boot_hi = _bootstrap_diff_ci(c, t, alpha, n_boot=4000, seed=42)

    primary_sig = bool(primary_result.p_value < alpha)
    boot_sig = bool(boot_p < alpha)

    primary_dir = (
        "positive" if primary_result.ci_low > 0
        else ("negative" if primary_result.ci_high < 0 else "neutral")
    )
    boot_dir = (
        "positive" if boot_lo > 0
        else ("negative" if boot_hi < 0 else "neutral")
    )

    if primary_sig == boot_sig and primary_dir == boot_dir:
        return (
            "通过",
            f"Bootstrap 与参数检验一致（Bootstrap p={boot_p:.4f}，"
            f"CI [{boot_lo:.4f}, {boot_hi:.4f}]）",
        )
    elif primary_sig and not boot_sig:
        return (
            "存疑",
            f"参数检验显著但 Bootstrap 不显著（Bootstrap p={boot_p:.4f}），建议保守决策",
        )
    elif not primary_sig and boot_sig:
        return (
            "存疑",
            f"Bootstrap 显著但参数检验不显著（Bootstrap p={boot_p:.4f}），建议检查数据分布",
        )
    else:
        return (
            "存疑",
            f"两种方法效应方向相反（Bootstrap CI [{boot_lo:.4f}, {boot_hi:.4f}]），可能存在异常值",
        )


def cuped_adjust(
    ctrl_y: np.ndarray,
    treat_y: np.ndarray,
    ctrl_pre: np.ndarray,
    treat_pre: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """CUPED 方差缩减：用实验前指标调整实验后指标。

    Returns:
        (adjusted_ctrl, adjusted_treat, variance_reduction_pct)
    """
    # 合并计算协方差 θ = Cov(Y, X_pre) / Var(X_pre)
    all_y = np.concatenate([ctrl_y, treat_y])
    all_pre = np.concatenate([ctrl_pre, treat_pre])
    # 中心化
    pre_mean = float(np.mean(all_pre))
    pre_var = float(np.var(all_pre, ddof=1)) if len(all_pre) > 1 else 1.0
    if pre_var < 1e-12:
        return ctrl_y.copy(), treat_y.copy(), 0.0

    cov = float(np.cov(all_y, all_pre, ddof=1)[0, 1]) if len(all_y) > 1 else 0.0
    theta = cov / pre_var

    ctrl_adj = ctrl_y.astype(float).copy() - theta * (ctrl_pre.astype(float) - pre_mean)
    treat_adj = treat_y.astype(float).copy() - theta * (treat_pre.astype(float) - pre_mean)

    # 方差缩减百分比
    var_orig = float(np.var(all_y, ddof=1)) if len(all_y) > 1 else 1.0
    all_adj = np.concatenate([ctrl_adj, treat_adj])
    var_adj = float(np.var(all_adj, ddof=1)) if len(all_adj) > 1 else 1.0
    reduction = max(0.0, min(100.0, (1.0 - var_adj / max(var_orig, 1e-12)) * 100.0))

    return ctrl_adj, treat_adj, reduction


def cuped_equivalent_sample(n: int, variance_reduction_pct: float) -> int:
    """计算 CUPED 调整后的等效样本量。"""
    if variance_reduction_pct <= 0:
        return n
    return int(round(n / (1.0 - variance_reduction_pct / 100.0)))
