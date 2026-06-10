"""AA 测试：验证分流与各组基线一致性。"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from aa_diagnostic import (
    analyze_split_algorithm_design,
    apply_bad_split_pattern,
    compare_aa_units_same_data,
    compare_hash_vs_round_robin_same_data,
    generate_split_code_snippet,
    get_fix_snippet_meta,
    run_aa_failure_diagnostics,
)
from ab_stats import calc_total_sample, core_metric_column
from ab_simulation import CORE_METRIC_BASELINES
from ab_transition import get_formal_split_result
from splitting import (
    default_ratios,
    hash_assign,
    make_unit_values,
    normalize_ratios,
    simulate_strata,
    split_result_payload,
    stratum_dimension_labels,
    format_stratified_summary,
    read_stratified_from_split,
    render_aa_regenerate_stratified_config,
    variant_labels,
)

ALPHA = 0.05
DEFAULT_ATTRS = ["新用户比例", "设备类型", "渠道来源"]

AA_SPLIT_USE_SAVED_SIM = (
    "AA 测试将直接使用随机分流生成的用户列表及其分组结果，可精确验证该分组是否均匀。"
)
AA_SPLIT_USE_SAVED_REAL = (
    "AA 测试将直接使用随机分流中上传的最新的用户列表及其分组结果，"
    "可精确验证该分组是否均匀。"
)
AA_SPLIT_REGENERATE = (
    "AA 测试每次会重新生成虚拟用户并重新分流，用于观察算法的统计均匀性"
    "（多次运行观察 p 值分布）。"
)

USER_ID_FAIL_DEVICE_PASS_MSG = (
    "用户 ID 分流导致 AA 测试失败，可能原因是用户 ID 分布不均匀或缺失。"
    "建议检查 user_id 的随机性，或增加样本量后重试。"
    "不推荐直接改用设备 ID，除非已确认用户 ID 无法修复。"
)

DIAGNOSTIC_COVARIATES = [
    {"label": "注册时间（天）", "col": "registration_days", "kind": "continuous"},
    {"label": "历史消费（元）", "col": "historical_spend", "kind": "continuous"},
    {"label": "新用户", "col": "is_new_user", "kind": "categorical"},
    {"label": "设备类型", "col": "device_type", "kind": "categorical"},
    {"label": "渠道来源", "col": "channel", "kind": "categorical"},
]

COVARIATE_BALANCE_PRESETS = [
    {"label": "会员等级", "col": "user_level", "kind": "categorical"},
    {"label": "城市", "col": "city", "kind": "categorical"},
    {"label": "用户类型", "col": "user_type", "kind": "categorical"},
    {"label": "设备类型", "col": "device_type", "kind": "categorical"},
    {"label": "渠道来源", "col": "channel", "kind": "categorical"},
    {"label": "新用户", "col": "is_new_user", "kind": "categorical"},
]


def _has_split_result() -> bool:
    return bool(get_formal_split_result().get("rows"))


def _has_csv_split_result() -> bool:
    split = get_formal_split_result()
    return bool(split.get("rows")) and split.get("data_source") == "上传 CSV"


def _generate_aa_regenerate_df(
    config: Dict[str, Any],
    n_users: int,
    seed: int,
    stratum_dimensions: Optional[List[str]],
    is_stratified: bool,
    *,
    missing_user_id_rate: float = 0.0,
) -> pd.DataFrame:
    return generate_aa_simulated_data(
        int(n_users),
        config["n_variants"],
        config["labels"],
        config["salt"],
        config["core"],
        int(seed),
        is_stratified,
        stratum_dimensions,
        ratios=config.get("ratios"),
        algorithm=config.get("algorithm", "MD5"),
        experiment_unit=config.get("experiment_unit", "user_id"),
        missing_user_id_rate=missing_user_id_rate,
    )


def _run_p_value_distribution_demo(
    config: Dict[str, Any],
    n_users: int,
    base_seed: int,
    stratum_dimensions: Optional[List[str]],
    is_stratified: bool,
    n_runs: int = 10,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i in range(n_runs):
        run_seed = int(base_seed) + i
        df = _generate_aa_regenerate_df(
            config,
            n_users,
            run_seed,
            stratum_dimensions,
            is_stratified,
        )
        uni = chi_square_uniformity(df["version"].value_counts(), config["labels"])
        records.append(
            {
                "运行": i + 1,
                "随机种子": run_seed,
                "分流均匀性 p 值": round(float(uni["p"]), 4),
            }
        )
    return records


def _render_p_value_distribution_results(records: List[Dict[str, Any]]) -> None:
    st.markdown("##### 多次运行 · p 值分布")
    df_p = pd.DataFrame(records)
    st.dataframe(df_p, use_container_width=True, hide_index=True)
    st.caption(
        f"在随机重新分流模式下，分流均匀性的 p 值会在 α={ALPHA} 附近波动；"
        "多次运行有助于理解「单次未通过」可能是随机波动。"
    )
    st.bar_chart(df_p.set_index("运行")["分流均匀性 p 值"])


def _sync_aa_variant_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """对齐 n_variants / labels / ratios，避免与随机分流结果不一致导致越界。"""
    out = dict(config)
    split = get_formal_split_result()

    if split.get("labels"):
        out["labels"] = list(split["labels"])
        out["n_variants"] = len(out["labels"])
    else:
        n_variants = int(out.get("n_variants") or 2)
        out["n_variants"] = n_variants
        out["labels"] = list(out.get("labels") or variant_labels(n_variants))

    n_variants = int(out["n_variants"])
    labels = list(out["labels"])
    if len(labels) != n_variants:
        out["labels"] = variant_labels(n_variants)
        out["n_variants"] = n_variants
        labels = list(out["labels"])

    ratios = out.get("ratios") or split.get("ratios")
    out["ratios"] = normalize_ratios(
        list(ratios) if ratios else default_ratios(n_variants),
        n_variants,
    )
    return out


def _get_aa_config() -> Optional[Dict[str, Any]]:
    core = st.session_state.get("core_metric")
    sample = st.session_state.get("sample_result")
    if not core:
        return None
    exp_design = (sample or {}).get("exp_design", "标准 AB 实验")
    n_variants = (sample or {}).get("version_count") or 2
    if exp_design == "标准 AB 实验":
        n_variants = 2
    split = get_formal_split_result()
    salt = st.session_state.get("split_experiment_salt", "ab_exp_001")
    if isinstance(salt, str):
        salt = salt.strip() or "ab_exp_001"
    n_variants = n_variants or 2
    is_stratified = bool(
        st.session_state.get("split_use_stratified", False)
        or split.get("method") == "哈希分层分流"
    )
    saved_stratified, saved_dims = read_stratified_from_split(split)
    if saved_stratified:
        is_stratified = True
    return _sync_aa_variant_config(
        {
            "core": core,
            "exp_design": exp_design,
            "n_variants": n_variants,
            "labels": split.get("labels") or variant_labels(n_variants),
            "salt": salt,
            "split_method": split.get("method", "哈希分流"),
            "ratios": split.get("ratios") or default_ratios(n_variants),
            "algorithm": split.get("algorithm", "MD5"),
            "experiment_unit": split.get("experiment_unit", "user_id"),
            "is_stratified": is_stratified,
        }
    )


def _aa_total_users_from_sample(sample: Dict[str, Any], n_variants: int) -> Optional[int]:
    n_per = sample.get("n")
    if not n_per:
        return None
    vc = n_variants if n_variants else 2
    if sample.get("exp_design") == "标准 AB 实验":
        vc = 2
    return calc_total_sample(int(n_per), int(vc))


def _aa_default_n_users(sample: Optional[Dict[str, Any]], n_variants: int) -> int:
    if sample:
        total = _aa_total_users_from_sample(sample, n_variants)
        if total:
            return max(200, min(total, 500_000))
    return 1000


def _persist_split_from_aa_df(df: pd.DataFrame, config: Dict[str, Any]) -> None:
    """将 AA 分桶结果写入 session，供「随机分流」等后续步骤复用。"""
    is_stratified = bool(config.get("is_stratified", False))
    ratios = config.get("ratios") or default_ratios(config["n_variants"])
    rows = []
    for _, row in df.iterrows():
        item: Dict[str, Any] = {
            "unit_id": str(row["unit_id"]),
            "experiment_unit": config.get("experiment_unit", "user_id"),
            "version": row["version"],
        }
        if "user_id" in df.columns:
            item["user_id"] = str(row["user_id"])
        if "stratum" in df.columns and pd.notna(row.get("stratum")):
            item["stratum"] = row["stratum"]
        rows.append(item)
    st.session_state.split_result = split_result_payload(
        rows,
        exp_design=config.get("exp_design", "标准 AB 实验"),
        labels=config["labels"],
        ratios=ratios,
        algorithm=config.get("algorithm", "MD5"),
        experiment_unit=config.get("experiment_unit", "user_id"),
        is_stratified=is_stratified,
    )
    st.session_state.formal_split_result = st.session_state.split_result


def _enrich_diagnostic_columns(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    if "registration_days" not in out.columns:
        out["registration_days"] = rng.integers(1, 365, size=n)
    if "historical_spend" not in out.columns:
        out["historical_spend"] = rng.lognormal(mean=5.0, sigma=0.8, size=n)
    return out


def generate_aa_simulated_data(
    n_users: int,
    n_variants: int,
    labels: List[str],
    salt: str,
    core: Dict[str, Any],
    seed: int,
    is_stratified: bool,
    stratum_dimensions: Optional[List[str]] = None,
    ratios: Optional[List[float]] = None,
    algorithm: str = "MD5",
    experiment_unit: str = "user_id",
    missing_user_id_rate: float = 0.0,
) -> pd.DataFrame:
    """AA：各版本分流不同，但指标与属性来自同一分布（等价于均对照）。"""
    rng = np.random.default_rng(seed)
    user_ids = np.array([f"aa_user_{i+1}" for i in range(n_users)])
    device_ids = make_unit_values(user_ids, "device_id")

    if missing_user_id_rate > 0:
        n_miss = int(round(n_users * min(1.0, max(0.0, missing_user_id_rate))))
        if n_miss > 0:
            miss_idx = rng.choice(n_users, size=min(n_miss, n_users), replace=False)
            user_ids = user_ids.copy()
            user_ids[miss_idx] = ""

    unit_values = make_unit_values(user_ids, experiment_unit)
    if experiment_unit == "user_id":
        missing_mask = np.array([str(u).strip() == "" for u in user_ids])
        if missing_mask.any():
            unit_values = unit_values.copy()
            unit_values[missing_mask] = device_ids[missing_mask]

    strata = None
    if is_stratified:
        dims = stratum_dimensions or [stratum_dimension_labels()[0]]
        strata = simulate_strata(n_users, dims, rng)

    n_variants = len(labels)
    ratios = normalize_ratios(ratios or default_ratios(n_variants), n_variants)

    idx = hash_assign(
        unit_values,
        n_variants,
        salt,
        ratios=ratios,
        algorithm=algorithm,
        experiment_unit=experiment_unit,
        strata=strata,
    )
    versions = [labels[i] for i in idx]

    if core["type"] == "比例类":
        p = core["baseline_pct"] / 100.0
        metric = rng.binomial(1, p, size=n_users).astype(float)
    else:
        metric = rng.normal(core["baseline_mean"], core["std"], size=n_users)

    # 额外核心指标（与决策指标同分布，AA 各组不应有差异）
    extra_metrics = _extra_core_metric_names()

    user_type = rng.choice(["新用户", "老用户"], size=n_users)
    device = rng.choice(["移动端", "PC端", "平板"], size=n_users)
    channel = rng.choice(["自然流量", "付费投放", "社交分享"], size=n_users)
    user_level = rng.choice(["普通", "银牌", "金牌", "钻石"], size=n_users)
    city = rng.choice(["一线城市", "新一线城市", "其他城市"], size=n_users)

    data: Dict[str, Any] = {
        "user_id": user_ids,
        "device_id": device_ids,
        "request_seq": np.arange(n_users),
        "unit_id": unit_values,
        "experiment_unit": experiment_unit,
        "version": versions,
        "core_metric_value": metric,
        "user_level": user_level,
        "city": city,
        "user_type": user_type,
        "is_new_user": user_type,
        "device_type": device,
        "channel": channel,
        "registration_days": rng.integers(1, 365, size=n_users),
        "historical_spend": rng.lognormal(5.0, 0.8, size=n_users),
    }
    for em_name in extra_metrics:
        extra_p = float(CORE_METRIC_BASELINES.get(em_name, 0.20))
        data[core_metric_column(em_name)] = rng.binomial(1, extra_p, size=n_users).astype(float)
    if strata is not None:
        data["stratum"] = strata
    return pd.DataFrame(data)


def generate_aa_from_split_result(
    df_split: pd.DataFrame,
    core: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """基于已有分流结果生成 AA 指标（同分布）。"""
    rng = np.random.default_rng(seed)
    n = len(df_split)
    if core["type"] == "比例类":
        p = core["baseline_pct"] / 100.0
        metric = rng.binomial(1, p, size=n).astype(float)
    else:
        metric = rng.normal(core["baseline_mean"], core["std"], size=n)

    out = df_split.copy()
    if "user_id" not in out.columns and "unit_id" in out.columns:
        out["user_id"] = out["unit_id"]
    if "device_id" not in out.columns and "user_id" in out.columns:
        out["device_id"] = make_unit_values(out["user_id"].astype(str).values, "device_id")
    if "request_seq" not in out.columns:
        out["request_seq"] = np.arange(len(out))
    out["core_metric_value"] = metric
    # 额外核心指标列
    extra_metrics = _extra_core_metric_names()
    for em_name in extra_metrics:
        extra_p = float(CORE_METRIC_BASELINES.get(em_name, 0.20))
        out[core_metric_column(em_name)] = rng.binomial(1, extra_p, size=n).astype(float)
    if "is_new_user" not in out.columns:
        is_new = rng.random(n) < 0.35
        out["is_new_user"] = np.where(is_new, "新用户", "老用户")
    if "device_type" not in out.columns:
        out["device_type"] = rng.choice(["移动端", "PC端"], size=n)
    if "channel" not in out.columns:
        out["channel"] = rng.choice(["自然流量", "付费投放", "社交分享"], size=n)
    if "user_level" not in out.columns:
        out["user_level"] = rng.choice(["普通", "银牌", "金牌", "钻石"], size=n)
    if "city" not in out.columns:
        out["city"] = rng.choice(["一线城市", "新一线城市", "其他城市"], size=n)
    if "user_type" not in out.columns and "is_new_user" in out.columns:
        out["user_type"] = out["is_new_user"]
    return _enrich_diagnostic_columns(out, rng)


def chi_square_uniformity(counts: pd.Series, labels: List[str]) -> Dict[str, Any]:
    observed = counts.reindex(labels, fill_value=0).values.astype(float)
    n = observed.sum()
    k = len(labels)
    expected = np.full(k, n / k)
    chi2, p = stats.chisquare(observed, expected)
    df = k - 1
    return {
        "chi2": float(chi2),
        "df": int(df),
        "p": float(p),
        "observed": observed,
        "expected": expected,
        "labels": labels,
        "pass": p >= ALPHA,
    }


def test_core_metric_aa(
    df: pd.DataFrame, core: Dict[str, Any], labels: List[str], metric_col: str = "core_metric_value"
) -> Dict[str, Any]:
    groups = [df.loc[df["version"] == lb, metric_col].values for lb in labels]
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        return {
            "test_name": "无法检验（单组）",
            "stat": 0.0,
            "p": 1.0,
            "rates": [df[df["version"] == lb][metric_col].mean()
                      if len(df[df["version"] == lb]) > 0 else 0.0 for lb in labels],
            "cis": [(0.0, 0.0) for _ in labels],
            "labels": labels,
            "metric_type": core["type"],
            "metric_name": core.get("name", "核心指标"),
            "pass": False,
            "error": "所有用户在同一变体组，无法比较。请确保 API 分流正确分配到多个变体。",
        }

    if core["type"] == "比例类":
        table = []
        for lb in labels:
            sub = df[df["version"] == lb][metric_col]
            conv = int(sub.sum())
            n = len(sub)
            table.append([conv, n - conv])
        table = np.array(table)
        chi2, p, _, _ = stats.chi2_contingency(table)
        rates = []
        cis = []
        for lb in labels:
            sub = df[df["version"] == lb][metric_col]
            n = len(sub)
            rate = sub.mean() if n else 0.0
            rates.append(rate)
            if n > 0:
                se = np.sqrt(rate * (1 - rate) / n)
                cis.append((max(0, rate - 1.96 * se), min(1, rate + 1.96 * se)))
            else:
                cis.append((0.0, 0.0))
        test_name = "卡方检验（转化率）"
        stat_val = float(chi2)
    else:
        if len(groups) < 2:
            p = 1.0
            stat_val = 0.0
        elif len(groups) == 2:
            stat_val, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            stat_val = float(stat_val)
            p = float(p)
        else:
            stat_val, p = stats.f_oneway(*groups)
            stat_val = float(stat_val)
            p = float(p)
        test_name = "方差分析 / t 检验（连续型）"
        rates = [float(np.mean(g)) if len(g) else 0.0 for g in groups]
        cis = []
        for g in groups:
            if len(g) > 1:
                se = stats.sem(g)
                m = np.mean(g)
                cis.append((m - 1.96 * se, m + 1.96 * se))
            else:
                cis.append((0.0, 0.0))

    return {
        "test_name": test_name,
        "stat": stat_val,
        "p": float(p),
        "rates": rates,
        "cis": cis,
        "labels": labels,
        "metric_type": core["type"],
        "metric_name": core.get("name", "核心指标"),
        "pass": p >= ALPHA,
    }


def test_attribute_balance(
    df: pd.DataFrame, attr_col: str, labels: List[str]
) -> Dict[str, Any]:
    sub = df[[attr_col, "version"]].dropna()
    if sub[attr_col].nunique() < 2:
        return {"attr": attr_col, "skip": True, "reason": "类别不足"}
    cross = pd.crosstab(sub["version"], sub[attr_col])
    cross = cross.reindex(labels, fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(cross.values)
    return {
        "attr": attr_col,
        "p": float(p),
        "chi2": float(chi2),
        "cross": cross,
        "pass": p >= ALPHA,
        "skip": False,
    }


def run_aa_test(
    mode: str,
    config: Dict[str, Any],
    n_users: int,
    seed: int,
    stratum_dimensions: Optional[List[str]],
    real_days: int,
    progress_callback,
    missing_user_id_rate: float = 0.0,
) -> pd.DataFrame:
    labels = config["labels"]
    n_variants = config["n_variants"]
    salt = config["salt"]
    core = config["core"]
    is_stratified = bool(config.get("is_stratified", False))

    if mode == "真实小流量模式（模拟生产）":
        steps = max(10, real_days * 10)
        chunk = max(1, n_users // steps)
        frames = []
        collected = 0
        for s in range(steps):
            progress_callback((s + 1) / steps, f"收集中… 已累计约 {min(collected, n_users):,} 样本")
            this_n = min(chunk, n_users - collected)
            if this_n <= 0:
                break
            part = generate_aa_simulated_data(
                this_n,
                n_variants,
                labels,
                salt,
                core,
                seed + s,
                is_stratified,
                stratum_dimensions,
                ratios=config.get("ratios"),
                algorithm=config.get("algorithm", "MD5"),
                experiment_unit=config.get("experiment_unit", "user_id"),
                missing_user_id_rate=missing_user_id_rate,
            )
            frames.append(part)
            collected += this_n
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    progress_callback(1.0, "模拟数据生成完成")
    return generate_aa_simulated_data(
        n_users,
        n_variants,
        labels,
        salt,
        core,
        seed,
        is_stratified,
        stratum_dimensions,
        ratios=config.get("ratios"),
        algorithm=config.get("algorithm", "MD5"),
        experiment_unit=config.get("experiment_unit", "user_id"),
        missing_user_id_rate=missing_user_id_rate,
    )


def aa_report_passed(report: Dict[str, Any]) -> bool:
    if not report["uniformity"]["pass"]:
        return False
    for ct in report.get("core_tests", [report.get("core_test", {})]):
        if ct and not ct.get("pass"):
            return False
    for ar in report["attr_results"]:
        if not ar.get("skip") and not ar.get("pass"):
            return False
    return True


def test_covariate_across_versions(
    df: pd.DataFrame, col: str, kind: str, labels: List[str]
) -> Dict[str, Any]:
    display = col
    for item in DIAGNOSTIC_COVARIATES + COVARIATE_BALANCE_PRESETS:
        if item["col"] == col:
            display = item["label"]
            break

    if col not in df.columns:
        return {"attr": display, "col": col, "skip": True, "reason": "列不存在"}

    sub = df[[col, "version"]].dropna()
    if len(sub) < 10:
        return {"attr": display, "col": col, "skip": True, "reason": "样本过少"}

    if kind == "continuous":
        groups = [
            sub.loc[sub["version"] == lb, col].astype(float).values for lb in labels
        ]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            return {"attr": display, "col": col, "skip": True, "reason": "组数不足"}
        if len(groups) == 2:
            stat_val, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
            test_name = "t 检验"
        else:
            stat_val, p = stats.f_oneway(*groups)
            test_name = "方差分析"
        group_stats = []
        for lb in labels:
            g = sub.loc[sub["version"] == lb, col].astype(float)
            group_stats.append(
                {"版本": lb, "均值": float(g.mean()) if len(g) else 0.0, "n": len(g)}
            )
        return {
            "attr": display,
            "col": col,
            "kind": kind,
            "test_name": test_name,
            "stat": float(stat_val),
            "p": float(p),
            "pass": float(p) >= ALPHA,
            "skip": False,
            "group_stats": group_stats,
        }

    if sub[col].nunique() < 2:
        return {"attr": display, "col": col, "skip": True, "reason": "类别不足"}
    cross = pd.crosstab(sub["version"], sub[col])
    cross = cross.reindex(labels, fill_value=0)
    chi2, p, _, _ = stats.chi2_contingency(cross.values)
    return {
        "attr": display,
        "col": col,
        "kind": kind,
        "test_name": "卡方检验",
        "stat": float(chi2),
        "p": float(p),
        "pass": float(p) >= ALPHA,
        "skip": False,
        "cross": cross,
    }


def run_covariate_diagnostics(df: pd.DataFrame, labels: List[str]) -> List[Dict[str, Any]]:
    results = []
    for spec in DIAGNOSTIC_COVARIATES:
        if spec["col"] in df.columns:
            results.append(
                test_covariate_across_versions(
                    df, spec["col"], spec["kind"], labels
                )
            )
    for col in st.session_state.get("aa_custom_attr_cols", []):
        if col in df.columns and col not in {s["col"] for s in DIAGNOSTIC_COVARIATES}:
            kind = (
                "continuous"
                if pd.api.types.is_numeric_dtype(df[col])
                else "categorical"
            )
            results.append(
                test_covariate_across_versions(df, col, kind, labels)
            )
    return results


def _aa_dataframe_from_events(events_df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """从实时事件表构建 AA 测试所需的 DataFrame。

    事件表列: user_id, variant, event_name, event_value, timestamp
    输出列: user_id, version, metric_value, core_metric_value[, 其他指标列]
    """
    if events_df.empty:
        return pd.DataFrame(columns=["user_id", "version", "metric_value", "core_metric_value"])

    core_name = (config.get("core") or {}).get("name", "")
    # 透视：每个 user_id + variant 一行，各 event_name 作为列
    pivot = events_df.pivot_table(
        index=["user_id", "variant"],
        columns="event_name",
        values="event_value",
        aggfunc="mean",
    ).reset_index()
    # AA 测试代码统一用 version 列名
    pivot = pivot.rename(columns={"variant": "version"})

    # 确定 metric_value 列（AA 测试还需要 core_metric_value）
    if core_name and core_name in pivot.columns:
        pivot = pivot.rename(columns={core_name: "metric_value"})
        pivot["core_metric_value"] = pivot["metric_value"]
    elif "metric_value" not in pivot.columns:
        # 取第一个非索引列作为 metric_value
        other_cols = [c for c in pivot.columns if c not in ("user_id", "version")]
        if other_cols:
            pivot = pivot.rename(columns={other_cols[0]: "metric_value"})
            pivot["core_metric_value"] = pivot["metric_value"]
        else:
            pivot["metric_value"] = 0
            pivot["core_metric_value"] = 0

    # 填补缺失值
    for col in pivot.columns:
        if col not in ("user_id", "version") and pivot[col].dtype in ("float64", "int64"):
            pivot[col] = pivot[col].fillna(0)

    return pivot


def _extra_core_metric_names() -> List[str]:
    """除决策指标外的其他核心指标名。"""
    core_list = st.session_state.get("core_metrics_list") or []
    decision_name = (st.session_state.get("core_metric") or {}).get("name", "")
    return [n for n in core_list if n and n != decision_name]


def _is_real_csv_aa_mode(is_sim_mode: bool, use_split: bool) -> bool:
    return (not is_sim_mode) and use_split and _has_csv_split_result()


def _covariate_specs_from_session(
    df: pd.DataFrame, *, real_csv_only: bool = True, is_real_csv: bool = False
) -> List[Dict[str, Any]]:
    """根据用户填写的自定义属性列名构建协变量检验规格（真实 CSV 小流量）。"""
    if real_csv_only and not is_real_csv:
        return []

    specs: List[Dict[str, Any]] = []
    for col in st.session_state.get("aa_custom_attr_cols", []):
        kind = "categorical"
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            kind = "continuous"
        specs.append({"label": col, "col": col, "kind": kind})
    return specs


def run_covariate_balance_checks(
    df: pd.DataFrame, specs: List[Dict[str, Any]], labels: List[str]
) -> List[Dict[str, Any]]:
    results = []
    for spec in specs:
        col = spec["col"]
        if col not in df.columns:
            results.append(
                {
                    "attr": spec.get("label", col),
                    "col": col,
                    "skip": True,
                    "reason": "列不存在于当前数据",
                }
            )
            continue
        results.append(
            test_covariate_across_versions(df, col, spec["kind"], labels)
        )
    return results


def covariate_balance_all_pass(results: List[Dict[str, Any]]) -> bool:
    for r in results:
        if not r.get("skip") and not r.get("pass"):
            return False
    return True


def build_aa_report(
    df: pd.DataFrame,
    config: Dict[str, Any],
    *,
    unit_comparison: Optional[Dict[str, Any]] = None,
    covariate_diagnostics: Optional[List[Dict[str, Any]]] = None,
    covariate_balance: Optional[List[Dict[str, Any]]] = None,
    covariate_enabled: bool = False,
    failure_assistant: Optional[Dict[str, Any]] = None,
    split_algorithm_audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    labels = config["labels"]
    core = config["core"]

    counts = df["version"].value_counts()
    uniformity = chi_square_uniformity(counts, labels)

    # 检验所有核心指标
    core_list = st.session_state.get("core_metrics_list") or []
    core_tests = []
    decision_name = core.get("name", "")
    for m_name in core_list:
        col = "core_metric_value" if m_name == decision_name else core_metric_column(m_name)
        if col not in df.columns:
            continue
        mc = dict(core) if m_name == decision_name else {"type": "比例类", "name": m_name}
        result = test_core_metric_aa(df, mc, labels, metric_col=col)
        core_tests.append(result)
    if not core_tests:
        core_tests = [test_core_metric_aa(df, core, labels)]  # 兜底

    if covariate_balance is None:
        covariate_balance = (
            run_covariate_balance_checks(
                df, _covariate_specs_from_session(df), labels
            )
            if covariate_enabled
            else []
        )

    return {
        "df": df,
        "uniformity": uniformity,
        "core_test": core_tests[0] if core_tests else {},
        "core_tests": core_tests,
        "attr_results": covariate_balance,
        "covariate_balance": covariate_balance,
        "config": config,
        "experiment_unit": config.get("experiment_unit", "user_id"),
        "unit_comparison": unit_comparison or {},
        "covariate_diagnostics": covariate_diagnostics or [],
        "failure_assistant": failure_assistant,
        "split_algorithm_audit": split_algorithm_audit,
        "covariate_enabled": covariate_enabled,
        "overall_pass": aa_report_passed(
            {
                "uniformity": uniformity,
                "core_test": core_tests[0] if core_tests else {},
                "core_tests": core_tests,
                "attr_results": [],
            }
        ),
        "covariate_balance_pass": (
            covariate_balance_all_pass(covariate_balance)
            if covariate_enabled
            else True
        ),
    }


def _warn_if_fail(p: float, reasons: List[str]):
    if p < ALPHA:
        st.warning(
            f"⚠️ p = {p:.4f} < {ALPHA}，可能原因："
            + "；".join(reasons)
        )


def _render_compact_aa_summary(report: Dict[str, Any], title: str):
    """对比实验中展示精简版 AA 报告（区块 1 + 2）。"""
    labels = report["config"]["labels"]
    st.markdown(f"#### {title}")
    u = report["uniformity"]
    ct = report["core_test"]
    c1, c2 = st.columns(2)
    c1.metric("样本量均匀性", f"p = {u['p']:.4f}", "通过" if u["pass"] else "未通过")
    c2.metric("核心指标一致性", f"p = {ct['p']:.4f}", "通过" if ct["pass"] else "未通过")
    ratio_parts = []
    for i, lb in enumerate(labels):
        cnt = int(u["observed"][i])
        ratio_parts.append(f"{lb} {cnt:,}")
    st.caption("各组人数：" + " · ".join(ratio_parts))


def _render_compare_experiment(report: Dict[str, Any]):
    comp = report.get("unit_comparison") or {}
    comp_type = comp.get("type", "user_id_vs_device_id")

    if comp_type == "hash_vs_round_robin":
        _render_hash_vs_round_robin_comparison(comp, report)
        return

    _render_unit_id_vs_device_comparison(comp, report)


def _render_unit_id_vs_device_comparison(comp: Dict[str, Any], report: Dict[str, Any]):
    if "user_id" not in comp or "device_id" not in comp:
        return

    uid_pass = comp["user_id"]["passed"]
    did_pass = comp["device_id"]["passed"]
    current = report.get("experiment_unit", "user_id")
    same_data = comp.get("same_data", False)

    title = "对比实验：同一份数据 · user_id vs device_id"
    if same_data:
        st.markdown(f"### {title}")
        st.caption("指标与属性保持不变，仅更换哈希实验单位重新分桶。")
        if "agreement_rate" in comp:
            st.metric("两单位分流版本一致率", f"{comp['agreement_rate'] * 100:.1f}%")
    else:
        st.markdown(f"### {title}")

    if not uid_pass and did_pass:
        st.error(USER_ID_FAIL_DEVICE_PASS_MSG)
    elif uid_pass and not did_pass:
        st.info("当前对比：用户 ID 通过、设备 ID 未通过，请结合业务含义解读。")

    c1, c2 = st.columns(2)
    c1.metric("用户 ID 分流 AA", "通过" if uid_pass else "未通过")
    c2.metric("设备 ID 分流 AA", "通过" if did_pass else "未通过")
    st.caption(f"当前报告实验单位：**{current}**")

    for line in comp.get("explanation", []):
        st.markdown(line)

    if same_data:
        with st.expander("各组样本量（user_id 分流）", expanded=False):
            ru = comp["user_id"]["report"]["uniformity"]
            labels = comp["user_id"]["report"]["config"]["labels"]
            for i, lb in enumerate(labels):
                st.write(f"- **{lb}**：{int(ru['observed'][i]):,} 人")
        with st.expander("各组样本量（device_id 分流）", expanded=False):
            rd = comp["device_id"]["report"]["uniformity"]
            labels = comp["device_id"]["report"]["config"]["labels"]
            for i, lb in enumerate(labels):
                st.write(f"- **{lb}**：{int(rd['observed'][i]):,} 人")


def _render_hash_vs_round_robin_comparison(comp: Dict[str, Any], report: Dict[str, Any]):
    st.markdown("### 对比实验：正确哈希 vs 按请求顺序轮询")
    st.caption(
        "同一份用户数据与指标，仅更换分流算法。用于理解「AA 通过」≠「分流正确」。"
    )

    hash_pass = comp["hash"]["passed"]
    rr_pass = comp["round_robin"]["passed"]
    c1, c2 = st.columns(2)
    c1.metric("正确 user_id 哈希", "✅ 通过" if hash_pass else "❌ 未通过")
    c2.metric("按请求顺序轮询", "✅ 通过" if rr_pass else "❌ 未通过")

    if hash_pass and rr_pass:
        st.warning(
            "两份报告都可能显示「通过」——这正说明了为什么不能仅凭 AA 结果判断分流是否正确。"
        )

    st.markdown("#### 两份 AA 报告摘要")
    col_a, col_b = st.columns(2)
    with col_a:
        _render_compact_aa_summary(comp["hash"]["report"], "正确哈希分流")
    with col_b:
        _render_compact_aa_summary(comp["round_robin"]["report"], "按序轮询分流")

    st.markdown("#### 为什么轮询是错误的？")
    for line in comp.get("explanation", []):
        st.markdown(line)

    temporal = comp.get("temporal_analysis") or {}
    if not temporal.get("skip") and temporal.get("rows"):
        with st.expander("轮询分流：不同时段各版本指标对比", expanded=bool(temporal.get("spread_notes"))):
            st.dataframe(
                pd.DataFrame(temporal["rows"]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("轮询按到达顺序分桶，若流量属性或指标随时间变化，组间会出现隐性差异。")

    cov_rr = comp.get("covariate_round_robin") or []
    failed = [d for d in cov_rr if not d.get("skip") and not d.get("pass")]
    if failed:
        st.markdown("#### 轮询分流的协变量失衡")
        for d in failed:
            test_label = d.get("test_name", "卡方检验")
            st.error(
                f"❌ **{d['attr']}**：{test_label} p = **{d['p']:.4f}** — 组间分布不均"
            )
            if d.get("kind") == "categorical" and "cross" in d:
                st.dataframe(d["cross"], use_container_width=True)


def _render_covariate_balance_block(report: Dict[str, Any]):
    results = report.get("covariate_balance") or []
    if not report.get("covariate_enabled"):
        st.caption(
            "未配置协变量检验。上传 CSV 做真实小流量时，在上方填写属性列名后重新运行 AA 测试。"
        )
        return
    if not results:
        st.caption("已配置协变量列名，但当前数据中未找到对应列，请检查列名是否与 CSV 一致。")
        return

    uniformity_pass = report["uniformity"]["pass"]
    core_pass = report["core_test"]["pass"]
    balance_pass = report.get("covariate_balance_pass", covariate_balance_all_pass(results))

    for d in results:
        if d.get("skip"):
            st.caption(f"**{d['attr']}**：{d.get('reason', '跳过')}")
            continue
        test_label = d.get("test_name", "卡方检验")
        if d["pass"]:
            st.success(f"✅ **{d['attr']}**：{test_label} p = {d['p']:.4f} — 组间分布均衡")
        else:
            st.error(
                f"❌ **{d['attr']}**：{test_label} p = **{d['p']:.4f}** — 组间分布不均"
            )
        if d.get("kind") == "categorical" and "cross" in d and not d["pass"]:
            with st.expander(f"查看 {d['attr']} 交叉表"):
                st.dataframe(d["cross"], use_container_width=True)
        elif d.get("kind") == "continuous" and d.get("group_stats") and not d["pass"]:
            with st.expander(f"查看 {d['attr']} 各组均值"):
                st.dataframe(
                    pd.DataFrame(d["group_stats"]),
                    use_container_width=True,
                    hide_index=True,
                )

    if not balance_pass:
        if uniformity_pass and core_pass:
            st.warning(
                "**结论**：虽然样本量和核心指标通过 AA 测试，但关键协变量在组间不平衡，"
                "分流可能存在问题。建议检查分流单位是否正确，或启用分层分流后重新验证。"
            )
        else:
            st.warning(
                "**结论**：协变量在组间分布不均，会削弱实验结论的可信度。"
                "请检查分流单位、盐值配置，或考虑分层分流。"
            )
    elif balance_pass and len([r for r in results if not r.get("skip")]) > 0:
        st.success("所选协变量在组间分布均衡，组间可比性良好。")


def _render_unit_comparison(report: Dict[str, Any]):
    _render_compare_experiment(report)


def _render_failure_assistant(report: Dict[str, Any]):
    assistant = report.get("failure_assistant")
    if not assistant:
        return

    st.markdown("##### 诊断助手")
    st.caption("AA 未通过时自动检测 user_id 质量、时序模式与哈希桶配置。")

    missing = assistant.get("missing") or {}
    if not missing.get("skip"):
        st.caption("**user_id 缺失率**")
        st.metric("总体缺失率", f"{missing.get('missing_rate_pct', 0):.2f}%")
        if missing.get("by_version"):
            st.dataframe(
                pd.DataFrame(missing["by_version"]),
                use_container_width=True,
                hide_index=True,
            )
        if missing.get("issue"):
            pct = missing["missing_rate_pct"]
            st.warning(
                f"检测到 **{pct:.1f}%** 的请求 user_id 为空或无效，"
                "建议使用 **device_id fallback** 或在登录完成后再分流。"
            )

    autocorr = assistant.get("autocorr") or {}
    if not autocorr.get("skip"):
        st.caption("**user_id 时序自相关**")
        ac1, ac2 = st.columns(2)
        m_ac = autocorr.get("missing_autocorr")
        u_ac = autocorr.get("user_id_autocorr")
        ac1.metric("缺失标记 lag-1 自相关", f"{m_ac:.3f}" if m_ac is not None else "—")
        ac2.metric("有效 user_id lag-1 自相关", f"{u_ac:.3f}" if u_ac is not None else "—")
        for note in autocorr.get("notes", []):
            st.info(note)

    bucket_cfg = assistant.get("bucket_cfg") or {}
    st.caption("**哈希桶区间配置**")
    st.caption(
        f"总桶数 **{bucket_cfg.get('hash_buckets', 10000)}** · "
        f"算法 **{bucket_cfg.get('algorithm')}** · 盐值 `{bucket_cfg.get('salt')}`"
    )
    if bucket_cfg.get("intervals"):
        st.dataframe(
            pd.DataFrame(bucket_cfg["intervals"]),
            use_container_width=True,
            hide_index=True,
        )
    for msg in bucket_cfg.get("issues", []):
        st.error(msg)

    algo = assistant.get("algorithm_design") or {}
    if not algo.get("skip"):
        st.markdown("#### 分流算法设计（user_id 哈希 vs 请求顺序）")
        m1, m2, m3 = st.columns(3)
        ha = algo.get("hash_agreement")
        m1.metric(
            "与 user_id 哈希一致率",
            f"{ha * 100:.1f}%" if ha is not None else "—",
            help="应接近 100%；过低说明生产分流未按本平台规则计算。",
        )
        m2.metric("与「按序轮询」吻合度", f"{algo.get('round_robin_agreement', 0) * 100:.1f}%")
        vac = algo.get("version_autocorr")
        m3.metric("版本时序自相关", f"{vac:.3f}" if vac is not None else "—")
        if algo.get("issue"):
            st.error(
                "疑似 **依赖请求顺序** 或 **未使用 user_id 哈希**，这是 AA 样本不均的常见根因。"
            )
            for line in algo.get("likely_causes", []):
                st.markdown(f"- {line}")
        else:
            st.success("未发现明显的「按序分流」特征；若仍不均，请查缺失率或样本量。")

    bucket_data = assistant.get("bucket_data") or {}
    if not bucket_data.get("skip") and bucket_data.get("bucket_issue"):
        st.warning(
            f"实际数据桶号分布均匀性 p = {bucket_data.get('bucket_uniformity_p', 0):.4f}，"
            "可能存在盐值/键构造问题。"
        )

    suggestions = assistant.get("suggestions") or []
    st.markdown("#### 修复建议")
    for i, s in enumerate(suggestions, 1):
        icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(s.get("severity"), "•")
        st.markdown(f"{icon} **{s.get('title')}**：{s.get('detail')}")
        st.caption(f"建议：{s.get('action')}")

    seen = set()
    fix_keys: List[str] = []
    for s in suggestions:
        k = s.get("fix_key")
        if k and k not in seen:
            seen.add(k)
            fix_keys.append(k)

    config = report["config"]
    st.markdown("#### 参考方案与示例代码")
    st.info(
        "**这不是自动修复。** 诊断助手根据检测结果给出「可能原因 + 处理思路」，"
        "下方代码是**示例模板**，供你复制到真实分流/埋点服务中手工改造。"
        "选「样本量不均匀」时，通常应**加大样本或重跑 AA**，而不是替换为 device_id 分流代码。"
    )

    selected_fix = st.selectbox(
        "选择要查看的参考方案",
        fix_keys,
        format_func=lambda k: get_fix_snippet_meta(k).get("title", k),
        key="aa_fix_key_select",
    )
    meta = get_fix_snippet_meta(selected_fix)
    matched = [s for s in suggestions if s.get("fix_key") == selected_fix]
    st.markdown(f"**{meta.get('title')}** — {meta.get('summary')}")
    if meta.get("note"):
        st.caption(meta.get("note"))
    if matched:
        st.caption(f"对应诊断项：{'; '.join(s['title'] for s in matched)}")

    snippet = generate_split_code_snippet(config, selected_fix)
    st.code(snippet, language="python")
    st.caption("部署前请在影子环境重新跑 AA；代码需按你们的服务框架改写。")


def _render_covariate_diagnostics(diagnostics: List[Dict[str, Any]]):
    if not diagnostics:
        return
    st.markdown("### 诊断模式：用户属性在各版本间均衡性")
    st.caption("定位可能导致 AA 失败的属性；p < 0.05 表示该属性在版本间分布不均。")

    rows = []
    imbalanced = []
    for d in diagnostics:
        if d.get("skip"):
            rows.append(
                {
                    "属性": d["attr"],
                    "检验": "—",
                    "统计量": "—",
                    "p 值": "—",
                    "结论": d.get("reason", "跳过"),
                }
            )
            continue
        conclusion = "✅ 均衡" if d["pass"] else "⚠️ 不均衡"
        rows.append(
            {
                "属性": d["attr"],
                "检验": d.get("test_name", "—"),
                "统计量": f"{d.get('stat', 0):.4f}",
                "p 值": f"{d['p']:.4f}",
                "结论": conclusion,
            }
        )
        if not d["pass"]:
            imbalanced.append(d["attr"])

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if imbalanced:
        st.warning(
            f"以下属性在版本间分布显著不均：**{', '.join(imbalanced)}**。"
            "建议检查分流是否与这些属性相关，或增加样本量 / 调整分层后重试。"
        )
    else:
        st.success("诊断属性在版本间均未发现显著不均衡。")

    for d in diagnostics:
        if d.get("skip") or d.get("kind") != "categorical" or "cross" not in d:
            continue
        if not d["pass"]:
            with st.expander(f"详情：{d['attr']} 交叉表"):
                st.dataframe(d["cross"], use_container_width=True)


def render_aa_report(report: Dict[str, Any]):
    df = report["df"]
    labels = report["config"]["labels"]
    core = report["config"]["core"]

    st.markdown("## AA 测试报告")
    cov_status = "未检验"
    if report.get("covariate_enabled"):
        cov_status = "通过" if report.get("covariate_balance_pass", True) else "未通过"
    st.caption(
        f"实验单位：**{report.get('experiment_unit', 'user_id')}** · "
        f"AA（样本量+核心指标）：**{'通过' if report.get('overall_pass') else '未通过'}** · "
        f"协变量平衡：**{cov_status}**"
    )

    if not report.get("overall_pass") and report.get("failure_assistant"):
        with st.expander("诊断助手", expanded=True):
            _render_failure_assistant(report)

    if report.get("unit_comparison"):
        comp = report["unit_comparison"]
        comp_type = comp.get("type", "user_id_vs_device_id")
        expanded = not report.get("overall_pass") or comp_type == "hash_vs_round_robin"
        title_map = {
            "user_id_vs_device_id": "对比实验（user_id vs device_id）",
            "hash_vs_round_robin": "对比实验（正确哈希 vs 轮询）",
        }
        with st.expander(title_map.get(comp_type, "对比实验"), expanded=expanded):
            _render_compare_experiment(report)

    if report.get("covariate_diagnostics"):
        with st.expander("诊断模式结果", expanded=not report.get("overall_pass")):
            _render_covariate_diagnostics(report["covariate_diagnostics"])

    # 区块 1：分桶人数 + 均匀性检验（合并展示，避免与「自动分桶」重复）
    st.markdown("##### 区块 1：分桶与样本量均匀性")
    st.caption("验证各组人数分布符合预设比例，无显著偏差。")
    u = report["uniformity"]
    total = int(u["observed"].sum())
    ratios_cfg = report["config"].get("ratios") or default_ratios(len(labels))

    cols = st.columns(len(labels))
    for i, lb in enumerate(labels):
        cnt = int(u["observed"][i])
        pct = cnt / total * 100 if total else 0
        target = ratios_cfg[i] if i < len(ratios_cfg) else 100 / len(labels)
        cols[i].metric(lb, f"{cnt:,}", f"实际 {pct:.1f}% · 预设 {target:.0f}%")

    st.caption("按与正式实验相同的哈希规则自动分桶；人数略偏离预设比例为哈希离散化所致。")
    st.write(
        f"卡方检验：χ² = **{u['chi2']:.4f}**，df = {u['df']}，p = **{u['p']:.4f}**"
    )
    audit = report.get("split_algorithm_audit") or {}
    if not audit.get("skip") and audit.get("issue"):
        st.error("**分流算法疑似设计错误**：依赖请求顺序或未按 user_id 稳定哈希，会导致 AA「随机」分流不均。")
        for line in audit.get("likely_causes", []):
            st.markdown(f"- {line}")
        if audit.get("detected_patterns"):
            st.caption("检测到模式：" + "、".join(audit["detected_patterns"]))

    if u["pass"]:
        st.success(f"✅ 样本量分布均匀 (p={u['p']:.2f})")
    else:
        st.error(f"⚠️ 样本量分布不均匀 (p={u['p']:.2f})，请检查分流配置")
        reasons = ["分流算法偏差", "样本量过小", "盐值或版本数配置不当"]
        if audit.get("issue"):
            reasons.insert(0, "未使用 user_id 哈希或按请求顺序分流")
        _warn_if_fail(u["p"], reasons)

    # 区块 2
    st.markdown("##### 区块 2：核心指标基线一致性")
    st.caption("验证对照组和实验组的用户在核心指标上无统计显著差异。")
    core_tests = report.get("core_tests", [report.get("core_test", {})])
    core_tests = [ct for ct in core_tests if ct]

    if len(core_tests) == 1:
        ct = core_tests[0]
        st.caption(f"核心指标：**{ct['metric_name']}**（{ct['metric_type']}）· {ct['test_name']}")
        rows = []
        for i, lb in enumerate(labels):
            lo, hi = ct["cis"][i]
            val = ct["rates"][i]
            if ct["metric_type"] == "比例类":
                rows.append({"版本": lb, "指标值": f"{val*100:.2f}%",
                             "95% CI": f"[{lo*100:.2f}%, {hi*100:.2f}%]"})
            else:
                rows.append({"版本": lb, "指标值": f"{val:.2f}",
                             "95% CI": f"[{lo:.2f}, {hi:.2f}]"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.write(f"检验统计量 = **{ct['stat']:.4f}**，p = **{ct['p']:.4f}**")
        if ct["pass"]:
            st.success("✅ 核心指标在组间无显著差异")
        else:
            st.error("❌ 核心指标存在显著差异")
    else:
        # 多指标表格
        tab_rows = []
        all_pass = True
        for ct in core_tests:
            ctrl_rate = ct["rates"][0] if len(ct["rates"]) > 0 else 0
            treat_rate = ct["rates"][1] if len(ct["rates"]) > 1 else 0
            diff = treat_rate - ctrl_rate
            p_val = ct["p"]
            passed = ct["pass"]
            if not passed:
                all_pass = False
            is_proportion = ct.get("metric_type") == "比例类"
            tab_rows.append({
                "指标": ct["metric_name"],
                f"{labels[0]}" if len(labels) > 0 else "对照组":
                    f"{ctrl_rate*100:.1f}%" if is_proportion else f"{ctrl_rate:.2f}",
                f"{labels[1]}" if len(labels) > 1 else "实验组":
                    f"{treat_rate*100:.1f}%" if is_proportion else f"{treat_rate:.2f}",
                "差异": f"{diff*100:+.1f}pp" if is_proportion else f"{diff:+.2f}",
                "p 值": f"{p_val:.4f}",
                "结论": "✅ 无显著差异" if passed else "⚠️ 有差异",
            })
        st.dataframe(pd.DataFrame(tab_rows), use_container_width=True, hide_index=True)
        if all_pass:
            st.success("✅ 所有核心指标 p ≥ 0.05，基线一致。")
        else:
            st.error("❌ 部分核心指标存在显著差异，建议排查原因。")

    # 区块 3：协变量平衡检验（真实 CSV 小流量）
    st.markdown("##### 区块 3：协变量平衡检验")
    st.caption("检验各组在混杂变量上的分布是否一致。存在显著差异说明随机化可能失败或样本量不足。")
    if report.get("covariate_enabled"):
        st.caption("检验上传 CSV 中指定属性在各实验组间是否均衡。")
    else:
        st.caption("仅在「真实小流量 + CSV 分流」模式下，填写属性列名后启用。")
    _render_covariate_balance_block(report)

    with st.expander("查看详细数据", expanded=False):
        st.dataframe(df.head(500), use_container_width=True)
        if len(df) > 500:
            st.caption(f"仅展示前 500 行，共 {len(df):,} 行。")
        st.download_button(
            "下载 AA 测试数据 CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="aa_test_data.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.info(
        "**注意：统计显著 ≠ 分流正确**  \n"
        "AA 测试仅能检验各组在样本量和核心指标上是否存在统计差异。"
        "它**不能**证明分流算法是正确的（例如使用轮询或错误的分流单位也可能通过 AA 测试）。"
        "请确保您使用的分流方法是基于 **用户 ID** 的确定性哈希分流，"
        "并已通过**分层**或**协变量检验**验证了组间平衡。"
    )

    st.markdown("---")
    st.markdown("### 更换实验单位重新测试")
    st.warning("更换实验单位会改变分析粒度，请确保理解其影响。")

    from splitting import EXPERIMENT_UNITS

    unit_labels = [label for _, label in EXPERIMENT_UNITS]
    unit_keys = [key for key, _ in EXPERIMENT_UNITS]
    current_unit = report.get("experiment_unit", "user_id")
    try:
        default_idx = unit_keys.index(current_unit)
    except ValueError:
        default_idx = 0

    new_unit_label = st.selectbox(
        "选择实验单位",
        unit_labels,
        index=default_idx,
        key="aa_rerun_unit_select",
    )
    new_unit = unit_keys[unit_labels.index(new_unit_label)]

    if st.button("使用该单位重新 AA 测试", key="aa_rerun_unit_btn"):
        st.session_state.aa_rerun_unit = new_unit
        st.session_state.pop("aa_report", None)
        st.rerun()


def render_aa_test():
    config = _get_aa_config()
    if not config:
        st.warning("请先在 **指标配置** 中保存核心指标，并在 **样本量计算器** 中配置 **决策指标参数**。")
        return

    sample = st.session_state.get("sample_result") or {}
    total_from_sample = _aa_total_users_from_sample(sample, config["n_variants"])

    st.info(
        "正式实验前，对用户执行与正式实验完全相同的 **哈希分桶** 逻辑，"
        "确保两组用户在实验前不存在天然差异。"
    )

    st.markdown("##### 实验参数配置")
    labels = config["labels"]
    ratios = config.get("ratios") or default_ratios(config["n_variants"])
    # 不可编辑参数（来自前面流程）
    st.caption("以下参数来自 **实验基础配置**、**样本量计算器** 和 **随机分流**。")
    param_rows = []
    if total_from_sample:
        n_per = int(sample.get("n", 0))
        param_rows.append({"参数": "📦 每组样本量", "值": f"{n_per:,} 人"})
        param_rows.append({"参数": "📊 总样本量", "值": f"{total_from_sample:,} 人"})
    for lb, r in zip(labels, ratios):
        param_rows.append({"参数": f"🎯 {lb} 比例", "值": f"{r:.0f}%"})
    param_rows.append({"参数": "🧂 哈希盐值", "值": config.get("salt", "—")})
    param_rows.append({"参数": "🔐 哈希算法", "值": config.get("algorithm", "MD5")})
    param_rows.append({"参数": "🧪 实验设计", "值": config.get("exp_design", "—")})
    param_rows.append({"参数": "🔢 版本数", "值": str(config["n_variants"])})
    st.dataframe(
        pd.DataFrame(param_rows), use_container_width=True, hide_index=True,
    )

    # 可调节参数
    st.caption("以下参数可在此页面调整。")
    default_n = _aa_default_n_users(sample if sample else None, config["n_variants"])
    n_help = (
        f"默认等于样本量计算器总样本量（{default_n:,}）。"
        if total_from_sample
        else "建议与样本量计算器中的总样本量一致。"
    )
    c1, c2 = st.columns(2)
    n_users = c1.number_input(
        "测试用户数 / 目标样本量",
        min_value=200, max_value=500_000, value=default_n, step=100,
        help=n_help, key="aa_n_users",
    )
    seed = c2.number_input("随机种子", 0, 999999, 42, 1, key="aa_seed",
                           help="控制随机数生成，相同种子可复现结果。")

    st.markdown("##### 运行模式")
    data_mode = st.radio(
        "运行模式",
        ["模拟数据模式", "真实小流量模式（模拟生产）", "实时接入"],
        key="aa_data_mode",
        label_visibility="collapsed",
    )

    is_sim_mode = "模拟数据" in data_mode
    is_live_mode = "实时接入" in data_mode

    # — 共享 CSV 上传（仅真实小流量模式）—
    if "真实小流量" in data_mode:
        with st.expander("📎 上传全量数据 CSV（可选，所有阶段共享）", expanded=False):
            from data_loader import render_shared_uploader
            shared_df = render_shared_uploader("aa")
            if shared_df is not None:
                st.session_state._aa_shared_df = shared_df

    st.markdown("##### AA 测试数据来源")
    use_split = False
    real_split_blocked = False
    use_regenerate = False

    if is_live_mode:
        import persistence
        exp_id = st.session_state.get("_live_experiment_id")
        if exp_id:
            df = persistence.get_experiment_events_df(exp_id)
            live_users = persistence.get_events_user_count(exp_id)
            st.success(
                f"实时接入：已从实验 #{exp_id} 读取 **{live_users}** 个用户、"
                f"**{len(df)}** 条事件。将按 variant 分组检验指标均衡性。"
            )
        else:
            st.warning("请先在「实验管理」中加载实验，然后通过 API 上报 AA 期数据。")
            live_users = 0
        use_split = False
        real_split_blocked = live_users == 0
    elif is_sim_mode:
        sim_options = [AA_SPLIT_USE_SAVED_SIM, AA_SPLIT_REGENERATE]
        split_source = st.radio(
            "AA 测试数据来源",
            sim_options,
            index=0 if _has_split_result() else 1,
            key="aa_split_source_sim",
            label_visibility="collapsed",
        )
        use_split = split_source == AA_SPLIT_USE_SAVED_SIM
        use_regenerate = split_source == AA_SPLIT_REGENERATE
        if use_split and not _has_split_result():
            st.warning("请先在「随机分流」页执行分流；当前将暂无法使用固定数据集模式。")
    else:
        if _has_csv_split_result():
            st.markdown(f"◉ {AA_SPLIT_USE_SAVED_REAL}")
            st.caption("请确保已在随机分流页面上传 CSV 并执行过分流。")
            use_split = True
        else:
            st.markdown(
                f'<p style="color:#9ca3af;margin:0.25rem 0;">○ {AA_SPLIT_USE_SAVED_REAL}</p>',
                unsafe_allow_html=True,
            )
            st.warning("暂无可用分组结果，请先上传 CSV 并执行随机分流。")
            real_split_blocked = True

    split_saved = get_formal_split_result()
    saved_stratified, saved_dims = read_stratified_from_split(split_saved)

    regen_active = is_sim_mode and use_regenerate
    if regen_active != st.session_state.get("_aa_regen_active", False):
        st.session_state.pop("aa_strat_defaults_applied", None)
        st.session_state._aa_regen_active = regen_active

    st.markdown("##### 分层分流")
    if use_split or (not is_sim_mode and not real_split_blocked):
        st.info(format_stratified_summary(saved_stratified, saved_dims))
        if not saved_stratified:
            st.caption("如需启用，请返回「随机分流」页 → 展开「实验配置（高级）」→ 勾选分层分流。")
        use_stratified = saved_stratified
        stratum_dimensions = saved_dims
        strata_config_valid = True
    elif regen_active:
        use_stratified, stratum_dimensions, strata_config_valid = (
            render_aa_regenerate_stratified_config(
                default_enabled=saved_stratified,
                default_dimensions=saved_dims or None,
            )
        )
    else:
        use_stratified = False
        stratum_dimensions = []
        strata_config_valid = True

    if is_sim_mode and use_regenerate:
        if st.button("运行 10 次，查看 p 值分布", key="aa_btn_run_10"):
            st.session_state.aa_run_10_pending = True

    real_days = 1
    if "真实小流量" in data_mode:
        # 检查共享 CSV
        if st.session_state.get("_aa_shared_df") is not None:
            st.success(f"已从共享 CSV 加载 **{len(st.session_state._aa_shared_df)}** 行数据。")
        real_days = st.slider("模拟运行天数", 1, 7, 1, key="aa_real_days")

    is_real_csv = _is_real_csv_aa_mode(is_sim_mode, use_split)

    st.markdown("##### 协变量平衡检验（可选）")
    st.caption("仅当上传 CSV 做真实小流量时生效，用于检验各组在这些属性上是否平衡。")
    custom_attr_str = st.text_input(
        "自定义属性列名（逗号分隔）",
        placeholder="例如：会员等级,城市,设备类型",
        key="aa_custom_attrs",
        disabled=not is_real_csv,
        help="列名须与 CSV 表头一致；模拟数据模式无需填写。",
    )
    if custom_attr_str.strip():
        st.session_state.aa_custom_attr_cols = [
            x.strip() for x in custom_attr_str.split(",") if x.strip()
        ]
    else:
        st.session_state.aa_custom_attr_cols = []
    if not is_real_csv:
        st.caption("当前非「真实小流量 + CSV 分流」模式，协变量检验不可用。")

    diagnostic_mode = st.session_state.get("aa_diagnostic_mode", False)

    with st.expander("数据质量模拟", expanded=False):
        st.caption(
            "模拟 user_id 缺失或分流单位错误，用于验证 AA 测试的敏感性。"
            "正常使用时无需开启。"
        )

        miss_pct_ui = st.slider(
            "模拟 user_id 缺失率 %（0=不模拟）",
            0,
            50,
            int(round(float(st.session_state.get("aa_sim_missing_rate", 0.0)) * 100)),
            1,
            help="检测诊断助手对缺失率的响应；生产数据请上传 CSV。",
            key="aa_sim_missing_slider",
        )
        simulate_missing = miss_pct_ui / 100.0
        st.session_state.aa_sim_missing_rate = simulate_missing

        bad_split = st.selectbox(
            "模拟错误分流",
            ["无（使用正确 user_id 哈希）", "按请求顺序轮询", "每请求独立随机"],
            index=0,
            help="模拟错误分流导致的 AA 样本不均；生产环境请勿使用。",
            key="aa_bad_split_mode",
        )
        bad_split_key = {
            "无（使用正确 user_id 哈希）": "none",
            "按请求顺序轮询": "round_robin",
            "每请求独立随机": "random_per_request",
        }[bad_split]

        st.markdown("**对比实验**")
        compare_units_btn = st.button(
            "用 user_id vs device_id 做 AA 对比",
            key="aa_compare_units_btn",
            help="在同一份数据上分别用 user_id / device_id 分桶，生成对比报告。",
        )
        compare_hash_rr_btn = st.button(
            "正确哈希 vs 按请求顺序轮询对比",
            key="aa_compare_hash_rr_btn",
            help="两份 AA 报告都可能「通过」，但轮询分流仍可能错误。",
        )

    st.markdown("##### 执行 AA 测试")
    col_a, col_b = st.columns(2)
    run_aa = col_a.button("运行 AA 测试", type="primary", key="aa_run_btn")
    rerun_aa = col_b.button("重新运行 AA 测试", key="aa_rerun_btn")
    st.markdown(
        '<div style="background:#F9FAFB;border:1px solid #E5E7EB;border-radius:8px;padding:0.75rem 1rem;margin-top:0.75rem;">'
        '<p style="font-size:0.85rem;font-weight:600;color:#374151;margin:0 0 0.5rem;">📌 AA 测试通过标准（全部满足）</p>'
        '<p style="font-size:0.82rem;color:#6B7280;margin:0 0 0.25rem;">'
        '1. 样本量均匀性：卡方检验 p ≥ 0.05 且各组分流比例偏差 < 1%</p>'
        '<p style="font-size:0.82rem;color:#6B7280;margin:0 0 0.25rem;">'
        '2. 核心指标基线一致性：每个核心指标的假设检验 p ≥ 0.05</p>'
        '<p style="font-size:0.82rem;color:#6B7280;margin:0;">'
        '3.（可选）协变量平衡：若勾选，则各协变量 p ≥ 0.05 或 SMD < 0.1</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if compare_units_btn:
        st.session_state.aa_compare_units_requested = True
        st.session_state.aa_run_pending = True
    if compare_hash_rr_btn:
        st.session_state.aa_compare_hash_rr_requested = True
        st.session_state.aa_run_pending = True

    run_10 = st.session_state.pop("aa_run_10_pending", False)
    if run_10 and is_sim_mode and use_regenerate:
        cfg_10 = _sync_aa_variant_config(
            {
                **config,
                "is_stratified": use_stratified,
                "stratum_dimensions": stratum_dimensions,
            }
        )
        with st.spinner("正在运行 10 次 AA 分流检验…"):
            st.session_state.aa_p_dist_runs = _run_p_value_distribution_demo(
                cfg_10,
                int(n_users),
                int(seed),
                stratum_dimensions,
                use_stratified,
            )

    if st.session_state.get("aa_p_dist_runs") and is_sim_mode and use_regenerate:
        _render_p_value_distribution_results(st.session_state.aa_p_dist_runs)

    if rerun_aa:
        st.session_state.pop("aa_report", None)
        st.session_state.pop("aa_rerun_unit", None)
        st.rerun()

    rerun_unit = st.session_state.pop("aa_rerun_unit", None)
    if rerun_unit:
        config = {**config, "experiment_unit": rerun_unit}
        split = get_formal_split_result()
        if split:
            split = dict(split)
            split["experiment_unit"] = rerun_unit
            st.session_state.split_result = split
            st.session_state.formal_split_result = split
        run_aa = True

    if run_aa:
        st.session_state.pop("aa_compare_units_requested", None)
        st.session_state.pop("aa_compare_hash_rr_requested", None)

    if run_aa or st.session_state.get("aa_run_pending"):
        if use_stratified and (not strata_config_valid or not stratum_dimensions):
            st.error("启用分层分流时，请配置有效的分层维度。")
            return

        config = _sync_aa_variant_config(
            {
                **config,
                "is_stratified": use_stratified,
                "stratum_dimensions": stratum_dimensions,
            }
        )

        if real_split_blocked and not is_live_mode:
            st.error("暂无可用分组结果，请先上传 CSV 并执行随机分流。")
            return

        progress = st.progress(0, text="准备 AA 测试…")
        status = st.empty()

        def on_progress(ratio: float, msg: str):
            progress.progress(min(1.0, ratio), text=msg)
            status.caption(msg)

        if is_live_mode:
            # 实时接入：从 events 表读取数据，转换为 AA DataFrame
            import persistence
            exp_id = st.session_state.get("_live_experiment_id")
            if not exp_id:
                st.error("请先在「实验管理」中加载实验。")
                return
            events_df = persistence.get_experiment_events_df(exp_id)
            if events_df.empty:
                st.error("暂无实时事件数据，请先通过 API 上报 AA 期数据。")
                return
            df = _aa_dataframe_from_events(events_df, config)
            on_progress(1.0, f"实时接入：已加载 {len(df)} 个用户、{len(events_df)} 条事件")
        elif use_split and not _has_split_result():
            st.error("请先在「随机分流」页执行分流，再使用固定数据集模式。")
            return

        if not is_sim_mode and use_split and not _has_csv_split_result():
            st.error("真实小流量模式须使用随机分流页上传 CSV 后的分组结果。")
            return

        split_df = None
        formal_split = get_formal_split_result()
        if use_split and formal_split.get("rows"):
            split_df = pd.DataFrame(formal_split["rows"])

        if is_live_mode:
            # 实时接入已完成数据加载，跳过模拟路径
            pass
        elif split_df is not None:
            split_saved = formal_split
            metric_seed = int(split_saved.get("seed", seed))
            on_progress(0.5, "基于已分流用户生成 AA 指标…")
            df = generate_aa_from_split_result(split_df, config["core"], metric_seed)
            on_progress(1.0, "完成")
        else:
            on_progress(0.15, "按哈希规则分桶（对照组 / 实验组）…")
            exp_unit = config.get("experiment_unit", "user_id")
            if rerun_unit:
                on_progress(0.3, f"按实验单位 **{exp_unit}** 生成数据并分桶…")
                df = generate_aa_simulated_data(
                    int(n_users),
                    config["n_variants"],
                    config["labels"],
                    config["salt"],
                    config["core"],
                    int(seed),
                    config.get("is_stratified", False),
                    stratum_dimensions,
                    ratios=config.get("ratios"),
                    algorithm=config.get("algorithm", "MD5"),
                    experiment_unit=exp_unit,
                    missing_user_id_rate=simulate_missing,
                )
            else:
                df = run_aa_test(
                    data_mode,
                    config,
                    int(n_users),
                    int(seed),
                    stratum_dimensions,
                    int(real_days),
                    on_progress,
                    missing_user_id_rate=simulate_missing,
                )
            if bad_split_key != "none":
                df = apply_bad_split_pattern(df, bad_split_key, config["labels"])
                on_progress(0.75, f"已模拟错误分流：{bad_split}…")
            _persist_split_from_aa_df(df, config)
            on_progress(0.8, "分桶完成，已同步至「随机分流」")

        if diagnostic_mode or simulate_missing > 0:
            df = _enrich_diagnostic_columns(df, np.random.default_rng(int(seed) + 7))

        is_real_csv_run = _is_real_csv_aa_mode(is_sim_mode, use_split)
        covariate_enabled = is_real_csv_run and bool(
            st.session_state.get("aa_custom_attr_cols")
        )
        cov_specs = _covariate_specs_from_session(
            df, is_real_csv=is_real_csv_run
        )
        compare_units = st.session_state.pop("aa_compare_units_requested", False)
        compare_hash_rr = st.session_state.pop("aa_compare_hash_rr_requested", False)
        unit_comparison = None
        if compare_units:
            on_progress(0.85, "对比实验：同一份数据 user_id vs device_id…")
            unit_comparison = compare_aa_units_same_data(df, config)
        elif compare_hash_rr:
            on_progress(0.85, "对比实验：正确哈希 vs 按请求顺序轮询…")
            unit_comparison = compare_hash_vs_round_robin_same_data(
                df, config, cov_specs or COVARIATE_BALANCE_PRESETS[:3]
            )

        cov_diag = None
        if diagnostic_mode:
            on_progress(0.95, "运行属性诊断…")
            cov_diag = run_covariate_diagnostics(df, config["labels"])

        # 分流算法审计仅在真实数据模式下有意义（模拟数据本身就是哈希生成的）
        split_audit = (
            analyze_split_algorithm_design(df, config)
            if not is_sim_mode
            else {"skip": True, "reason": "模拟数据模式，跳过哈希审计"}
        )
        cov_balance = (
            run_covariate_balance_checks(df, cov_specs, config["labels"])
            if covariate_enabled
            else None
        )
        report = build_aa_report(
            df,
            config,
            unit_comparison=unit_comparison,
            covariate_diagnostics=cov_diag,
            covariate_balance=cov_balance,
            covariate_enabled=covariate_enabled,
            split_algorithm_audit=split_audit,
        )
        if not report["overall_pass"] or split_audit.get("issue"):
            on_progress(0.98, "运行诊断助手…")
            report["failure_assistant"] = run_aa_failure_diagnostics(
                df, config, report, unit_comparison
            )
            report["split_algorithm_audit"] = report["failure_assistant"].get(
                "algorithm_design", split_audit
            )

        st.session_state.aa_report = report
        if report.get("overall_pass"):
            st.session_state.aa_diagnostic_mode = False
        st.session_state.pop("aa_run_pending", None)
        progress.empty()
        status.empty()
        st.rerun()

    if st.session_state.get("aa_report"):
        report = st.session_state.aa_report
        render_aa_report(report)
        if (
            not report.get("overall_pass")
            and not st.session_state.get("aa_diagnostic_mode", False)
        ):
            st.warning("检测到 AA 测试未通过，是否开启诊断模式排查原因？")
            if st.button("开启诊断模式并重跑", type="primary", key="aa_enable_diagnostic_btn"):
                st.session_state.aa_diagnostic_mode = True
                st.session_state.aa_run_pending = True
                st.session_state.pop("aa_report", None)
                st.rerun()
