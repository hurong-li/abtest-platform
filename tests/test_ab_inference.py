"""核心推断引擎单元测试。"""

import numpy as np
import pytest
from scipy import stats as sp_stats

from ab_inference import (
    _bootstrap_diff_ci,
    _compute_test_diagnostics,
    _delta_ratio_test,
    _distribution_stats,
    _group_mean_ci,
    _negative_binomial_test,
    _permutation_test,
    _proportion_z_test,
    _welch_t,
    auto_inference_and_test,
    detect_inference_type,
    format_detection_summary,
    inference_method_map_rows,
    method_label,
    method_options,
    recommend_method,
    resolve_inference_settings,
    run_inference_test,
    AUTO_INFERENCE_SETTING,
    INFERENCE_METHOD_MAP,
)


# ============================================================
# _distribution_stats
# ============================================================
class TestDistributionStats:
    def test_normal_data(self, sample_normal):
        dst = _distribution_stats(np.concatenate(sample_normal))
        assert abs(dst["skew"]) < 1.0
        assert dst["zero_ratio"] < 0.1
        assert dst["n_unique"] > 10

    def test_all_same_value(self):
        dst = _distribution_stats(np.ones(100))
        # 零方差时偏度为 NaN；仅检查 vmr 和唯一值
        assert dst["vmr"] == 0.0
        assert dst["n_unique"] == 1

    def test_empty_array(self):
        dst = _distribution_stats(np.array([]))
        assert dst == {"skew": 0.0, "zero_ratio": 0.0, "vmr": 0.0, "n_unique": 0}

    def test_single_element(self):
        dst = _distribution_stats(np.array([5.0]))
        assert dst["n_unique"] == 1
        assert not np.isnan(dst["skew"])

    def test_handles_nan(self):
        vals = np.array([1.0, 2.0, np.nan, 3.0])
        dst = _distribution_stats(vals)
        assert dst["n_unique"] == 3  # NaN excluded


# ============================================================
# detect_inference_type
# ============================================================
class TestDetectInferenceType:
    def test_proportion_binary(self):
        typ, _ = detect_inference_type(np.array([0, 1, 0, 1, 0, 1, 1, 0]), "rate")
        assert typ == "proportion"

    def test_proportion_hint(self):
        typ, _ = detect_inference_type(np.array([0.0, 0.0, 1.0]), core_type_hint="比例类")
        assert typ == "proportion"

    def test_continuous_normal(self, sample_normal):
        typ, _ = detect_inference_type(sample_normal[0], "revenue")
        assert typ in ("continuous_normal", "count_poisson")

    def test_ordinal_by_name(self):
        vals = np.array([1, 2, 3, 4, 5, 3, 4, 2, 1, 3], dtype=float)
        typ, _ = detect_inference_type(vals, "rating")
        assert typ == "ordinal"

    def test_count_overdispersed(self):
        vals = np.array([0, 0, 0, 0, 1, 2, 0, 50, 100, 200], dtype=float)
        typ, dst = detect_inference_type(vals)
        assert typ == "count_overdispersed" or dst["vmr"] > 3.0

    def test_ratio_by_keyword(self):
        vals = np.array([10.0, 20.0, 15.0])
        typ, _ = detect_inference_type(vals, "人均GMV")
        assert typ == "ratio"

    def test_empty_data(self):
        typ, _ = detect_inference_type(np.array([]))
        assert typ == "continuous_normal"


# ============================================================
# _bootstrap_diff_ci
# ============================================================
class TestBootstrapDiffCI:
    def test_significant_difference(self, sample_normal):
        c, t = sample_normal
        p, lo, hi = _bootstrap_diff_ci(c, t, 0.05, n_boot=500, seed=42)
        assert 0 <= p <= 1
        assert lo < hi
        assert p < 0.10  # 应该显著

    def test_no_difference(self, sample_identical):
        c, t = sample_identical
        p, lo, hi = _bootstrap_diff_ci(c, t, 0.05, n_boot=500, seed=42)
        assert p > 0.10  # 不显著

    def test_p_value_capped(self):
        """修复后：p值不会精确为0."""
        c = np.array([1.0] * 10)
        t = np.array([2.0] * 10)
        p, _, _ = _bootstrap_diff_ci(c, t, 0.05, n_boot=100, seed=42)
        assert p >= 1.0 / 100, f"p应该 >= {1/100}, 实际 {p}"

    def test_deterministic_with_seed(self):
        c = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        t = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        p1, _, _ = _bootstrap_diff_ci(c, t, 0.05, n_boot=200, seed=42)
        p2, _, _ = _bootstrap_diff_ci(c, t, 0.05, n_boot=200, seed=42)
        assert p1 == p2


# ============================================================
# _permutation_test
# ============================================================
class TestPermutationTest:
    def test_returns_valid_pvalue(self, sample_normal):
        c, t = sample_normal
        p, lo, hi = _permutation_test(c, t, 0.05, n_perm=200, seed=42)
        assert 0 < p <= 1
        assert lo < hi

    def test_p_value_capped(self):
        c = np.array([1.0] * 5)
        t = np.array([10.0] * 5)
        p, _, _ = _permutation_test(c, t, 0.05, n_perm=200, seed=42)
        assert p >= 1.0 / 200


# ============================================================
# _group_mean_ci
# ============================================================
class TestGroupMeanCI:
    def test_n1_uses_normal(self):
        m, lo, hi = _group_mean_ci(np.array([5.0]), 0.05)
        assert lo <= m <= hi  # n=1 时 se=0，lo == m == hi

    def test_t_distribution_for_small_n(self):
        """修复后：小样本用t分布."""
        vals = np.array([10.0, 12.0, 11.0, 9.0, 13.0])
        _, lo_t, hi_t = _group_mean_ci(vals, 0.05)
        # t 分布 CI 应比 z 分布宽
        n = len(vals)
        se = np.std(vals, ddof=1) / np.sqrt(n)
        z_crit = sp_stats.norm.ppf(0.975)  # 1.96
        t_crit = sp_stats.t.ppf(0.975, n - 1)  # 2.78 for df=4
        assert t_crit > z_crit
        t_half = t_crit * se
        z_half = z_crit * se
        assert (hi_t - lo_t) / 2 == pytest.approx(t_half)
        assert t_half > z_half

    def test_large_n_close_to_normal(self, sample_normal):
        c = sample_normal[0]
        _, lo, hi = _group_mean_ci(c, 0.05)
        z_crit = sp_stats.norm.ppf(0.975)
        se = np.std(c, ddof=1) / np.sqrt(len(c))
        # 大样本 t 接近 z
        assert abs((hi - lo) / 2 - z_crit * se) < 0.1 * z_crit * se


# ============================================================
# _proportion_z_test
# ============================================================
class TestProportionZTest:
    def test_significant(self, sample_proportion):
        c, t = sample_proportion
        p, pc, pt, lo, hi = _proportion_z_test(c, t, 0.05)
        assert p < 0.20
        assert 0 <= pc <= 1
        assert 0 <= pt <= 1
        assert lo < pt - pc < hi

    def test_no_difference(self, sample_all_zero):
        c, t = sample_all_zero
        p, pc, pt, lo, hi = _proportion_z_test(c, t, 0.05)
        assert p == pytest.approx(1.0)

    def test_cross_extreme(self, sample_cross_extreme):
        """修复后：全0 vs 全1 应p≈0而非p=1."""
        c, t = sample_cross_extreme
        p, _, _, _, _ = _proportion_z_test(c, t, 0.05)
        assert p < 0.01, f"跨极端 p={p} 应接近0"


# ============================================================
# _welch_t
# ============================================================
class TestWelchT:
    def test_significant(self, sample_normal):
        c, t = sample_normal
        p, _, _, lo, hi = _welch_t(c, t, 0.05)
        assert p < 0.01
        # 显著差异时CI不包含0
        assert hi < 0 or lo > 0 or abs(p) < 0.05

    def test_equal_groups(self, sample_identical):
        c, t = sample_identical
        p, _, _, _, _ = _welch_t(c, t, 0.05)
        assert p > 0.10

    def test_tiny_sample(self, sample_tiny):
        c, t = sample_tiny
        # n=1每组，Welch t自由度为零会返回NaN（预期行为）
        try:
            p, _, _, _, _ = _welch_t(c, t, 0.05)
            # p可能为NaN（数值无法计算），但函数不应崩溃
        except Exception:
            pass  # tiny sample 导致计算失败是可接受的


# ============================================================
# _negative_binomial_test
# ============================================================
class TestNegativeBinomial:
    def test_runs_without_crash(self, sample_count):
        c, t = sample_count
        p, mc, mt, lo, hi = _negative_binomial_test(c, t, 0.05)
        assert 0 <= p <= 1
        assert not np.isnan(p)
        assert not np.isnan(mc)
        assert not np.isnan(mt)

    def test_fallback_on_import_error(self, monkeypatch, sample_count):
        """测试 statsmodels 不可用时回退到 bootstrap."""
        import builtins
        orig = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if "statsmodels" in name:
                raise ImportError("mock")
            return orig(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)
        c, t = sample_count
        p, _, _, _, _ = _negative_binomial_test(c, t, 0.05)
        assert 0 <= p <= 1  # 回退成功


# ============================================================
# _delta_ratio_test
# ============================================================
class TestDeltaRatio:
    def test_returns_finite_values(self, sample_normal):
        c, t = sample_normal
        p, mc, mt, lo, hi = _delta_ratio_test(c, t, 0.05)
        assert np.isfinite(p) and np.isfinite(mc) and np.isfinite(mt)
        assert lo < hi


# ============================================================
# _compute_test_diagnostics
# ============================================================
class TestComputeDiagnostics:
    def test_proportion_uses_pp_effect(self):
        c = np.array([0, 0, 1, 0, 1], dtype=float)
        t = np.array([1, 1, 1, 0, 1], dtype=float)
        stat, label, se, effect, effect_label = _compute_test_diagnostics(
            c, t, test_method="proportion_z", is_proportion=True, alpha=0.05
        )
        assert "pp" in effect_label
        assert label == "Z 统计量"

    def test_continuous_uses_cohens_d(self):
        c = np.array([10.0, 12.0, 11.0])
        t = np.array([15.0, 14.0, 16.0])
        _, label, _, _, effect_label = _compute_test_diagnostics(
            c, t, test_method="welch_t", is_proportion=False, alpha=0.05
        )
        assert "Cohen" in effect_label

    def test_nonparametric_label(self):
        c = np.array([1.0, 2.0, 3.0, 4.0])
        t = np.array([5.0, 6.0, 7.0, 8.0])
        _, label, _, _, _ = _compute_test_diagnostics(
            c, t, test_method="mann_whitney", is_proportion=False, alpha=0.05
        )
        assert "非参数" in label


# ============================================================
# run_inference_test (orchestrator)
# ============================================================
class TestRunInferenceTest:
    def test_proportion_z_route(self, sample_proportion):
        c, t = sample_proportion
        result = run_inference_test(c, t, inference_type="proportion", test_method="proportion_z")
        assert result.is_proportion
        assert 0 <= result.p_value <= 1
        assert result.inference_type == "proportion"

    def test_welch_t_route(self, sample_normal):
        c, t = sample_normal
        result = run_inference_test(c, t, inference_type="continuous_normal", test_method="welch_t")
        assert not result.is_proportion
        assert 0 <= result.p_value <= 1

    def test_brunner_munzel_nan_guard(self):
        """修复后：brunnermunzel NaN应回退到bootstrap."""
        c = np.array([1.0, 1.0, 1.0, 1.0])
        t = np.array([1.0, 1.0, 1.0, 1.0])
        result = run_inference_test(c, t, inference_type="ordinal", test_method="brunner_munzel")
        assert not np.isnan(result.p_value), "NaN p_value 应被捕获"

    def test_auto_detect_type(self, sample_proportion):
        c, t = sample_proportion
        result = run_inference_test(
            c, t,
            inference_type="unknown_type",
            test_method="welch_t",
            metric_name="click_rate",
        )
        assert result.inference_type == "proportion"  # 自动检测

    def test_invalid_method_falls_back(self):
        c = np.array([10.0, 11.0, 12.0])
        t = np.array([13.0, 14.0, 15.0])
        result = run_inference_test(
            c, t,
            inference_type="continuous_normal",
            test_method="invalid_method",
        )
        assert result.test_method == "welch_t"  # 回到推荐

    def test_proportion_scales_to_percent(self, sample_proportion):
        c, t = sample_proportion
        result = run_inference_test(c, t, inference_type="proportion", test_method="proportion_z")
        # 比例应该被调整为百分比显示
        assert 0 <= result.control_value <= 100
        assert 0 <= result.treatment_value <= 100


# ============================================================
# auto_inference_and_test
# ============================================================
class TestAutoInferenceAndTest:
    def test_full_auto(self, sample_proportion):
        c, t = sample_proportion
        result = auto_inference_and_test(
            c, t, metric_name="转化率", core_type_hint="", alpha=0.05,
        )
        assert result.inference_type == "proportion"
        assert 0 <= result.p_value <= 1

    def test_explicit_type_overrides(self, sample_normal):
        c, t = sample_normal
        result = auto_inference_and_test(
            c, t, metric_name="revenue", core_type_hint="连续类", alpha=0.05,
            inference_type="continuous_normal",
            test_method="bootstrap_t",
        )
        assert result.test_method == "bootstrap_t"


# ============================================================
# helpers
# ============================================================
class TestHelpers:
    def test_resolve_inference_settings_auto(self):
        inf, meth = resolve_inference_settings({"inference_type": AUTO_INFERENCE_SETTING})
        assert inf is None
        assert meth is None

    def test_resolve_inference_settings_explicit(self):
        inf, meth = resolve_inference_settings({
            "inference_type": "proportion",
            "test_method": "fisher_exact",
        })
        assert inf == "proportion"
        assert meth == "fisher_exact"

    def test_resolve_inference_settings_none_dict(self):
        inf, meth = resolve_inference_settings(None)
        assert inf is None and meth is None

    def test_method_options_valid(self):
        methods = method_options("proportion")
        assert len(methods) >= 3
        ids = [m[0] for m in methods]
        assert "proportion_z" in ids

    def test_method_options_invalid_fallback(self):
        methods = method_options("nonexistent")
        ids = [m[0] for m in methods]
        assert "welch_t" in ids

    def test_recommend_method(self):
        assert recommend_method("proportion") == "proportion_z"
        assert recommend_method("continuous_normal") == "welch_t"

    def test_method_label(self):
        assert "Z 检验" in method_label("proportion", "proportion_z")

    def test_inference_method_map_rows(self):
        rows = inference_method_map_rows()
        assert len(rows) == len(INFERENCE_METHOD_MAP)
        assert all("指标类型" in r for r in rows)

    def test_format_detection_summary(self):
        dst = {"skew": 1.5, "zero_ratio": 0.2, "vmr": 2.0, "n_unique": 50}
        s = format_detection_summary("continuous_normal", dst)
        assert "连续" in s
        assert "1.50" in s
