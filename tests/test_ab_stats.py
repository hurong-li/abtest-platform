"""A/B 统计函数单元测试：样本量、流量、实验天。"""

import hashlib
import math

import numpy as np
import pytest

from ab_stats import (
    assign_experiment_day,
    assign_experiment_day_by_rank,
    calc_experiment_duration,
    calc_sample_size_mean,
    calc_sample_size_proportion,
    calc_total_sample,
    core_metric_column,
    daily_experiment_traffic,
    experiment_traffic_pct,
    north_star_metric_kind,
    planned_experiment_days,
    planned_total_sample,
    resolve_ab_pool_n_users,
)


# ============================================================
# calc_sample_size_mean
# ============================================================
class TestCalcSampleSizeMean:
    def test_standard_case(self):
        """std=15, mde=3, alpha=0.05, power=0.8 => ~393 per group."""
        n = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.8)
        assert n is not None
        assert isinstance(n, int)
        # 理论值约 393，允许 10% 偏差应对 ceil/精度差异
        assert 350 <= n <= 430

    def test_larger_mde_reduces_sample(self):
        """更大的 mde 需要更少的样本。"""
        n_small = calc_sample_size_mean(std=15.0, mde=6.0, alpha=0.05, power=0.8)
        n_large = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.8)
        assert n_small is not None and n_large is not None
        assert n_small < n_large

    def test_higher_power_increases_sample(self):
        """power=0.99 应比 power=0.8 要求更大样本量。"""
        n_80 = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.8)
        n_99 = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.99)
        assert n_80 is not None and n_99 is not None
        assert n_99 > n_80

    def test_larger_std_increases_sample(self):
        """更大的标准差需要更大样本。"""
        n_small = calc_sample_size_mean(std=10.0, mde=3.0, alpha=0.05, power=0.8)
        n_large = calc_sample_size_mean(std=20.0, mde=3.0, alpha=0.05, power=0.8)
        assert n_small is not None and n_large is not None
        assert n_large > n_small

    def test_zero_std_returns_none(self):
        assert calc_sample_size_mean(std=0.0, mde=3.0, alpha=0.05, power=0.8) is None

    def test_negative_std_returns_none(self):
        assert calc_sample_size_mean(std=-5.0, mde=3.0, alpha=0.05, power=0.8) is None

    def test_zero_mde_returns_none(self):
        assert calc_sample_size_mean(std=15.0, mde=0.0, alpha=0.05, power=0.8) is None

    def test_negative_mde_returns_none(self):
        assert calc_sample_size_mean(std=15.0, mde=-1.0, alpha=0.05, power=0.8) is None

    def test_different_alpha(self):
        """alpha=0.01 比 alpha=0.05 需要更多样本。"""
        n_05 = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.8)
        n_01 = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.01, power=0.8)
        assert n_05 is not None and n_01 is not None
        assert n_01 > n_05

    def test_power_0_5_minimum(self):
        """power=0.5（抛硬币概率）仍应返回有效整数。"""
        n = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.5)
        assert isinstance(n, int)
        assert n > 0

    def test_extreme_power_0_999(self):
        """极高 power 应返回大样本量。"""
        n = calc_sample_size_mean(std=15.0, mde=3.0, alpha=0.05, power=0.999)
        assert isinstance(n, int)
        assert n > 500

    def test_very_small_mde_large_n(self):
        """极小 mde 需要极大样本。"""
        n = calc_sample_size_mean(std=1.0, mde=0.01, alpha=0.05, power=0.8)
        assert isinstance(n, int)
        assert n > 10000


# ============================================================
# calc_sample_size_proportion
# ============================================================
class TestCalcSampleSizeProportion:
    def test_standard_case(self):
        """p=0.2, mde=0.05, alpha=0.05, power=0.8 => ~1096."""
        n = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.05, power=0.8)
        assert n is not None
        assert isinstance(n, int)
        # 理论值约 1096，允许容差
        assert 1000 <= n <= 1300

    def test_larger_mde_reduces_sample(self):
        n_small = calc_sample_size_proportion(p=0.2, mde=0.10, alpha=0.05, power=0.8)
        n_large = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.05, power=0.8)
        assert n_small is not None and n_large is not None
        assert n_small < n_large

    def test_higher_power_increases_sample(self):
        n_80 = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.05, power=0.8)
        n_99 = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.05, power=0.99)
        assert n_80 is not None and n_99 is not None
        assert n_99 > n_80

    def test_p_zero_returns_none(self):
        assert calc_sample_size_proportion(p=0.0, mde=0.05, alpha=0.05, power=0.8) is None

    def test_p_one_returns_none(self):
        assert calc_sample_size_proportion(p=1.0, mde=0.05, alpha=0.05, power=0.8) is None

    def test_p_negative_returns_none(self):
        assert calc_sample_size_proportion(p=-0.1, mde=0.05, alpha=0.05, power=0.8) is None

    def test_p_above_one_returns_none(self):
        assert calc_sample_size_proportion(p=1.5, mde=0.05, alpha=0.05, power=0.8) is None

    def test_mde_zero_returns_none(self):
        assert calc_sample_size_proportion(p=0.2, mde=0.0, alpha=0.05, power=0.8) is None

    def test_mde_negative_returns_none(self):
        assert calc_sample_size_proportion(p=0.2, mde=-0.05, alpha=0.05, power=0.8) is None

    def test_mde_too_large_upper_bound(self):
        """p + mde >= 1 应返回 None。"""
        assert calc_sample_size_proportion(p=0.6, mde=0.5, alpha=0.05, power=0.8) is None

    def test_mde_too_large_lower_bound(self):
        """p + mde <= 0 应返回 None。"""
        assert calc_sample_size_proportion(p=0.01, mde=-0.05, alpha=0.05, power=0.8) is None

    def test_mde_just_under_boundary(self):
        """p + mde 刚好小于 1 应正常计算。"""
        n = calc_sample_size_proportion(p=0.5, mde=0.49, alpha=0.05, power=0.8)
        assert isinstance(n, int) and n > 0

    def test_p_near_boundary_works(self):
        """p 接近但不等于 0 或 1。"""
        n = calc_sample_size_proportion(p=0.05, mde=0.01, alpha=0.05, power=0.8)
        assert isinstance(n, int) and n > 0

        # p=0.95 上限窄，用正向 mde
        n2 = calc_sample_size_proportion(p=0.95, mde=0.01, alpha=0.05, power=0.8)
        assert isinstance(n2, int) and n2 > 0

    def test_different_alpha_effect(self):
        n_05 = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.05, power=0.8)
        n_01 = calc_sample_size_proportion(p=0.2, mde=0.05, alpha=0.01, power=0.8)
        assert n_05 is not None and n_01 is not None
        assert n_01 > n_05

    def test_deterministic_same_input(self):
        n1 = calc_sample_size_proportion(p=0.3, mde=0.10, alpha=0.05, power=0.9)
        n2 = calc_sample_size_proportion(p=0.3, mde=0.10, alpha=0.05, power=0.9)
        assert n1 == n2


# ============================================================
# calc_total_sample
# ============================================================
class TestCalcTotalSample:
    def test_two_versions(self):
        assert calc_total_sample(100, 2) == 200

    def test_three_versions(self):
        assert calc_total_sample(100, 3) == 300

    def test_one_version(self):
        assert calc_total_sample(100, 1) == 100

    def test_zero_per_group(self):
        assert calc_total_sample(0, 3) == 0

    def test_large_values(self):
        assert calc_total_sample(100000, 5) == 500000


# ============================================================
# calc_experiment_duration
# ============================================================
class TestCalcExperimentDuration:
    def test_basic(self):
        days, raw = calc_experiment_duration(2000, 200.0)
        assert days == 10
        assert raw == pytest.approx(10.0)

    def test_rounds_up(self):
        """2001 / 200 = 10.005 → ceil → 11。"""
        days, raw = calc_experiment_duration(2001, 200.0)
        assert days == 11
        assert raw == pytest.approx(10.005)

    def test_below_min_days_floors(self):
        """total_sample=200, daily=100 => raw=2, 但 min_days=7 所以返回 7。"""
        days, raw = calc_experiment_duration(200, 100.0, min_days=7)
        assert days == 7
        assert raw == pytest.approx(2.0)

    def test_custom_min_days(self):
        days, raw = calc_experiment_duration(200, 100.0, min_days=14)
        assert days == 14
        assert raw == pytest.approx(2.0)

    def test_zero_traffic_returns_none(self):
        assert calc_experiment_duration(1000, 0.0) is None

    def test_negative_traffic_returns_none(self):
        assert calc_experiment_duration(1000, -10.0) is None

    def test_default_min_days_is_7(self):
        """不传 min_days 时默认为 7。"""
        days, _ = calc_experiment_duration(200, 100.0)
        assert days == 7

    def test_exact_min_days_boundary(self):
        """刚好等于 min_days 时不变。"""
        days, _ = calc_experiment_duration(700, 100.0, min_days=7)
        assert days == 7

    def test_zero_total_sample(self):
        days, raw = calc_experiment_duration(0, 100.0, min_days=7)
        assert days == 7
        assert raw == 0.0

    def test_fractional_daily_traffic(self):
        days, raw = calc_experiment_duration(1000, 333.33)
        assert isinstance(days, int)
        assert days > 0


# ============================================================
# experiment_traffic_pct
# ============================================================
class TestExperimentTrafficPct:
    def test_sum_within_range(self):
        assert experiment_traffic_pct(30.0, 30.0) == 60.0

    def test_clamped_upper(self):
        """sum 超过 100 被截断。"""
        assert experiment_traffic_pct(60.0, 50.0) == 100.0

    def test_clamped_lower(self):
        """sum 为负被拉回到 0。"""
        assert experiment_traffic_pct(-10.0, -5.0) == 0.0

    def test_exact_100(self):
        assert experiment_traffic_pct(70.0, 30.0) == 100.0

    def test_exact_zero(self):
        assert experiment_traffic_pct(0.0, 0.0) == 0.0

    def test_one_side_zero(self):
        assert experiment_traffic_pct(0.0, 50.0) == 50.0

    def test_float_input_return_float(self):
        result = experiment_traffic_pct(33.333, 33.333)
        assert isinstance(result, float)

    def test_large_values_clamped(self):
        assert experiment_traffic_pct(200.0, 300.0) == 100.0


# ============================================================
# daily_experiment_traffic
# ============================================================
class TestDailyExperimentTraffic:
    def test_basic(self):
        result = daily_experiment_traffic(10000.0, 50.0)
        assert result == pytest.approx(5000.0)

    def test_full_traffic(self):
        result = daily_experiment_traffic(10000.0, 100.0)
        assert result == pytest.approx(10000.0)

    def test_zero_pct(self):
        result = daily_experiment_traffic(10000.0, 0.0)
        assert result == 0.0

    def test_zero_daily(self):
        result = daily_experiment_traffic(0.0, 50.0)
        assert result == 0.0


# ============================================================
# core_metric_column
# ============================================================
class TestCoreMetricColumn:
    def test_simple_name(self):
        assert core_metric_column("ctr") == "core_metric__ctr"

    def test_chinese_name(self):
        assert core_metric_column("点击率") == "core_metric__点击率"

    def test_empty_string(self):
        assert core_metric_column("") == "core_metric__"

    def test_name_with_underscores(self):
        assert core_metric_column("avg_revenue") == "core_metric__avg_revenue"


# ============================================================
# north_star_metric_kind
# ============================================================
class TestNorthStarMetricKind:
    def test_rate_by_chinese(self):
        assert north_star_metric_kind("转化率") == "rate"
        assert north_star_metric_kind("留存率") == "rate"
        assert north_star_metric_kind("点击率") == "rate"

    def test_volume_by_chinese(self):
        assert north_star_metric_kind("GMV") == "volume"
        assert north_star_metric_kind("gmv") == "volume"
        assert north_star_metric_kind("成交总额") == "volume"

    def test_user_count_by_chinese(self):
        assert north_star_metric_kind("用户数") == "user_count"
        assert north_star_metric_kind("DAU") == "user_count"
        assert north_star_metric_kind("dau") == "user_count"
        assert north_star_metric_kind("MAU") == "user_count"
        assert north_star_metric_kind("人数") == "user_count"

    def test_fallback_count(self):
        assert north_star_metric_kind("访问量") == "count"
        assert north_star_metric_kind("revenue") == "count"
        assert north_star_metric_kind("other") == "count"

    def test_none_input(self):
        # None str() → "None"，不包含任何关键词，回退到 count
        assert north_star_metric_kind(None) == "count"

    def test_empty_string(self):
        assert north_star_metric_kind("") == "count"

    def test_case_insensitive(self):
        # 函数用小写比较
        assert north_star_metric_kind("DAU") == "user_count"
        assert north_star_metric_kind("GMV") == "volume"

    def test_first_match_takes_priority(self):
        """关键词检测顺序：rate → volume → user_count → count。"""
        # "转化率GMV" 同时命中 rate 和 volume，应返回 rate
        assert north_star_metric_kind("转化率GMV") == "rate"


# ============================================================
# planned_experiment_days
# ============================================================
class TestPlannedExperimentDays:
    def test_with_experiment_days_set(self):
        days, configured = planned_experiment_days({"experiment_days": 21})
        assert days == 21
        assert configured is True

    def test_without_experiment_days_default(self):
        days, configured = planned_experiment_days({})
        assert days == 14
        assert configured is False

    def test_none_sample_default(self):
        days, configured = planned_experiment_days(None)
        assert days == 14
        assert configured is False

    def test_experiment_days_zero_truthy_check(self):
        """experiment_days=0 是 falsy, 但函数直接取 sample.get("experiment_days"),
        0 是 falsy 所以走默认。"""
        days, configured = planned_experiment_days({"experiment_days": 0})
        assert days == 14
        assert configured is False

    def test_experiment_days_as_string(self):
        """experiment_days 可能是字符串，但 int() 应能转换。"""
        days, configured = planned_experiment_days({"experiment_days": "10"})
        assert days == 10
        assert configured is True


# ============================================================
# assign_experiment_day
# ============================================================
class TestAssignExperimentDay:
    def test_deterministic(self):
        """相同输入产生相同输出。"""
        a = assign_experiment_day("user_001", 7)
        b = assign_experiment_day("user_001", 7)
        assert a == b

    def test_range_1_to_days(self):
        """输出必须在 [1, days] 范围内。"""
        for i in range(100):
            d = assign_experiment_day(f"user_{i}", 7)
            assert 1 <= d <= 7

    def test_different_users_may_differ(self):
        """不同用户可能分配到不同天。"""
        days_set = {assign_experiment_day(f"user_{i}", 30) for i in range(200)}
        assert len(days_set) > 1

    def test_edge_one_day(self):
        """只有 1 天时所有用户都是 day 1。"""
        for i in range(20):
            assert assign_experiment_day(f"user_{i}", 1) == 1

    def test_large_days_ok(self):
        d = assign_experiment_day("user_abc", 365)
        assert 1 <= d <= 365

    def test_non_string_user_id(self):
        """非字符串 ID 也能处理。"""
        d1 = assign_experiment_day(12345, 10)
        d2 = assign_experiment_day(12345, 10)
        assert d1 == d2
        assert 1 <= d1 <= 10

    def test_distribution_reasonably_uniform(self):
        """500 用户 × 5 天 期望每 ~100。"""
        counts = np.zeros(5)
        for i in range(500):
            d = assign_experiment_day(f"uid_{i}", 5)
            counts[d - 1] += 1
        # 每个至少 50（足够宽松以防偶然失败）
        assert all(c >= 50 for c in counts), f"分布不均: {counts}"


# ============================================================
# assign_experiment_day_by_rank
# ============================================================
class TestAssignExperimentDayByRank:
    def test_first_user_day_1(self):
        assert assign_experiment_day_by_rank(0, 100, 7) == 1

    def test_last_user_day_max(self):
        """最后一个 user (rank = total - 1) 应在最后一天。"""
        assert assign_experiment_day_by_rank(99, 100, 7) == 7

    def test_uniform_distribution(self):
        """10 用户 / 5 天 = 每天 2 人。"""
        result = [assign_experiment_day_by_rank(i, 10, 5) for i in range(10)]
        assert result == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]

    def test_days_exceed_total(self):
        """实验天数多于用户时，用户均匀分布在日范围上。"""
        result = [assign_experiment_day_by_rank(i, 3, 5) for i in range(3)]
        # 3 users, 5 days: evenly stretched → [1, 2, 4]
        assert result == [1, 2, 4]
        assert all(1 <= d <= 5 for d in result)

    def test_uniform_large(self):
        """1000 users / 10 days = 100 per day。"""
        result = [assign_experiment_day_by_rank(i, 1000, 10) for i in range(1000)]
        for day in range(1, 11):
            count = sum(1 for d in result if d == day)
            assert count == 100

    def test_zero_rank_clamped_sensibly(self):
        """rank=0 始终为 day 1。"""
        # rank 为负数不应出现，但若出现会被 int() 转 0
        assert assign_experiment_day_by_rank(0, 100, 7) == 1

    def test_rank_out_of_range(self):
        """rank >= total 仍在合法天数内（最大 day）。"""
        d = assign_experiment_day_by_rank(100, 100, 7)
        assert d == 7

        d2 = assign_experiment_day_by_rank(200, 100, 7)
        assert d2 == 7

    def test_one_day_experiment(self):
        for i in range(100):
            assert assign_experiment_day_by_rank(i, 100, 1) == 1

    def test_single_user(self):
        assert assign_experiment_day_by_rank(0, 1, 7) == 1

    def test_bad_total_guarded(self):
        """total <= 0 时 max(int(total), 1) → n=1。
        rank=0 总是 day 1；rank >= n 被 min(days, ...) 钳制到最大天。"""
        assert assign_experiment_day_by_rank(0, 0, 7) == 1
        # n=1, rank=5, days=7 → (5*7)//1+1 = 36, min(7, 36) = 7
        assert assign_experiment_day_by_rank(5, -5, 7) == 7

    def test_bad_days_guarded(self):
        """days <= 0 时 max(int(days), 1) → 1。"""
        assert assign_experiment_day_by_rank(50, 100, 0) == 1
        assert assign_experiment_day_by_rank(50, 100, -3) == 1


# ============================================================
# planned_total_sample
# ============================================================
class TestPlannedTotalSample:
    def test_with_explicit_total(self):
        sample = {"n": 100, "total_sample": 500}
        assert planned_total_sample(sample) == 500

    def test_standard_ab(self):
        sample = {"n": 200, "exp_design": "标准 AB 实验"}
        assert planned_total_sample(sample) == 400  # n * 2

    def test_standard_ab_overrides_version_count(self):
        """标准 AB 实验强制 version_count=2，忽略已设值。"""
        sample = {"n": 200, "exp_design": "标准 AB 实验", "version_count": 5}
        assert planned_total_sample(sample) == 400

    def test_multi_arm_with_version_count(self):
        sample = {"n": 200, "version_count": 4}
        assert planned_total_sample(sample) == 800

    def test_none_or_empty(self):
        assert planned_total_sample(None) is None
        assert planned_total_sample({}) is None

    def test_n_is_none(self):
        assert planned_total_sample({"n": None}) is None

    def test_missing_version_count(self):
        """非标准 AB 且未设置 version_count → None。"""
        sample = {"n": 200}
        assert planned_total_sample(sample) is None

    def test_total_sample_zero(self):
        """total_sample=0 是 falsy，应走 n*version_count 路径。"""
        sample = {"n": 100, "total_sample": 0, "version_count": 3}
        assert planned_total_sample(sample) == 300


# ============================================================
# resolve_ab_pool_n_users
# ============================================================
class TestResolveABPoolNUsers:
    def test_default_when_no_sample(self):
        assert resolve_ab_pool_n_users(
            None, mode="seamless", treatment_pct=50, control_pct=50, default_n_users=10_000
        ) == 10_000

    def test_seamless_mode_proportion(self):
        """seamless 模式按流量占比反推全量。"""
        sample = {"n": 100, "exp_design": "标准 AB 实验"}
        # total = 200, frac = 100/100 = 1.0 → 200
        n = resolve_ab_pool_n_users(
            sample, mode="seamless", treatment_pct=50, control_pct=50, default_n_users=10_000,
        )
        assert n == 200

    def test_seamless_mode_small_fraction(self):
        """流量占比小 → 反推大池子。"""
        sample = {"n": 100, "exp_design": "标准 AB 实验"}
        # total = 200, frac = 10/100 = 0.1 → ceil(200/0.1) = 2000
        n = resolve_ab_pool_n_users(
            sample, mode="seamless", treatment_pct=5, control_pct=5, default_n_users=10_000,
        )
        assert n == 2000

    def test_seamless_zero_traffic_defaults(self):
        """流量占比为 0 → fallback default_n_users。"""
        sample = {"n": 100, "exp_design": "标准 AB 实验"}
        n = resolve_ab_pool_n_users(
            sample, mode="seamless", treatment_pct=0, control_pct=0, default_n_users=10_000,
        )
        assert n == 10_000

    def test_non_seamless_returns_total(self):
        """非 seamless 直接返回 total。"""
        sample = {"n": 100, "exp_design": "标准 AB 实验"}
        n = resolve_ab_pool_n_users(
            sample, mode="ramp", treatment_pct=10, control_pct=10, default_n_users=10_000,
        )
        assert n == 200

    def test_custom_default(self):
        n = resolve_ab_pool_n_users(
            None, mode="seamless", treatment_pct=50, control_pct=50, default_n_users=50_000,
        )
        assert n == 50_000

    def test_n_users_at_least_total(self):
        """返回的 n_users 不应小于 total。"""
        sample = {"n": 5000, "exp_design": "标准 AB 实验"}
        # total = 10000, frac=1.0 → max(10000, 10000) = 10000
        n = resolve_ab_pool_n_users(
            sample, mode="seamless", treatment_pct=50, control_pct=50,
        )
        assert n >= 10000
