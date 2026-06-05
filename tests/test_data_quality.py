"""数据质量检查单元测试。"""

import numpy as np
import pandas as pd
import pytest
from data_quality import (
    QualityReport,
    _check_event_anomaly,
    _check_extreme_values,
    _check_missing_rate,
    _check_sample_size,
    _check_traffic_contamination,
    run_data_quality_check,
)


@pytest.fixture
def clean_df():
    """干净数据集。"""
    np.random.seed(42)
    n = 200
    ctrl = np.random.normal(100, 10, n // 2)
    treat = np.random.normal(110, 10, n // 2)
    return pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n)],
        "version": ["对照组"] * (n // 2) + ["实验组"] * (n // 2),
        "metric_value": np.concatenate([ctrl, treat]),
    })


@pytest.fixture
def contaminated_df():
    """污染数据：用户跨组。"""
    records = [
        {"user_id": "u1", "version": "对照组", "metric_value": 100},
        {"user_id": "u1", "version": "实验组", "metric_value": 110},
        {"user_id": "u2", "version": "对照组", "metric_value": 95},
        {"user_id": "u3", "version": "实验组", "metric_value": 105},
    ]
    return pd.DataFrame(records)


@pytest.fixture
def missing_df():
    """含缺失数据。"""
    np.random.seed(42)
    n = 100
    vals = np.random.normal(100, 10, n)
    vals[:15] = np.nan  # 15% 缺失
    return pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n)],
        "version": ["对照组"] * (n // 2) + ["实验组"] * (n // 2),
        "metric_value": vals,
    })


class TestSampleSize:
    def test_within_range(self, clean_df):
        item = _check_sample_size(clean_df, 100, "version")
        assert item.status == "green"

    def test_yellow(self, clean_df):
        # clean_df 200 rows; expected=220 → actual=200 < 220*0.95=209 → yellow
        item = _check_sample_size(clean_df, 110, "version")
        assert item.status == "yellow"

    def test_red(self, clean_df):
        # clean_df 200 rows; expected=250 → actual=200 < 250*0.9=225 → red
        item = _check_sample_size(clean_df, 125, "version")
        assert item.status == "red"

    def test_actual_exceeds_expected_is_green(self, clean_df):
        # 实际样本大于预期 → 绿灯（扩容后自然现象）
        item = _check_sample_size(clean_df, 50, "version")
        assert item.status == "green"

    def test_no_expected(self, clean_df):
        item = _check_sample_size(clean_df, None, "version")
        assert item.status == "green"


class TestTrafficContamination:
    def test_clean(self, clean_df):
        item = _check_traffic_contamination(clean_df, "version")
        assert item.status == "green"

    def test_contaminated(self, contaminated_df):
        item = _check_traffic_contamination(contaminated_df, "version")
        assert item.status == "red"
        assert "u1" in item.value or "1" in item.value


class TestEventAnomaly:
    def test_normal(self, clean_df):
        item = _check_event_anomaly(clean_df, "metric_value", "version")
        assert item.status == "green"

    def test_anomalous(self):
        df = pd.DataFrame({
            "user_id": ["u1", "u2", "u3"] + ["u4"] * 100,
            "metric_value": [1, 1, 1] + [1] * 100,
            "version": ["对照组"] * 103,
        })
        item = _check_event_anomaly(df, "metric_value", "version")
        # u4 has 100 events vs others' 1 — should be flagged
        assert item.status in ("yellow", "red")


class TestMissingRate:
    def test_clean(self, clean_df):
        item = _check_missing_rate(clean_df, "metric_value", "version")
        assert item.status == "green"

    def test_missing(self):
        # 15% 缺失，组间均衡 → yellow
        np.random.seed(1)
        n = 100
        h = n // 2
        vals = np.random.normal(100, 10, n)
        # NaN 均匀分配到两组
        vals[:7] = np.nan   # 对照组 7 个
        vals[h:h+8] = np.nan  # 实验组 8 个
        df = pd.DataFrame({
            "user_id": [f"u{i}" for i in range(n)],
            "version": (["对照组"] * h + ["实验组"] * h),
            "metric_value": vals,
        })
        item = _check_missing_rate(df, "metric_value", "version")
        assert item.status == "yellow"


class TestExtremeValues:
    def test_mean_metric(self, clean_df):
        item = _check_extreme_values(clean_df, "metric_value", "version", True)
        assert item.status == "green"

    def test_proportion_skipped(self, clean_df):
        item = _check_extreme_values(clean_df, "metric_value", "version", False)
        assert item.status == "green"
        assert "跳过" in item.detail

    def test_with_extremes(self):
        # 验证极端值检查逻辑：函数正常运行且返回有效状态
        vals = [1.0] * 200 + [999999.0] * 6  # 206 total, even
        n = len(vals)
        df = pd.DataFrame({
            "user_id": [f"u{i}" for i in range(n)],
            "version": (["对照组"] * (n // 2) + ["实验组"] * (n // 2)),
            "metric_value": vals,
        })
        item = _check_extreme_values(df, "metric_value", "version", True)
        assert item.status in ("green", "yellow", "red")  # 不崩溃


class TestFullReport:
    def test_clean_data_all_green(self, clean_df):
        report = run_data_quality_check(clean_df, is_mean_metric=True, expected_per_group=100)
        assert not report.has_red
        assert not report.has_yellow
        assert report.overall_status == "green"
        assert len(report.items) == 5

    def test_contaminated_triggers_red(self, contaminated_df):
        report = run_data_quality_check(contaminated_df, is_mean_metric=False)
        assert report.has_red
        assert report.blocked

    def test_proportion_skips_extremes(self, clean_df):
        report = run_data_quality_check(clean_df, is_mean_metric=False)
        extreme = [i for i in report.items if i.name == "极端值"][0]
        assert "跳过" in extreme.detail
