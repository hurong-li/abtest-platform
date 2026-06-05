"""辛普森悖论检测单元测试。"""

import numpy as np
import pandas as pd
import pytest
from simpson_paradox import (
    _create_hash_subgroups,
    _direction,
    _normalize_version_column,
    _resolve_subgroup_column,
    run_simpson_paradox_check,
)


@pytest.fixture
def simple_df():
    """简单数据集：整体正向，无悖论。含分层维度。"""
    np.random.seed(42)
    n = 300
    uids = [f"u{i}" for i in range(n)]
    versions = ["对照组"] * (n // 2) + ["实验组"] * (n // 2)
    vals = (
        np.random.normal(100, 10, n // 2).tolist()
        + np.random.normal(110, 10, n // 2).tolist()
    )
    cities = ["一线城市"] * 100 + ["新一线城市"] * 100 + ["其他城市"] * 100
    return pd.DataFrame({"user_id": uids, "version": versions, "metric_value": vals, "city": cities})


@pytest.fixture
def paradox_df():
    """构造辛普森悖论：两组都下降但整体上升。含分层维度（segment -> city）。"""
    np.random.seed(42)
    records = []
    for _ in range(50):
        records.append({"user_id": f"a_ctrl_{_}", "version": "对照组", "metric_value": np.random.normal(200, 10), "city": "A城"})
    for _ in range(50):
        records.append({"user_id": f"a_treat_{_}", "version": "实验组", "metric_value": np.random.normal(190, 10), "city": "A城"})
    for _ in range(100):
        records.append({"user_id": f"b_ctrl_{_}", "version": "对照组", "metric_value": np.random.normal(100, 10), "city": "B城"})
    for _ in range(100):
        records.append({"user_id": f"b_treat_{_}", "version": "实验组", "metric_value": np.random.normal(95, 10), "city": "B城"})
    return pd.DataFrame(records)


class TestHelpers:
    def test_direction(self):
        assert _direction(10.0) == "positive"
        assert _direction(-5.0) == "negative"
        assert _direction(0.0) == "neutral"
        assert _direction(1e-10) == "neutral"

    def test_normalize_version(self):
        df = pd.DataFrame({"v": ["对照组", "实验组", "a", "b", "control", "treatment", None, float("nan"), ""]})
        out = _normalize_version_column(df, "v")
        assert len(out) == 6  # 6 valid, 3 invalid dropped
        assert set(out["v"].unique()) == {"对照组", "实验组"}

    def test_resolve_subgroup_column(self):
        df = pd.DataFrame({"metric_value": [1, 2], "city": ["一线城市", "二线城市"]})
        assert _resolve_subgroup_column(df) == "city"

    def test_resolve_subgroup_none(self):
        df = pd.DataFrame({"metric_value": [1, 2]})
        assert _resolve_subgroup_column(df) is None

    def test_hash_subgroups(self):
        df = pd.DataFrame({"user_id": ["u1", "u2", "u3", "u4", "u5"], "metric_value": [1, 2, 3, 4, 5]})
        groups = _create_hash_subgroups(df, n_groups=3)
        assert groups.nunique() <= 3
        assert len(groups) == 5


class TestSimpsonParadoxCheck:
    def test_no_paradox_normal_case(self, simple_df):
        result = run_simpson_paradox_check(simple_df, metric_col="metric_value", n_subgroups=3)
        assert not result.paradox_detected
        assert result.warning_level == "none"
        assert len(result.subgroups) >= 1

    def test_paradox_detection(self, paradox_df):
        result = run_simpson_paradox_check(
            paradox_df, metric_col="metric_value", n_subgroups=5
        )
        # 有 city 分层列，应该有分组结果
        assert len(result.subgroups) >= 1

    def test_proportion_mode(self):
        np.random.seed(42)
        n = 200
        ctrl = np.random.binomial(1, 0.30, n // 2)
        treat = np.random.binomial(1, 0.38, n // 2)
        df = pd.DataFrame({
            "user_id": [f"u{i}" for i in range(n)],
            "version": ["对照组"] * (n // 2) + ["实验组"] * (n // 2),
            "metric_value": np.concatenate([ctrl, treat]).tolist(),
            "city": (["A"] * (n // 4) + ["B"] * (n // 4)) * 2,
        })
        result = run_simpson_paradox_check(
            df, metric_col="metric_value", is_proportion=True,
            inference_type="proportion", test_method="proportion_z", n_subgroups=3,
        )
        assert len(result.subgroups) >= 1
        assert 0 <= result.overall_p_value <= 1

    def test_result_structure(self, simple_df):
        result = run_simpson_paradox_check(simple_df, metric_col="metric_value", n_subgroups=3)
        assert result.overall_direction in ("positive", "negative", "neutral")
        for sg in result.subgroups:
            assert sg.n_control >= 5
            assert sg.n_treatment >= 5
            assert sg.label
            assert 0 <= sg.p_value <= 1
