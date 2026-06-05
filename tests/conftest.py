"""共享 fixtures + Streamlit mock，避免测试环境因缺少 streamlit 而导入失败。"""

import sys

import numpy as np
import pytest


# ---- Streamlit mock (autouse) ----
@pytest.fixture(autouse=True)
def _mock_streamlit():
    """占位 streamlit 模块，防止 splitting.py / metric_config.py 顶层 import 失败。"""
    if "streamlit" not in sys.modules:
        sys.modules["streamlit"] = type(sys)("streamlit")
    yield


# ---- 共享数据 fixtures ----
@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def sample_proportion(rng):
    """标准比例数据：100 vs 100，p1=0.30, p2=0.40"""
    c = (rng.random(100) < 0.30).astype(float)
    t = (rng.random(100) < 0.40).astype(float)
    return c, t


@pytest.fixture
def sample_normal(rng):
    """正态数据：200 vs 200, mean=10.0 vs 11.0, std=3"""
    c = rng.normal(10.0, 3.0, 200)
    t = rng.normal(11.0, 3.0, 200)
    return c, t


@pytest.fixture
def sample_identical(rng):
    """完全相同两组：检验应不显著。"""
    c = rng.normal(10.0, 2.0, 100)
    t = rng.normal(10.0, 2.0, 100)
    return c, t


@pytest.fixture
def sample_tiny():
    """最小样本：n=1 每组的极端情况。"""
    return np.array([5.0]), np.array([7.0])


@pytest.fixture
def sample_empty():
    """空数组边界。"""
    return np.array([]), np.array([])


@pytest.fixture
def sample_skewed(rng):
    """偏态数据：对数正态。"""
    c = rng.lognormal(1.0, 0.5, 150)
    t = rng.lognormal(1.2, 0.5, 150)
    return c, t


@pytest.fixture
def sample_count(rng):
    """计数数据：泊松。"""
    c = rng.poisson(5, 120)
    t = rng.poisson(7, 120)
    return c, t


@pytest.fixture
def sample_all_zero():
    """全零数据。"""
    return np.zeros(50), np.zeros(50)


@pytest.fixture
def sample_cross_extreme():
    """跨极端：全0 vs 全1。"""
    return np.zeros(30), np.ones(30)


@pytest.fixture
def guardrail_normal_rule():
    return {
        "name": "投诉率",
        "enabled": True,
        "bound_type": "双边",
        "threshold_mode": "绝对差异 (pp)",
        "limit_pp": 5.0,
        "limit_rel_pct": 20.0,
    }
