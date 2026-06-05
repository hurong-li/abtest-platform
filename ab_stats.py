"""A/B 统计量：样本量、流量分析、实验天数。"""

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

DATE_COLUMN_CANDIDATES = ["date", "日期", "day", "dt", "时间"]
VISIT_COLUMN_CANDIDATES = [
    "visits",
    "visit",
    "访问量",
    "traffic",
    "uv",
    "pv",
    "流量",
    "count",
    "users",
    "dau",
]


def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {str(c).lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in columns:
        col_l = str(col).lower()
        for cand in candidates:
            if cand.lower() in col_l:
                return col
    return None


def analyze_traffic_history_csv(df: pd.DataFrame) -> Dict[str, Any]:
    """从历史 CSV（日期 + 访问量）计算日均流量及波动范围。"""
    if df.empty:
        raise ValueError("CSV 为空。")

    date_col = _find_column(list(df.columns), DATE_COLUMN_CANDIDATES)
    visit_col = _find_column(list(df.columns), VISIT_COLUMN_CANDIDATES)
    if date_col is None:
        raise ValueError("未找到日期列，请确保 CSV 含 date / 日期 等列。")
    if visit_col is None:
        raise ValueError("未找到访问量列，请确保 CSV 含 visits / 访问量 / traffic 等列。")

    work = df[[date_col, visit_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[visit_col] = pd.to_numeric(work[visit_col], errors="coerce")
    work = work.dropna()
    if work.empty:
        raise ValueError("日期或访问量无法解析为有效数值。")

    daily = (
        work.groupby(work[date_col].dt.date)[visit_col]
        .sum()
        .astype(float)
        .sort_index()
    )
    if len(daily) < 1:
        raise ValueError("没有可用的按日汇总数据。")

    values = daily.values
    mean_v = float(np.mean(values))
    std_v = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    min_v = float(np.min(values))
    max_v = float(np.max(values))
    cv_pct = (std_v / mean_v * 100.0) if mean_v > 0 else 0.0

    return {
        "date_col": date_col,
        "visit_col": visit_col,
        "n_days": int(len(daily)),
        "mean_daily": mean_v,
        "std_daily": std_v,
        "min_daily": min_v,
        "max_daily": max_v,
        "cv_pct": cv_pct,
        "daily_series": daily,
    }


def calc_sample_size_mean(std: float, mde: float, alpha: float, power: float) -> Optional[int]:
    if std <= 0 or mde <= 0:
        return None
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = 2 * (z_alpha + z_beta) ** 2 * (std**2) / (mde**2)
    return int(np.ceil(n))


def calc_sample_size_proportion(p: float, mde: float, alpha: float, power: float) -> Optional[int]:
    if not 0 < p < 1 or mde <= 0:
        return None
    p1, p2 = p, p + mde
    if p2 <= 0 or p2 >= 1:
        return None
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    se_null = np.sqrt(2 * p * (1 - p))
    se_alt = np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    n = ((z_alpha * se_null + z_beta * se_alt) / (p2 - p1)) ** 2
    return int(np.ceil(n))


def parse_version_count(version_str: str, is_multi_arm: bool) -> Optional[int]:
    if not is_multi_arm:
        return 2
    if not version_str.strip():
        return None
    try:
        v = int(version_str.strip())
    except ValueError:
        return -1
    if v < 3:
        return -2
    return v


def calc_total_sample(n_per_group: int, version_count: int) -> int:
    return n_per_group * version_count


def calc_experiment_duration(
    total_sample: int, daily_traffic: float, min_days: int = 7
) -> Optional[Tuple[int, float]]:
    """按日均流量估算实验周期。"""
    if daily_traffic <= 0:
        return None
    raw_days = total_sample / daily_traffic
    experiment_days = max(min_days, math.ceil(raw_days))
    return experiment_days, raw_days


def experiment_traffic_pct(treatment_pct: float, control_pct: float) -> float:
    return max(0.0, min(100.0, float(treatment_pct) + float(control_pct)))


def daily_experiment_traffic(daily_site_traffic: float, experiment_traffic_pct: float) -> float:
    return daily_site_traffic * experiment_traffic_pct / 100.0


def planned_total_sample(sample: Optional[Dict[str, Any]]) -> Optional[int]:
    if not sample or sample.get("n") is None:
        return None
    if sample.get("total_sample"):
        return int(sample["total_sample"])
    n_per_group = int(sample["n"])
    version_count = sample.get("version_count")
    if sample.get("exp_design") == "标准 AB 实验":
        version_count = 2
    if not version_count:
        return None
    return calc_total_sample(n_per_group, int(version_count))


def resolve_ab_pool_n_users(
    sample: Optional[Dict[str, Any]],
    *,
    mode: str,
    treatment_pct: float,
    control_pct: float,
    default_n_users: int = 10_000,
) -> int:
    """根据规划总样本与进实验流量占比，推算全量用户池大小。"""
    total = planned_total_sample(sample)
    if not total:
        return default_n_users
    if mode == "seamless":
        frac = experiment_traffic_pct(treatment_pct, control_pct) / 100.0
        if frac <= 0:
            return default_n_users
        return max(int(math.ceil(total / frac)), total)
    return total


def assign_experiment_day_by_rank(rank: int, total: int, experiment_days: int) -> int:
    """将第 rank 个用户（0-based）分配到实验日，模拟按日均匀累计进组。"""
    n = max(int(total), 1)
    days = max(int(experiment_days), 1)
    return min(days, (int(rank) * days) // n + 1)


def assign_experiment_days_cumulative(
    df: pd.DataFrame,
    experiment_days: int,
    id_col: str = "user_id",
) -> pd.Series:
    """按用户 ID 稳定排序，将用户均匀分摊到各实验日（按日累计进组）。"""
    n = len(df)
    days = max(1, int(experiment_days))
    if n == 0:
        return pd.Series(dtype=int)
    if id_col not in df.columns:
        id_col = "unit_id" if "unit_id" in df.columns else None
    if id_col is None:
        return pd.Series(
            [assign_experiment_day_by_rank(i, n, days) for i in range(n)],
            index=df.index,
        )
    sorted_idx = df[id_col].astype(str).sort_values().index
    out = pd.Series(index=df.index, dtype=int)
    for rank, idx in enumerate(sorted_idx):
        out.at[idx] = assign_experiment_day_by_rank(rank, n, days)
    return out


def assign_experiment_day(user_id: Any, experiment_days: int) -> int:
    """兼容旧逻辑；新代码请用 assign_experiment_days_cumulative。"""
    days = max(int(experiment_days), 1)
    h = int(hashlib.md5(str(user_id).encode("utf-8")).hexdigest()[:8], 16)
    return (h % days) + 1


def core_metric_column(metric_name: str) -> str:
    """核心指标在明细表中的列名。"""
    return f"core_metric__{metric_name}"


def north_star_metric_kind(north_star: str) -> str:
    """北极星指标聚合/模拟类型。"""
    name = str(north_star or "")
    if any(k in name for k in ("率", "转化", "留存")):
        return "rate"
    if any(k in name for k in ("总额", "成交", "GMV", "gmv")):
        return "volume"
    if any(k in name for k in ("用户数", "人数", "MAU", "mau", "DAU", "dau")):
        return "user_count"
    return "count"


def planned_experiment_days(sample: Optional[Dict[str, Any]]) -> Tuple[int, bool]:
    """返回 (计划天数, 是否已在样本量计算中显式设定)。"""
    if sample and sample.get("experiment_days"):
        return int(sample["experiment_days"]), True
    return 14, False


def ab_business_metric_start_day(
    *,
    transition_mode: Optional[str] = None,
    rollout_hours: float = 0.0,
    gray_validation_hours: float = 0.0,
) -> int:
    """业务指标开始施加组间效应的实验日（此前为灰度，不检验核心/北极星）。"""
    if transition_mode != "seamless":
        return 0
    hours = rollout_hours if rollout_hours > 0 else gray_validation_hours
    if hours > 0:
        return max(0, int(math.ceil(hours / 24.0)))
    return 0


def ab_business_metric_start_day_from_session(session_state: Any) -> int:
    mode = session_state.get("ab_transition_mode")
    hours = float(session_state.get("rollout_total_elapsed_hours", 0.0))
    gv = (session_state.get("experiment_launch_config") or {}).get("gray_validation_stage") or {}
    gv_hours = float(gv.get("hours", 0) or 0)
    return ab_business_metric_start_day(
        transition_mode=mode,
        rollout_hours=hours,
        gray_validation_hours=gv_hours,
    )
