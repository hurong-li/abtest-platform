"""灰度阶段：请求级随机模拟引擎 + 真实 CSV 监控。"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CHANGE_TYPES: List[str] = [
    "前端样式/UI调整",
    "前端逻辑变更（JS）",
    "后端接口逻辑变更",
    "数据库查询变更",
    "依赖服务升级",
    "配置变更",
    "基础设施变更",
    "内容/文案变更",
    "机器学习模型更新",
]

CHANGE_TYPE_DOCS: Dict[str, Dict[str, str]] = {
    "前端逻辑变更（JS）": {
        "definition": "修改浏览器端执行的 JavaScript，不涉及后端 API；影响交互、上报或动态渲染。",
        "example": "点击按钮后先校验表单再提交（原为直接提交）。",
    },
    "后端接口逻辑变更": {
        "definition": "修改服务端 API 处理逻辑，可能影响业务规则、计算或返回结构。",
        "example": "推荐接口从「基于热度」改为「基于协同过滤」。",
    },
    "数据库查询变更": {
        "definition": "修改 SQL/NoSQL 查询，如关联表、索引或聚合方式。",
        "example": "订单列表增加「最近 3 个月」过滤（原为全部）。",
    },
    "依赖服务升级": {
        "definition": "升级第三方库、中间件或基础服务版本（Redis、MySQL、MQ 等）。",
        "example": "RPC 框架从 Dubbo 2.7 升级到 3.0。",
    },
    "配置变更": {
        "definition": "修改配置中心参数或实验开关，通常不涉及代码发版。",
        "example": "「购物车最大商品数」从 20 改为 50。",
    },
    "基础设施变更": {
        "definition": "修改服务器、网络、容器编排或存储等底层资源/架构。",
        "example": "应用从虚拟机迁移到 K8s。",
    },
    "内容/文案变更": {
        "definition": "修改静态文本、图片、视频等非代码资源，通常无需前后端发版。",
        "example": "按钮文案从「立即购买」改为「马上抢购」。",
    },
    "机器学习模型更新": {
        "definition": "替换在线推理模型或特征流程，涉及模型版本管理。",
        "example": "点击率预测模型从 LR 升级到 DeepFM。",
    },
    "前端样式/UI调整": {
        "definition": "修改 CSS、布局、字体、颜色等视觉表现，不改变交互逻辑。",
        "example": "按钮颜色从蓝色改为红色。",
    },
}


def change_type_detail_lines(change_type: str) -> Tuple[str, str]:
    doc = CHANGE_TYPE_DOCS.get(change_type, {})
    return doc.get("definition", "—"), doc.get("example", "—")


def change_type_reference_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for name in CHANGE_TYPES:
        definition, example = change_type_detail_lines(name)
        rows.append(
            {
                "改动类型": name,
                "定义": definition,
                "典型 A/B 实验案例": example,
            }
        )
    return rows



# 按改动类型的 4 项技术指标 + 阈值 (low, high, unit)
CHANGE_TYPE_METRICS: Dict[str, List[Tuple[str, float, float, str]]] = {
    "前端样式/UI调整": [
        ("资源加载失败率", 0.005, 0.02, "rate"),
        ("JS 异常率", 0.0001, 0.0005, "rate"),
        ("首屏时间", 1000.0, 2000.0, "latency_ms"),
        ("布局偏移CLS", 0.10, 0.25, "score"),
    ],
    "前端逻辑变更（JS）": [
        ("JS 异常率", 0.0002, 0.0010, "rate"),
        ("长任务占比", 0.05, 0.15, "rate"),
        ("首屏可交互时间", 1500.0, 3000.0, "latency_ms"),
        ("API 错误率", 0.001, 0.005, "rate"),
    ],
    "后端接口逻辑变更": [
        ("P99 响应时间", 150.0, 300.0, "latency_ms"),
        ("HTTP 5xx 错误率", 0.0005, 0.0020, "rate"),
        ("业务错误码率", 0.001, 0.005, "rate"),
        ("日志丢失率", 0.00005, 0.0002, "rate"),
    ],
    "数据库查询变更": [
        ("慢查询占比", 0.05, 0.15, "rate"),
        ("P99 响应时间", 50.0, 200.0, "latency_ms"),
        ("数据库连接数使用率", 0.60, 0.80, "rate"),
        ("锁等待时间", 50.0, 200.0, "latency_ms"),
    ],
    "依赖服务升级": [
        ("下游调用P99", 200.0, 500.0, "latency_ms"),
        ("下游超时率", 0.001, 0.005, "rate"),
        ("下游错误率", 0.001, 0.005, "rate"),
        ("熔断触发次数", 1.0, 3.0, "count_per_hour"),
    ],
    "配置变更": [
        ("P99 响应时间", 150.0, 300.0, "latency_ms"),
        ("配置错误率", 0.0001, 0.0005, "rate"),
        ("业务指标突跳幅度", 0.10, 0.20, "rate"),
        ("配置覆盖率", 0.95, 0.99, "rate"),
    ],
    "基础设施变更": [
        ("P99 响应时间", 150.0, 300.0, "latency_ms"),
        ("HTTP 5xx 错误率", 0.0005, 0.0020, "rate"),
        ("CPU 使用率", 0.60, 0.80, "rate"),
        ("内存使用率", 0.70, 0.85, "rate"),
    ],
    "内容/文案变更": [
        ("资源加载失败率", 0.005, 0.02, "rate"),
        ("JS 异常率", 0.0001, 0.0005, "rate"),
        ("渲染错误率", 0.0001, 0.0005, "rate"),
        ("首屏时间", 1000.0, 2000.0, "latency_ms"),
    ],
    "机器学习模型更新": [
        ("推理P99耗时", 500.0, 1000.0, "latency_ms"),
        ("推理超时率", 0.001, 0.005, "rate"),
        ("CPU 使用率", 0.80, 0.90, "rate"),
        ("API 错误率", 0.001, 0.005, "rate"),
    ],
}

def get_thresholds_for(change_type: str) -> Dict[str, Dict[str, Any]]:
    """获取指定改动类型的技术指标阈值映射。"""
    metrics = CHANGE_TYPE_METRICS.get(change_type, CHANGE_TYPE_METRICS["后端接口逻辑变更"])
    return {name: {"low": low, "high": high, "unit": unit} for name, low, high, unit in metrics}

def get_metric_names_for(change_type: str) -> List[str]:
    """获取指定改动类型的指标名称列表。"""
    metrics = CHANGE_TYPE_METRICS.get(change_type, CHANGE_TYPE_METRICS["后端接口逻辑变更"])
    return [m[0] for m in metrics]



# 每个改动类型下各指标的敏感系数（从用户规格）
METRIC_SENSITIVITY: Dict[str, Dict[str, float]] = {
    "前端样式/UI调整": {"资源加载失败率": 1.2, "JS 异常率": 0.7, "首屏时间": 1.5, "布局偏移CLS": 1.5},
    "前端逻辑变更（JS）": {"JS 异常率": 1.5, "长任务占比": 1.2, "首屏可交互时间": 1.2, "API 错误率": 0.9},
    "后端接口逻辑变更": {"P99 响应时间": 1.5, "HTTP 5xx 错误率": 1.3, "业务错误码率": 1.2, "日志丢失率": 0.7},
    "数据库查询变更": {"慢查询占比": 1.5, "P99 响应时间": 1.5, "数据库连接数使用率": 1.2, "锁等待时间": 1.3},
    "依赖服务升级": {"下游调用P99": 1.5, "下游超时率": 1.3, "下游错误率": 1.3, "熔断触发次数": 1.2},
    "配置变更": {"P99 响应时间": 1.5, "配置错误率": 1.3, "业务指标突跳幅度": 1.2, "配置覆盖率": 1.0},
    "基础设施变更": {"P99 响应时间": 1.3, "HTTP 5xx 错误率": 1.3, "CPU 使用率": 1.5, "内存使用率": 1.5},
    "内容/文案变更": {"资源加载失败率": 0.8, "JS 异常率": 0.3, "渲染错误率": 1.5, "首屏时间": 0.8},
    "机器学习模型更新": {"推理P99耗时": 1.5, "推理超时率": 1.3, "CPU 使用率": 1.2, "API 错误率": 1.4},
}

CSV_REQUIRED_COLUMNS = [
    "timestamp",
    "user_id",
    "variant",
]

CODE_QUALITY_SCORE_INTRO = (
    "分数越低，灰度模拟中技术指标波动越大。"
    "各改动类型有专属评分维度和 4 项监控指标。"
    "仅影响灰度阶段技术监控模拟，不改变 A/B 业务指标检验逻辑。"
)

# 每种改动类型的评分定义
CHANGE_TYPE_SCORE_CONFIG: Dict[str, Dict[str, Any]] = {
    "前端样式/UI调整": {
        "label": "代码质量评分",
        "meaning": "CSS/HTML 整洁度、可维护性、规范遵守",
        "default": 80,
    },
    "前端逻辑变更（JS）": {
        "label": "代码质量评分",
        "meaning": "JS 健壮性、错误处理、复杂度",
        "default": 75,
    },
    "后端接口逻辑变更": {
        "label": "代码质量评分",
        "meaning": "测试覆盖率、异常处理、性能考量",
        "default": 70,
    },
    "数据库查询变更": {
        "label": "查询复杂度评分",
        "meaning": "SQL 复杂度（关联表数、全表扫描、索引使用）",
        "default": 60,
    },
    "依赖服务升级": {
        "label": "兼容性风险评分",
        "meaning": "升级破坏性变更程度、回退方案",
        "default": 50,
    },
    "配置变更": {
        "label": "配置影响评分",
        "meaning": "影响范围（全局/局部）、重启需求、回滚难度",
        "default": 30,
    },
    "基础设施变更": {
        "label": "变更风险评分",
        "meaning": "涉及节点比例、回滚复杂度、历史故障率",
        "default": 40,
    },
    "内容/文案变更": {
        "label": "内容风险评分",
        "meaning": "法律合规风险、用户理解影响、错误严重性",
        "default": 10,
    },
    "机器学习模型更新": {
        "label": "模型风险评分",
        "meaning": "离线评估效果、特征偏移、线上验证充分度",
        "default": 35,
    },
}

def get_score_config(change_type: str) -> Dict[str, Any]:
    """获取指定改动类型的评分配置。"""
    return CHANGE_TYPE_SCORE_CONFIG.get(
        change_type,
        {"label": "代码质量评分", "meaning": "代码实现质量", "default": 80},
    )

def _split_users_df(split_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not split_rows:
        return pd.DataFrame(columns=["user_id", "variant", "stratum"])
    df = pd.DataFrame(split_rows)
    uid_col = "user_id" if "user_id" in df.columns else "unit_id"
    if uid_col not in df.columns:
        return pd.DataFrame(columns=["user_id", "variant", "stratum"])
    out = pd.DataFrame(
        {
            "user_id": df[uid_col].astype(str),
            "variant": df["version"].astype(str) if "version" in df.columns else "对照组",
            "stratum": df["stratum"].astype(str) if "stratum" in df.columns else "",
        }
    )
    return out.drop_duplicates(subset=["user_id"])


def is_treatment_variant(variant: str, control_label: str) -> bool:
    return str(variant) != str(control_label)


def simulate_request_window(
    split_rows: List[Dict[str, Any]],
    *,
    hours: float,
    start_hour: float,
    change_type: str,
    code_quality: float,
    requests_per_user_per_hour: float,
    control_label: str,
    seed: int,
    existing: Optional[pd.DataFrame] = None,
    variant_config_map: Optional[Dict[str, Dict[str, Any]]] = None,
    traffic_pct: float = 100.0,
    stage_index: int = 0,
) -> pd.DataFrame:
    users = _split_users_df(split_rows)
    if users.empty:
        return existing.copy() if existing is not None else pd.DataFrame()

    rng = np.random.default_rng(seed + int(start_hour * 100))
    n_users = len(users)
    expected_requests = max(1, int(round(n_users * requests_per_user_per_hour * hours)))
    user_idx = rng.integers(0, n_users, size=expected_requests)
    gray_rate = max(0.0, min(1.0, float(traffic_pct) / 100.0))

    rows: List[Dict[str, Any]] = []
    for i in range(expected_requests):
        u = users.iloc[int(user_idx[i])]
        assigned_variant = str(u["variant"])
        stratum = str(u.get("stratum", ""))
        in_gray = rng.random() < gray_rate
        if in_gray:
            variant = assigned_variant
        else:
            variant = control_label
        treatment = is_treatment_variant(variant, control_label)
        if treatment and variant_config_map and variant in variant_config_map:
            vcfg = variant_config_map[variant]
            arm_change_type = str(vcfg.get("change_type", change_type))
            arm_code_quality = float(vcfg.get("code_quality", code_quality))
        else:
            arm_change_type = change_type
            arm_code_quality = code_quality
        ts_hour = start_hour + rng.random() * hours
        # 时间暴露 + 流量比例 → 波动区间 → 中位数 + 噪声
        qf = max(0.0, min(1.0, (100.0 - arm_code_quality) / 100.0))
        base_risk = CHANGE_TYPE_BASE_RISK.get(arm_change_type, 0.25)
        exp_period = EXPOSURE_PERIOD.get(arm_change_type, 24.0)
        ct_metrics = CHANGE_TYPE_METRICS.get(arm_change_type, CHANGE_TYPE_METRICS["后端接口逻辑变更"])
        sensitivities = METRIC_SENSITIVITY.get(arm_change_type, {})
        extra_cols = {}
        for mname, low, high, unit in ct_metrics:
            sens = sensitivities.get(mname, 1.0)
            if treatment:
                risk_amplification = 1.0 + qf * (sens - 1.0)
                risk_amplification = max(0.2, min(3.0, risk_amplification))
                # 实际暴露 = 时间暴露 × 流量覆盖
                time_exposure = min((start_hour + hours * 0.5) / exp_period, 1.0)
                traffic_coverage = min(float(traffic_pct) / 20.0, 1.0)
                actual_exposure = time_exposure * traffic_coverage
                # 波动幅度
                volatility = base_risk * risk_amplification * actual_exposure
                volatility = max(0.0, min(0.8, volatility))
                # 中位数 = low×(0.5 + base_risk×实际暴露×风险放大×敏感系数×0.5)
                center = low * (0.5 + base_risk * actual_exposure * sens * 2.0)
                spread = low * base_risk * actual_exposure * risk_amplification * 0.5
                val = center + rng.normal(0.0, max(spread, low * 0.02))
                if unit == "rate":
                    val = max(0.0, min(1.0, val))
            else:
                # 旧版本（对照组）：三角分布 + 样本量波动
                # 基准值 = 低风险阈值的一半（典型正常值）
                baseline = low * 0.5
                lo_bound = baseline * 0.8   # 健康区间下限
                hi_bound = low               # 健康区间上限（不超低风险线）
                # 三角分布：以基准值为中心
                val = rng.triangular(lo_bound, baseline, hi_bound)
                # 样本量相关的自然波动
                n_sample = max(10, expected_requests)
                sample_error = 1.0 / np.sqrt(n_sample) * 0.3
                val *= (1.0 + rng.uniform(-sample_error, sample_error))
                # 边界保护
                val = max(lo_bound, min(hi_bound, val))
                # 极低值保护
                if val <= 0:
                    val = low * 0.5
            val = max(0.0, val)
            if unit in ("rate", "score"):
                val = max(0.0, min(1.0 if unit == "rate" else 10.0, val))
            extra_cols[mname] = val
        rows.append(
            {
                "timestamp_hour": ts_hour,
                "user_id": u["user_id"],
                "variant": variant,
                "stage_index": int(stage_index),
                "traffic_pct": float(traffic_pct),
                **extra_cols,
            }
        )

    new_df = pd.DataFrame(rows)
    if existing is not None and not existing.empty:
        result = pd.concat([existing, new_df], ignore_index=True)
    else:
        result = new_df
    # 旧数据缺失新列时用对照组公式补基线值（concat 后列存在但旧行是 NaN）
    ct_metrics = CHANGE_TYPE_METRICS.get(change_type, CHANGE_TYPE_METRICS["后端接口逻辑变更"])
    for mname, low, high, unit in ct_metrics:
        if mname in result.columns and result[mname].isna().any():
            fill_rng = np.random.default_rng(seed + hash(mname) % 10000)
            baseline = low * 0.5
            nan_mask = result[mname].isna()
            n_nan = int(nan_mask.sum())
            fill_vals = fill_rng.triangular(baseline * 0.8, baseline, low, size=n_nan)
            result.loc[nan_mask, mname] = fill_vals
        elif mname not in result.columns:
            fill_rng = np.random.default_rng(seed + hash(mname) % 10000)
            baseline = low * 0.5
            result[mname] = fill_rng.triangular(baseline * 0.8, baseline, low, size=len(result))
    return result


def validate_upload_csv(df: pd.DataFrame) -> Tuple[bool, str]:
    missing = [c for c in CSV_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"缺少必需列：{', '.join(missing)}"
    # 检查是否有至少一个技术指标列
    known_metrics = set(m[0] for ct in CHANGE_TYPE_METRICS.values() for m in ct)
    metric_cols = [c for c in df.columns if c in known_metrics]
    if not metric_cols:
        return False, "未检测到任何技术指标列，请确保 CSV 包含当前改动类型对应的监控指标列。"
    return True, ""


def normalize_upload_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"])
    out["user_id"] = out["user_id"].astype(str)
    out["variant"] = out["variant"].astype(str)
    # 已知技术指标名（用于类型推断）
    known_metrics = set(m[0] for ct in CHANGE_TYPE_METRICS.values() for m in ct)
    skip_cols = {"timestamp", "user_id", "variant", "timestamp_hour"}
    for col in out.columns:
        if col in skip_cols:
            continue
        # 所有指标列统一转数值（技术指标 + 核心指标 + 护栏指标）
        if col in known_metrics and (col.endswith("率") or col.endswith("占比") or col == "熔断触发次数"):
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).clip(0, None)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)
    out["timestamp_hour"] = (
        out["timestamp"] - out["timestamp"].min()
    ).dt.total_seconds() / 3600.0
    return out


def aggregate_metrics(requests: pd.DataFrame) -> Dict[str, float]:
    """聚合所有技术指标（延迟类用 P99，率/计数类用均值）。"""
    if requests is None or requests.empty:
        return {}
    # 从 CHANGE_TYPE_METRICS 推断每个指标的单位
    metric_units: Dict[str, str] = {}
    for ct_metrics in CHANGE_TYPE_METRICS.values():
        for name, low, high, unit in ct_metrics:
            metric_units[name] = unit
    result: Dict[str, float] = {}
    for col in requests.columns:
        if col not in metric_units:
            continue
        unit = metric_units[col]
        if unit == "latency_ms":
            # 延迟类 → P99
            val = float(np.percentile(requests[col].dropna(), 99)) if len(requests[col].dropna()) > 0 else 0.0
        elif unit == "count_per_hour":
            # 计数类 → 均值（每小时次数）
            val = float(requests[col].mean()) if not requests[col].isna().all() else 0.0
        else:
            # 率类 / 分数类 → 均值
            val = float(requests[col].mean()) if not requests[col].isna().all() else 0.0
        result[col] = val if not np.isnan(val) else 0.0
    return result



# 每个改动类型的整体基础风险（值越大越危险）
CHANGE_TYPE_BASE_RISK: Dict[str, float] = {
    "前端样式/UI调整": 0.15,
    "前端逻辑变更（JS）": 0.25,
    "后端接口逻辑变更": 0.30,
    "数据库查询变更": 0.35,
    "依赖服务升级": 0.30,
    "配置变更": 0.20,
    "基础设施变更": 0.45,
    "内容/文案变更": 0.10,
    "机器学习模型更新": 0.35,
}


# 每个改动类型的预计暴露周期（小时）
EXPOSURE_PERIOD: Dict[str, float] = {
    "前端样式/UI调整": 4.0, "前端逻辑变更（JS）": 4.0,
    "后端接口逻辑变更": 24.0, "数据库查询变更": 24.0,
    "依赖服务升级": 24.0, "配置变更": 4.0,
    "基础设施变更": 48.0, "内容/文案变更": 24.0,
    "机器学习模型更新": 48.0,
}

def classify_metric_level(name: str, value: float, thresholds: dict = None) -> str:
    if thresholds is None:
        thresholds = get_thresholds_for("后端接口逻辑变更")
    th = thresholds.get(name, {"low": 999, "high": 999, "unit": "rate"})
    if th.get("unit") in ("rate", "score"):
        if value > th["high"]:
            return "high"
        if value > th["low"]:
            return "medium"
        return "low"
    if value > th["high"]:
        return "high"
    if value > th["low"]:
        return "medium"
    return "low"


def evaluate_tech_thresholds(metrics: Dict[str, float], change_type: str = "后端接口逻辑变更") -> Dict[str, Any]:
    thresholds = get_thresholds_for(change_type)
    levels: Dict[str, str] = {}
    for name in thresholds:
        if name in metrics:
            levels[name] = classify_metric_level(name, metrics[name], thresholds)
    has_high = any(v == "high" for v in levels.values())
    has_medium = any(v == "medium" for v in levels.values())
    all_low = all(v == "low" for v in levels.values())
    return {
        "metrics": metrics,
        "levels": levels,
        "has_high": has_high,
        "has_medium": has_medium,
        "all_low": all_low,
        "tech_pass": not has_high,
        "auto_pause": has_high,
        "can_auto_advance": all_low,
    }


def metrics_to_eval_results(eval_out: Dict[str, Any], change_type: str = "后端接口逻辑变更") -> List[Dict[str, str]]:
    """转换为 experiment_launch 表格展示格式。"""
    icon_map = {"low": "✅", "medium": "⚠️", "high": "❌"}
    label_map = {"low": "正常", "medium": "警告", "high": "严重"}
    thresholds = get_thresholds_for(change_type)
    rows = []
    for name in get_metric_names_for(change_type):
        val = eval_out.get("metrics", {}).get(name, 0.0)
        lvl = (eval_out.get("levels") or {}).get(name, "low")
        th = thresholds.get(name, {"unit": "rate"})
        if th.get("unit") in ("latency_ms",):
            disp = f"{val:.1f} ms"
        elif th.get("unit") in ("rate", "score"):
            disp = f"{val * 100:.4f}%"
        elif th.get("unit") == "count_per_hour":
            disp = f"{val:.1f} 次/h"
        else:
            disp = f"{val:.4f}"
        rows.append(
            {
                "指标": name,
                "当前值": disp,
                "风险": icon_map[lvl] + " " + label_map[lvl],
                "说明": _threshold_hint(name, lvl, change_type),
            }
        )
    return rows


def _threshold_hint(name: str, level: str, change_type: str = "后端接口逻辑变更") -> str:
    thresholds = get_thresholds_for(change_type)
    th = thresholds.get(name, {"low": 0, "high": 0, "unit": "rate"})
    if level == "high":
        return "已达高风险阈值，建议暂停灰度。"
    if level == "medium":
        return "已达中风险，建议人工关注。"
    if th.get("unit") in ("rate", "score"):
        return f"低于 {th['low']*100:.3f}%（低风险）"
    unit = " ms" if th.get("unit") == "latency_ms" else ""
    return f"低于 {th['low']:.0f}{unit}（低风险）"


def hourly_trend(requests: pd.DataFrame) -> pd.DataFrame:
    if requests is None or requests.empty:
        return pd.DataFrame()
    df = requests.copy()
    df["hour_bucket"] = df["timestamp_hour"].astype(int)
    rows = []
    for hour, grp in df.groupby("hour_bucket"):
        m = aggregate_metrics(grp)
        row = {"hour": hour}
        if "HTTP 5xx 错误率" in m:
            row["HTTP 5xx 错误率(%)"] = m["HTTP 5xx 错误率"] * 100
        if "P99 响应时间" in m:
            row["P99 响应时间(ms)"] = m["P99 响应时间"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("hour")
