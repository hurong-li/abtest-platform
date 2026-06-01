"""灰度阶段：请求级随机模拟引擎 + 真实 CSV 监控。"""

from __future__ import annotations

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

# 基础风险系数 (http_5xx, p99, js, log_loss)，对照组使用全 0
RISK_TABLE: Dict[str, Tuple[float, float, float, float]] = {
    "前端样式/UI调整": (0.05, 0.02, 0.15, 0.00),
    "前端逻辑变更（JS）": (0.10, 0.05, 0.70, 0.05),
    "后端接口逻辑变更": (0.60, 0.50, 0.00, 0.10),
    "数据库查询变更": (0.40, 0.80, 0.00, 0.05),
    "依赖服务升级": (0.45, 0.45, 0.05, 0.25),
    "配置变更": (0.25, 0.15, 0.05, 0.15),
    "基础设施变更": (0.55, 0.60, 0.00, 0.20),
    "内容/文案变更": (0.01, 0.00, 0.05, 0.00),
    "机器学习模型更新": (0.15, 0.60, 0.02, 0.10),
}

METRIC_BASELINES = {
    "HTTP 5xx 错误率": {"baseline": 0.0001, "max_delta": 0.005, "unit": "rate"},
    "P99 响应时间": {"baseline": 50.0, "max_delta": 500.0, "unit": "latency_ms"},
    "JS 异常率": {"baseline": 0.00005, "max_delta": 0.002, "unit": "rate"},
    "日志丢失率": {"baseline": 0.00001, "max_delta": 0.001, "unit": "rate"},
}

# 阈值：低 / 中 / 高（与用户规格一致）
THRESHOLDS = {
    "HTTP 5xx 错误率": {"low": 0.0005, "high": 0.002, "unit": "rate"},
    "P99 响应时间": {"low": 150.0, "high": 300.0, "unit": "latency_ms"},
    "JS 异常率": {"low": 0.0001, "high": 0.0005, "unit": "rate"},
    "日志丢失率": {"low": 0.00005, "high": 0.0002, "unit": "rate"},
}

CSV_REQUIRED_COLUMNS = [
    "timestamp",
    "user_id",
    "variant",
    "http_5xx",
    "response_time_ms",
    "js_error",
    "log_loss",
]

CODE_QUALITY_SCORE_INTRO = (
    "评估该实验组改动的实现质量（0=风险最高，100=最稳健）。"
    "灰度模拟中会与「改动类型」共同决定 HTTP 5xx、P99 响应时间、"
    "JS 异常率、日志丢失率等技术指标的波动幅度：分数越低，模拟的技术风险越高。"
    "仅影响灰度阶段技术监控模拟，不改变 A/B 业务指标检验逻辑。"
)
CODE_QUALITY_SCORE_FORMULA = (
    "计算：质量因子=(100-评分)/100，风险系数=改动类型基础风险×(1+质量因子)。"
    "例：评分 80 → 质量因子 0.2 → 风险约为基础的 1.2 倍。"
)
CODE_QUALITY_SCORE_HELP = f"{CODE_QUALITY_SCORE_INTRO} {CODE_QUALITY_SCORE_FORMULA}"
CODE_QUALITY_FORMULA_COLOR = "#175CD3"


def code_quality_score_formula_html() -> str:
    """计算说明 HTML（蓝色，用于页面展示；悬停 tooltip 不支持着色）。"""
    return (
        f'<p style="font-size:0.82rem;color:{CODE_QUALITY_FORMULA_COLOR};'
        f'margin:0.15rem 0 0;line-height:1.5;">{CODE_QUALITY_SCORE_FORMULA}</p>'
    )


def quality_factor(code_quality: float) -> float:
    return max(0.0, min(1.0, (100.0 - float(code_quality)) / 100.0))


def final_risk_coefficients(
    change_type: str, code_quality: float, *, treatment: bool
) -> Dict[str, float]:
    if not treatment:
        base = (0.0, 0.0, 0.0, 0.0)
    else:
        base = RISK_TABLE.get(change_type, RISK_TABLE["内容/文案变更"])
    qf = quality_factor(code_quality)
    mult = 1.0 + qf
    return {
        "http_5xx": base[0] * mult,
        "p99": base[1] * mult,
        "js": base[2] * mult,
        "log_loss": base[3] * mult,
    }


def stratum_factor(stratum: Optional[str]) -> float:
    if not stratum or stratum == "":
        return 1.0
    h = abs(hash(str(stratum))) % 1000 / 1000.0
    return 0.8 + 0.4 * h


def variant_metric_params(
    change_type: str,
    code_quality: float,
    *,
    treatment: bool,
    stratum: Optional[str] = None,
) -> Dict[str, float]:
    risks = final_risk_coefficients(change_type, code_quality, treatment=treatment)
    sf = stratum_factor(stratum)
    http_r = min(1.0, risks["http_5xx"] * sf)
    p99_r = min(1.0, risks["p99"] * sf)
    js_r = min(1.0, risks["js"] * sf)
    log_r = min(1.0, risks["log_loss"] * sf)
    return {
        "http_5xx_prob": METRIC_BASELINES["HTTP 5xx 错误率"]["baseline"]
        + METRIC_BASELINES["HTTP 5xx 错误率"]["max_delta"] * http_r,
        "p99_mean_ms": METRIC_BASELINES["P99 响应时间"]["baseline"]
        + METRIC_BASELINES["P99 响应时间"]["max_delta"] * p99_r,
        "js_prob": METRIC_BASELINES["JS 异常率"]["baseline"]
        + METRIC_BASELINES["JS 异常率"]["max_delta"] * js_r,
        "log_loss_prob": METRIC_BASELINES["日志丢失率"]["baseline"]
        + METRIC_BASELINES["日志丢失率"]["max_delta"] * log_r,
    }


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
        params = variant_metric_params(
            arm_change_type,
            arm_code_quality,
            treatment=treatment,
            stratum=stratum if stratum else None,
        )
        http_err = int(rng.random() < params["http_5xx_prob"])
        js_err = int(rng.random() < params["js_prob"])
        log_loss = int(rng.random() < params["log_loss_prob"])
        mean_ms = params["p99_mean_ms"]
        sigma = max(1.0, mean_ms * 0.2)
        rt = float(rng.lognormal(mean=np.log(max(1.0, mean_ms)), sigma=sigma / mean_ms))
        ts_hour = start_hour + rng.random() * hours
        rows.append(
            {
                "timestamp_hour": ts_hour,
                "user_id": u["user_id"],
                "variant": variant,
                "stage_index": int(stage_index),
                "traffic_pct": float(traffic_pct),
                "http_5xx": http_err,
                "response_time_ms": rt,
                "js_error": js_err,
                "log_loss": log_loss,
            }
        )

    new_df = pd.DataFrame(rows)
    if existing is not None and not existing.empty:
        return pd.concat([existing, new_df], ignore_index=True)
    return new_df


def validate_upload_csv(df: pd.DataFrame) -> Tuple[bool, str]:
    missing = [c for c in CSV_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"缺少必需列：{', '.join(missing)}"
    return True, ""


def normalize_upload_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"])
    for col in ["http_5xx", "js_error", "log_loss"]:
        out[col] = out[col].astype(int).clip(0, 1)
    out["response_time_ms"] = out["response_time_ms"].astype(float)
    out["user_id"] = out["user_id"].astype(str)
    out["variant"] = out["variant"].astype(str)
    out["timestamp_hour"] = (
        out["timestamp"] - out["timestamp"].min()
    ).dt.total_seconds() / 3600.0
    return out


def aggregate_metrics(requests: pd.DataFrame) -> Dict[str, float]:
    if requests is None or requests.empty:
        return {
            "HTTP 5xx 错误率": METRIC_BASELINES["HTTP 5xx 错误率"]["baseline"],
            "P99 响应时间": METRIC_BASELINES["P99 响应时间"]["baseline"],
            "JS 异常率": METRIC_BASELINES["JS 异常率"]["baseline"],
            "日志丢失率": METRIC_BASELINES["日志丢失率"]["baseline"],
        }
    n = len(requests)
    return {
        "HTTP 5xx 错误率": float(requests["http_5xx"].sum()) / n,
        "P99 响应时间": float(np.percentile(requests["response_time_ms"], 99)),
        "JS 异常率": float(requests["js_error"].sum()) / n,
        "日志丢失率": float(requests["log_loss"].sum()) / n,
    }


def classify_metric_level(name: str, value: float) -> str:
    th = THRESHOLDS[name]
    if th["unit"] == "rate":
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


def evaluate_tech_thresholds(metrics: Dict[str, float]) -> Dict[str, Any]:
    levels: Dict[str, str] = {}
    for name in THRESHOLDS:
        levels[name] = classify_metric_level(name, metrics[name])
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


def metrics_to_eval_results(eval_out: Dict[str, Any]) -> List[Dict[str, str]]:
    """转换为 experiment_launch 表格展示格式。"""
    icon_map = {"low": "✅", "medium": "⚠️", "high": "❌"}
    label_map = {"low": "正常", "medium": "警告", "high": "严重"}
    rows = []
    for name, val in eval_out["metrics"].items():
        lvl = eval_out["levels"][name]
        if name == "P99 响应时间":
            disp = f"{val:.1f} ms"
        else:
            disp = f"{val * 100:.4f}%"
        rows.append(
            {
                "指标": name,
                "当前值": disp,
                "风险": icon_map[lvl] + " " + label_map[lvl],
                "说明": _threshold_hint(name, lvl),
            }
        )
    return rows


def _threshold_hint(name: str, level: str) -> str:
    th = THRESHOLDS[name]
    if level == "high":
        return "已达高风险阈值，建议暂停灰度。"
    if level == "medium":
        return "已达中风险，建议人工关注。"
    if th["unit"] == "rate":
        return f"低于 {th['low']*100:.3f}%（低风险）"
    return f"低于 {th['low']:.0f} ms（低风险）"


def hourly_trend(requests: pd.DataFrame) -> pd.DataFrame:
    if requests is None or requests.empty:
        return pd.DataFrame()
    df = requests.copy()
    df["hour_bucket"] = df["timestamp_hour"].astype(int)
    rows = []
    for hour, grp in df.groupby("hour_bucket"):
        m = aggregate_metrics(grp)
        rows.append(
            {
                "hour": hour,
                "HTTP 5xx 错误率(%)": m["HTTP 5xx 错误率"] * 100,
                "P99 响应时间(ms)": m["P99 响应时间"],
            }
        )
    return pd.DataFrame(rows).sort_values("hour")
