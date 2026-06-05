"""AA 测试失败诊断：缺失率、时序自相关、哈希桶配置、修复建议与代码片段。"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from splitting import (
    HASH_BUCKETS,
    build_hash_key,
    bucket_to_variant,
    default_ratios,
    hash_assign,
    hash_bucket,
    make_unit_values,
    normalize_ratios,
)

ALPHA = 0.05
MISSING_USER_ID_VALUES = {"", "null", "none", "nan", "undefined", "0", "-"}


def user_id_is_missing(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return True
    s = str(val).strip().lower()
    return s in MISSING_USER_ID_VALUES


def analyze_user_id_missing(df: pd.DataFrame, labels: List[str]) -> Dict[str, Any]:
    if "user_id" not in df.columns:
        return {"skip": True, "reason": "数据中无 user_id 列"}

    missing_mask = df["user_id"].apply(user_id_is_missing)
    n = len(df)
    missing_n = int(missing_mask.sum())
    missing_rate = missing_n / n if n else 0.0

    by_version: List[Dict[str, Any]] = []
    if "version" in df.columns:
        for lb in labels:
            sub = df[df["version"] == lb]
            if len(sub) == 0:
                continue
            m = sub["user_id"].apply(user_id_is_missing)
            mn = int(m.sum())
            sn = len(sub)
            by_version.append(
                {
                    "版本": lb,
                    "样本量": sn,
                    "缺失数": mn,
                    "缺失率": f"{mn / sn * 100:.2f}%" if sn else "—",
                }
            )
        if by_version:
            rates = [float(r["缺失数"]) / max(r["样本量"], 1) for r in by_version]
            f_exp = [missing_rate * r["样本量"] for r in by_version]
            if all(v <= 0 for v in f_exp):
                group_imbalance_p = None
            else:
                _, p = stats.chisquare(
                    [int(r["缺失数"]) for r in by_version],
                    f_exp,
                )
                group_imbalance_p = float(p)
        else:
            group_imbalance_p = None
    else:
        group_imbalance_p = None

    return {
        "skip": False,
        "missing_n": missing_n,
        "missing_rate": missing_rate,
        "missing_rate_pct": missing_rate * 100,
        "by_version": by_version,
        "group_imbalance_p": group_imbalance_p,
        "issue": missing_rate >= 0.05,
    }


def _temporal_series(df: pd.DataFrame) -> np.ndarray:
    if "event_ts" in df.columns:
        return pd.to_datetime(df["event_ts"], errors="coerce").astype(np.int64).fillna(0).values
    if "request_seq" in df.columns:
        return df["request_seq"].astype(float).values
    return np.arange(len(df), dtype=float)


def _lag1_autocorr(x: np.ndarray) -> Optional[float]:
    if len(x) < 3:
        return None
    x = x.astype(float)
    x = x - x.mean()
    denom = np.dot(x[:-1], x[:-1]) * np.dot(x[1:], x[1:])
    if denom <= 0:
        return 0.0
    return float(np.dot(x[:-1], x[1:]) / np.sqrt(denom))


def _version_to_codes(series: pd.Series, labels: List[str]) -> np.ndarray:
    cat = pd.Categorical(series.astype(str), categories=labels)
    return cat.codes.astype(float)


def analyze_split_algorithm_design(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    检测分流是否依赖请求顺序，或未按 user_id 稳定哈希。
    对比：实际 version vs 平台哈希(user_id) vs 按序轮询。
    """
    if "version" not in df.columns or len(df) < 30:
        return {"skip": True, "reason": "样本过少或无 version 列"}

    labels = config["labels"]
    n_variants = config["n_variants"]
    if "user_id" not in df.columns:
        return {"skip": True, "reason": "无 user_id，无法校验哈希分流"}

    order = np.argsort(_temporal_series(df))
    actual = df["version"].iloc[order].astype(str).values
    n = len(actual)

    user_ids = df["user_id"].iloc[order].astype(str).values
    valid_mask = np.array([not user_id_is_missing(u) for u in user_ids])
    unit_values = make_unit_values(user_ids, "user_id")
    strata = df["stratum"].iloc[order].values if "stratum" in df.columns else None

    expected_idx = hash_assign(
        unit_values,
        n_variants,
        config.get("salt", ""),
        ratios=config.get("ratios"),
        algorithm=config.get("algorithm", "MD5"),
        experiment_unit="user_id",
        strata=strata,
    )
    expected = np.array([labels[i] for i in expected_idx])
    valid_n = int(valid_mask.sum())
    hash_agreement = (
        float((actual[valid_mask] == expected[valid_mask]).mean()) if valid_n else None
    )

    seq = np.arange(n, dtype=int)
    rr_idx = seq % n_variants
    round_robin = np.array([labels[i] for i in rr_idx])
    round_robin_agreement = float((actual == round_robin).mean())

    version_codes = _version_to_codes(pd.Series(actual), labels)
    version_ac = _lag1_autocorr(version_codes)

    seq_corr = 0.0
    if n_variants > 1:
        seq_corr = float(np.corrcoef(seq.astype(float), version_codes)[0, 1])
        if np.isnan(seq_corr):
            seq_corr = 0.0

    same_as_prev = float((version_codes[1:] == version_codes[:-1]).mean())

    detected_patterns: List[str] = []
    likely_causes: List[str] = []
    issue = False
    severity = "low"

    if hash_agreement is not None and hash_agreement < 0.98:
        issue = True
        severity = "high"
        likely_causes.append(
            f"当前 version 与「user_id + 盐值」哈希分桶仅 **{hash_agreement * 100:.1f}%** 一致，"
            "生产分流很可能**未使用 user_id 稳定哈希**。"
        )

    if round_robin_agreement > 0.85:
        issue = True
        severity = "high"
        detected_patterns.append("按请求顺序轮询（round-robin）")
        likely_causes.append(
            f"与「请求序号 % {n_variants}」轮询分流吻合度 **{round_robin_agreement * 100:.1f}%**，"
            "典型错误：**依赖到达顺序**而非 user_id。"
        )

    if version_ac is not None and version_ac > 0.25:
        issue = True
        if severity != "high":
            severity = "medium"
        detected_patterns.append("版本随时间高度连续")
        likely_causes.append(
            f"版本标签 lag-1 自相关 **{version_ac:.3f}** 偏高，常见于按批次/按时间段切换实验。"
        )

    if abs(seq_corr) > 0.2:
        issue = True
        likely_causes.append(
            f"请求序号与版本编码相关 **r={seq_corr:.3f}**，分流结果随时间漂移。"
        )

    if same_as_prev > (1.0 / n_variants) * 1.8 and n_variants >= 2:
        issue = True
        likely_causes.append(
            f"相邻请求同版本比例 **{same_as_prev * 100:.1f}%** 高于哈希随机预期，存在「粘连」分桶。"
        )

    if not issue and hash_agreement is not None:
        likely_causes.append(
            f"与 user_id 哈希分桶一致率 **{hash_agreement * 100:.1f}%**，未发现明显「按序分流」特征。"
        )

    return {
        "skip": False,
        "hash_agreement": hash_agreement,
        "round_robin_agreement": round_robin_agreement,
        "version_autocorr": version_ac,
        "seq_version_corr": seq_corr,
        "same_version_as_prev_rate": same_as_prev,
        "detected_patterns": detected_patterns,
        "likely_causes": likely_causes,
        "issue": issue,
        "severity": severity,
        "recommended": "user_id_hash_split",
    }


def analyze_user_id_autocorrelation(df: pd.DataFrame) -> Dict[str, Any]:
    if "user_id" not in df.columns or len(df) < 30:
        return {"skip": True, "reason": "样本过少或无 user_id"}

    order = np.argsort(_temporal_series(df))
    missing = df["user_id"].iloc[order].apply(user_id_is_missing).astype(int).values
    valid = df["user_id"].iloc[order].apply(lambda x: not user_id_is_missing(x))
    codes = pd.factorize(df["user_id"].iloc[order][valid])[0] if valid.any() else np.array([])

    miss_ac = _lag1_autocorr(missing)
    uid_ac = _lag1_autocorr(codes) if len(codes) >= 3 else None

    issue = False
    notes: List[str] = []
    if miss_ac is not None and abs(miss_ac) > 0.3:
        issue = True
        notes.append(f"缺失标记时序自相关偏高（lag-1 r={miss_ac:.3f}），缺失可能成簇出现")
    if uid_ac is not None and abs(uid_ac) > 0.15:
        issue = True
        notes.append(f"user_id 序列自相关偏高（lag-1 r={uid_ac:.3f}），相邻请求易为同一用户")

    return {
        "skip": False,
        "missing_autocorr": miss_ac,
        "user_id_autocorr": uid_ac,
        "issue": issue,
        "notes": notes,
    }


def analyze_hash_bucket_config(config: Dict[str, Any]) -> Dict[str, Any]:
    n_variants = config["n_variants"]
    ratios = config.get("ratios") or default_ratios(n_variants)
    ratios_pct = normalize_ratios(ratios, n_variants)
    labels = config.get("labels") or [f"V{i}" for i in range(n_variants)]

    bucket_sizes = [int(round(r / 100.0 * HASH_BUCKETS)) for r in ratios_pct]
    thresholds = list(np.cumsum(bucket_sizes))
    if thresholds and thresholds[-1] < HASH_BUCKETS:
        thresholds[-1] = HASH_BUCKETS

    issues: List[str] = []
    if abs(sum(ratios_pct) - 100) > 0.5:
        issues.append(f"分流比例合计为 {sum(ratios_pct):.1f}%，应为 100%")
    if len(set(thresholds)) < len(thresholds):
        issues.append("哈希桶阈值存在重复边界，可能导致某版本永远分不到流量")
    if thresholds and thresholds[-1] != HASH_BUCKETS:
        issues.append(f"桶区间未覆盖全部 {HASH_BUCKETS} 个桶（末端={thresholds[-1]}）")
    zero_buckets = [i for i, sz in enumerate(bucket_sizes) if sz <= 0]
    if zero_buckets:
        issues.append(f"版本 {[labels[i] for i in zero_buckets]} 分配桶数为 0")

    intervals = []
    prev = 0
    for i, upper in enumerate(thresholds):
        intervals.append(
            {
                "版本": labels[i] if i < len(labels) else f"V{i}",
                "桶区间": f"[{prev}, {upper})",
                "桶数": upper - prev,
                "预设流量": f"{ratios_pct[i]:.1f}%",
            }
        )
        prev = upper

    return {
        "hash_buckets": HASH_BUCKETS,
        "algorithm": config.get("algorithm", "MD5"),
        "salt": config.get("salt", ""),
        "intervals": intervals,
        "issues": issues,
        "issue": len(issues) > 0,
    }


def bucket_distribution_on_data(
    df: pd.DataFrame, config: Dict[str, Any], experiment_unit: str = "user_id"
) -> Dict[str, Any]:
    if "user_id" not in df.columns and "unit_id" not in df.columns:
        return {"skip": True}

    n_variants = config["n_variants"]
    ratios_pct = normalize_ratios(
        config.get("ratios") or default_ratios(n_variants), n_variants
    )
    salt = config.get("salt", "")
    algorithm = config.get("algorithm", "MD5")

    if experiment_unit == "user_id" and "user_id" in df.columns:
        units = df["user_id"].astype(str).values
    elif "unit_id" in df.columns:
        units = df["unit_id"].astype(str).values
    else:
        return {"skip": True}

    strata = df["stratum"].values if "stratum" in df.columns else None
    buckets = []
    for i, u in enumerate(units):
        if user_id_is_missing(u) and experiment_unit == "user_id":
            buckets.append(-1)
            continue
        st_val = strata[i] if strata is not None else None
        key = build_hash_key(str(u), experiment_unit, salt, st_val)
        buckets.append(hash_bucket(key, algorithm))

    valid = [b for b in buckets if b >= 0]
    if not valid:
        return {"skip": True, "reason": "无有效哈希桶"}

    hist, _ = np.histogram(valid, bins=20, range=(0, HASH_BUCKETS))
    expected_per_bin = len(valid) / 20
    chi2, p = stats.chisquare(hist, [expected_per_bin] * 20)

    assigned = [
        bucket_to_variant(b, ratios_pct) if b >= 0 else -1 for b in buckets
    ]
    return {
        "skip": False,
        "bucket_uniformity_p": float(p),
        "bucket_issue": float(p) < ALPHA,
        "invalid_unit_n": sum(1 for b in buckets if b < 0),
    }


def build_fix_suggestions(
    missing: Dict[str, Any],
    autocorr: Dict[str, Any],
    bucket_cfg: Dict[str, Any],
    bucket_data: Dict[str, Any],
    report: Dict[str, Any],
    unit_comp: Optional[Dict[str, Dict[str, Any]]] = None,
    algorithm_design: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    suggestions: List[Dict[str, str]] = []

    if algorithm_design and not algorithm_design.get("skip") and algorithm_design.get("issue"):
        patterns = "、".join(algorithm_design.get("detected_patterns", [])) or "非 user_id 哈希分流"
        suggestions.append(
            {
                "severity": algorithm_design.get("severity", "high"),
                "title": "分流算法设计错误",
                "detail": (
                    "；".join(algorithm_design.get("likely_causes", []))
                    + (f" 检测到模式：**{patterns}**。" if patterns else "")
                ),
                "action": (
                    "改为 **hash(user_id + salt) → 桶号 → 版本**，同一 user_id 必须始终落入同一版本；"
                    "禁止按请求顺序轮询、禁止每请求独立 random。"
                ),
                "fix_key": "user_id_hash_split",
            }
        )

    if not missing.get("skip") and missing.get("issue"):
        pct = missing["missing_rate_pct"]
        suggestions.append(
            {
                "severity": "high",
                "title": "user_id 缺失",
                "detail": (
                    f"检测到 **{pct:.1f}%** 的请求 user_id 为空或无效。"
                    "缺失用户无法稳定分桶，易导致组间不均衡。"
                ),
                "action": "建议使用 device_id fallback，或在网关层补全登录态后再分流。",
                "fix_key": "device_id_fallback",
            }
        )
        if missing.get("group_imbalance_p") is not None and missing["group_imbalance_p"] < ALPHA:
            suggestions.append(
                {
                    "severity": "high",
                    "title": "各组缺失率不均",
                    "detail": "user_id 缺失比例在不同实验组间显著不同（卡方 p < 0.05）。",
                    "action": "检查分流是否发生在补全 user_id 之前，或是否存在组间流量来源差异。",
                    "fix_key": "fix_missing_before_split",
                }
            )

    if not autocorr.get("skip") and autocorr.get("issue"):
        for note in autocorr.get("notes", []):
            suggestions.append(
                {
                    "severity": "medium",
                    "title": "时序自相关异常",
                    "detail": note,
                    "action": "避免按时间批次切换实验；确保分流在请求入口单次完成，勿二次改写版本。",
                    "fix_key": "dedupe_request_split",
                }
            )

    if bucket_cfg.get("issue"):
        for msg in bucket_cfg.get("issues", []):
            suggestions.append(
                {
                    "severity": "high",
                    "title": "哈希桶配置",
                    "detail": msg,
                    "action": "在「随机分流」页将各版本比例调整为合计 100%，并确认版本数与样本量计算一致。",
                    "fix_key": "fix_bucket_ratios",
                }
            )

    if not bucket_data.get("skip") and bucket_data.get("bucket_issue"):
        suggestions.append(
            {
                "severity": "medium",
                "title": "桶号分布异常",
                "detail": f"实际数据映射到 {HASH_BUCKETS} 桶后均匀性检验 p={bucket_data['bucket_uniformity_p']:.4f}。",
                "action": "检查盐值、实验单位字段是否被业务逻辑改写；必要时更换 salt 重跑 AA。",
                "fix_key": "rotate_salt",
            }
        )

    if not report.get("uniformity", {}).get("pass"):
        if algorithm_design and algorithm_design.get("issue"):
            suggestions.append(
                {
                    "severity": "medium",
                    "title": "样本量不均匀（可能由错误分流导致）",
                    "detail": (
                        f"卡方检验 p={report['uniformity']['p']:.4f}。"
                        "若诊断显示依赖请求顺序或未按 user_id 哈希，应先修复分流算法，而非仅加大样本。"
                    ),
                    "action": "先应用「user_id 稳定哈希」参考代码，再重跑 AA。",
                    "fix_key": "user_id_hash_split",
                }
            )
        else:
            suggestions.append(
                {
                    "severity": "medium",
                    "title": "样本量不均匀",
                    "detail": f"卡方检验 p={report['uniformity']['p']:.4f}。",
                    "action": "增大样本量或检查哈希比例与版本数配置。",
                    "fix_key": "increase_sample",
                }
            )

    if not report.get("core_test", {}).get("pass"):
        suggestions.append(
            {
                "severity": "medium",
                "title": "核心指标组间差异",
                "detail": f"检验 p={report['core_test']['p']:.4f}，AA 环境下不应有显著差异。",
                "action": "排查指标埋点是否携带版本信息，或是否存在分流泄漏。",
                "fix_key": "check_metric_leak",
            }
        )

    if unit_comp:
        uid = unit_comp.get("user_id", {})
        did = unit_comp.get("device_id", {})
        if uid.get("passed") is False and did.get("passed") is True:
            suggestions.append(
                {
                    "severity": "high",
                    "title": "实验单位选择",
                    "detail": "同一份数据上 user_id 分流未通过，device_id 分流通过。",
                    "action": (
                        "user_id 噪声更大（缺失、多设备）；若业务以设备为触达单位，"
                        "可改用 device_id，但需在报告中说明分析粒度变化。"
                    ),
                    "fix_key": "device_id_fallback",
                }
            )

    if not suggestions:
        suggestions.append(
            {
                "severity": "low",
                "title": "未发现典型配置问题",
                "detail": "自动诊断未命中已知模式，可能是样本量不足或随机波动。",
                "action": "建议增大样本量、开启对比实验，或检查上传数据中的 user_id / device_id 列。",
                "fix_key": "increase_sample",
            }
        )
    return suggestions


FIX_SNIPPET_META: Dict[str, Dict[str, str]] = {
    "device_id_fallback": {
        "title": "user_id 缺失 → device_id 分流",
        "summary": "适用于 user_id 为空、无效，或对比实验显示 device_id 更稳的场景。",
        "note": "会改变分析粒度（设备级），需在产品文档中说明。",
    },
    "fix_missing_before_split": {
        "title": "先补全 user_id，再分流",
        "summary": "适用于各组缺失率不均、分流发生在登录完成之前的情况。",
        "note": "优先修数据链路，而不是换实验单位。",
    },
    "increase_sample": {
        "title": "样本量不均匀 / 随机波动",
        "summary": "适用于卡方检验提示组别人数偏离，但哈希配置本身无误。",
        "note": "小样本下 1–2% 比例偏差很常见，通常加大样本或重跑 AA 即可，不必改分流逻辑。",
    },
    "fix_bucket_ratios": {
        "title": "校正分流比例",
        "summary": "适用于各版本比例之和不等于 100%，或某版本桶数为 0。",
        "note": "在实验平台配置页修改比例，与下方断言保持一致。",
    },
    "rotate_salt": {
        "title": "更换实验盐值",
        "summary": "适用于桶号分布异常、怀疑与历史实验盐值冲突。",
        "note": "更换 salt 后所有用户版本都会变，需重新做 AA。",
    },
    "dedupe_request_split": {
        "title": "避免重复分流",
        "summary": "适用于时序自相关高、同一用户相邻请求版本跳变。",
        "note": "在请求入口只计算一次版本并缓存。",
    },
    "check_metric_leak": {
        "title": "排查指标分流泄漏",
        "summary": "适用于核心指标组间显著不同，但分桶人数大致均匀。",
        "note": "检查埋点是否把 version 写进指标或采样逻辑。",
    },
    "user_id_hash_split": {
        "title": "改为 user_id 稳定哈希分流",
        "summary": "适用于依赖请求顺序、轮询分桶、或未按 user_id 哈希导致的 AA 不均。",
        "note": "这是 AA 通过的前提；与平台「随机分流」页规则一致。",
    },
}


def get_fix_snippet_meta(fix_key: str) -> Dict[str, str]:
    return FIX_SNIPPET_META.get(
        fix_key,
        {
            "title": fix_key,
            "summary": "参考实现片段。",
            "note": "请结合上方诊断结果判断是否适用。",
        },
    )


def generate_split_code_snippet(config: Dict[str, Any], fix_key: str = "device_id_fallback") -> str:
    salt = config.get("salt", "ab_exp_001")
    algorithm = config.get("algorithm", "MD5")
    n_variants = config["n_variants"]
    ratios = config.get("ratios") or default_ratios(n_variants)
    ratios_literal = ", ".join(f"{r:.1f}" for r in ratios)
    labels = config.get("labels", [])
    labels_literal = ", ".join(repr(lb) for lb in labels)

    if fix_key == "user_id_hash_split":
        return f'''# ✅ 正确：user_id 稳定哈希分流（与本平台随机分流一致）
# ❌ 禁止：按请求顺序轮询  version = labels[request_seq % K]
# ❌ 禁止：每请求独立 random.random()（同一用户多次请求会跳组）
import hashlib

HASH_BUCKETS = 10000
SALT = "{salt}"
ALGORITHM = "{algorithm}"
RATIOS_PERCENT = [{ratios_literal}]
LABELS = [{labels_literal}]


def _hash_bucket(key: str) -> int:
    if ALGORITHM == "MurmurHash":
        try:
            import mmh3
            return mmh3.hash(key, signed=False) % HASH_BUCKETS
        except ImportError:
            pass
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % HASH_BUCKETS


def _bucket_to_variant(bucket: int, ratios):
    thresholds, cum = [], 0
    for r in ratios:
        cum += int(round(r / 100.0 * HASH_BUCKETS))
        thresholds.append(cum)
    if thresholds:
        thresholds[-1] = HASH_BUCKETS
    for i, upper in enumerate(thresholds):
        if bucket < upper:
            return i
    return len(ratios) - 1


def assign_variant_by_user_id(user_id: str, stratum=None) -> str:
    """同一 user_id 永远返回同一版本。"""
    key = f"user_id:{{user_id}}|{{stratum}}|{{SALT}}" if stratum else f"user_id:{{user_id}}|{{SALT}}"
    bucket = _hash_bucket(key)
    return LABELS[_bucket_to_variant(bucket, RATIOS_PERCENT)]


# 示例：在网关入口调用一次，下游只读 version
# version = assign_variant_by_user_id(req.user_id)
'''

    if fix_key == "device_id_fallback":
        return f'''# Python：user_id 缺失时 fallback 到 device_id（与平台哈希规则一致）
import hashlib

HASH_BUCKETS = 10000
SALT = "{salt}"
ALGORITHM = "{algorithm}"  # "MD5" | "MurmurHash"
RATIOS_PERCENT = [{ratios_literal}]
LABELS = [{labels_literal}]


def _hash_bucket(key: str) -> int:
    if ALGORITHM == "MurmurHash":
        try:
            import mmh3
            return mmh3.hash(key, signed=False) % HASH_BUCKETS
        except ImportError:
            pass
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % HASH_BUCKETS


def _bucket_to_variant(bucket: int, ratios):
    thresholds = []
    cum = 0
    for r in ratios:
        cum += int(round(r / 100.0 * HASH_BUCKETS))
        thresholds.append(cum)
    if thresholds:
        thresholds[-1] = HASH_BUCKETS
    for i, upper in enumerate(thresholds):
        if bucket < upper:
            return i
    return len(ratios) - 1


def _is_missing_user_id(user_id) -> bool:
    if user_id is None:
        return True
    s = str(user_id).strip().lower()
    return s in ("", "null", "none", "nan", "undefined")


def assign_variant(user_id, device_id, stratum=None) -> str:
    """返回实验版本标签；user_id 无效时使用 device_id。"""
    if _is_missing_user_id(user_id):
        unit, unit_type = str(device_id), "device_id"
    else:
        unit, unit_type = str(user_id), "user_id"
    if stratum:
        key = f"{{unit_type}}:{{unit}}|{{stratum}}|{{SALT}}"
    else:
        key = f"{{unit_type}}:{{unit}}|{{SALT}}"
    bucket = _hash_bucket(key)
    idx = _bucket_to_variant(bucket, RATIOS_PERCENT)
    return LABELS[idx]


# 示例
# version = assign_variant(req.user_id, req.device_id)
'''

    if fix_key == "rotate_salt":
        return f'''# 更换盐值后重新分流（需全量用户重新计算版本）
SALT = "{salt}_v2"  # 新盐值，勿与历史实验混用
# 其余参数保持不变，重新调用 assign_variant / hash_assign
'''

    if fix_key == "fix_bucket_ratios":
        return f'''# 确保分流比例合计为 100%
RATIOS_PERCENT = [{ratios_literal}]  # 当前配置
assert abs(sum(RATIOS_PERCENT) - 100) < 0.5, "比例之和必须为 100"
# 版本标签: {labels_literal}
'''

    if fix_key == "increase_sample":
        return f'''# 样本量不均匀 — 排查与验证（一般无需改分流代码）
# 诊断：组间人数偏离预设比例，卡方 p < 0.05，但哈希配置可能仍然正确。
#
# 建议步骤：
# 1. 确认比例合计 100%（当前 RATIOS_PERCENT = [{ratios_literal}]）
# 2. 将实验总样本量提高到样本量计算器给出的「总样本量」及以上
# 3. 版本数 = {n_variants}，标签 = {labels_literal}
# 4. 重新跑 AA；若 p 仍 < 0.05 且偏离 > 3%，再检查 user_id 缺失或分流入口

RATIOS_PERCENT = [{ratios_literal}]
LABELS = [{labels_literal}]
SALT = "{salt}"
# 示例：总样本量目标（请替换为计算器输出值）
# TOTAL_SAMPLE_TARGET = n_per_group * len(LABELS)
'''

    if fix_key == "check_metric_leak":
        return f'''# 核心指标组间差异 — 排查埋点是否「带着版本」算指标
# AA 阶段各组应是同一体验，若核心指标 p < 0.05，常见原因是指标计算使用了 version。

# ❌ 错误：按实验组过滤或分组上报
# conversion_rate = sum(events where version == "实验组1") / ...

# ✅ 正确：先按 user_id/device_id 去重用户，再算指标；version 仅用于分桶校验
def track_conversion(user_id, converted: bool, version: str):
  # version 只写入分流日志，不参与 converted 判定
  log_split(user_id=user_id, version=version)
  metrics.increment("conversion", tags={{"user_id": user_id}})  # 无 version 标签

# 上线前：对同一批用户强制 version=对照，指标应无组间差异
'''

    if fix_key == "dedupe_request_split":
        return f'''# 避免同一请求链路上多次改写 version（降低时序自相关）

from functools import lru_cache

SALT = "{salt}"

@lru_cache(maxsize=100_000)
def get_variant_cached(unit_type: str, unit: str, stratum=None) -> str:
    # 内部调用与平台一致的 hash → bucket → variant 逻辑
    ...

def assign_once(user_id, device_id, stratum=None) -> str:
    """入口只分流一次；下游服务读取已分配版本，禁止再次 hash。"""
    return get_variant_cached("user_id", str(user_id), stratum)
'''

    if fix_key == "fix_missing_before_split":
        return f'''# 在分流前补全 user_id（优先于 fallback）

def resolve_user_id(request) -> str:
    uid = request.headers.get("X-User-Id") or request.cookies.get("uid")
    if not uid or str(uid).strip().lower() in ("", "null", "none"):
        uid = auth_service.get_user_id(request.session_token)  # 登录态解析
    if not uid:
        raise ValueError("user_id required before split")  # 或再走 device_id fallback
    return str(uid)

# 顺序：解析 user_id → hash 分流 → 下游只读 version
# version = assign_variant(resolve_user_id(req), req.device_id)
'''

    meta = get_fix_snippet_meta(fix_key)
    return f"# 未识别的方案类型：{fix_key}\n# {meta.get('summary', '')}\n"


def reassign_versions_on_same_data(
    df: pd.DataFrame, config: Dict[str, Any], experiment_unit: str
) -> pd.DataFrame:
    """在同一份指标数据上，仅更换实验单位重新分桶。"""
    out = df.copy()
    n_variants = config["n_variants"]
    labels = config["labels"]
    if "user_id" not in out.columns:
        raise ValueError("需要 user_id 列")

    user_ids = out["user_id"].astype(str).values
    if experiment_unit == "device_id":
        if "device_id" not in out.columns:
            out["device_id"] = make_unit_values(user_ids, "device_id")
        unit_values = out["device_id"].astype(str).values
    else:
        unit_values = user_ids.copy()
        missing = np.array([user_id_is_missing(u) for u in unit_values])
        if missing.any() and "device_id" not in out.columns:
            out["device_id"] = make_unit_values(user_ids, "device_id")
        if missing.any() and "device_id" in out.columns:
            fb = out["device_id"].astype(str).values
            unit_values = np.where(missing, fb, unit_values)

    strata = out["stratum"].values if "stratum" in out.columns else None
    idx = hash_assign(
        unit_values,
        n_variants,
        config["salt"],
        ratios=config.get("ratios"),
        algorithm=config.get("algorithm", "MD5"),
        experiment_unit=experiment_unit,
        strata=strata,
    )
    out["version"] = [labels[i] for i in idx]
    out["unit_id"] = unit_values
    out["experiment_unit"] = experiment_unit
    return out


def compare_aa_units_same_data(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Dict[str, Any]:
    """同一份数据上分别用 user_id / device_id 分桶并对比 AA 结果。"""
    from aa_test import aa_report_passed, build_aa_report

    base = df.copy()
    if "request_seq" not in base.columns:
        base["request_seq"] = np.arange(len(base))
    if "device_id" not in base.columns:
        base["device_id"] = make_unit_values(base["user_id"].astype(str).values, "device_id")

    df_uid = reassign_versions_on_same_data(base, config, "user_id")
    df_did = reassign_versions_on_same_data(base, config, "device_id")

    agreement = (df_uid["version"].values == df_did["version"].values).mean()

    cfg_uid = {**config, "experiment_unit": "user_id"}
    cfg_did = {**config, "experiment_unit": "device_id"}
    rep_uid = build_aa_report(df_uid, cfg_uid)
    rep_did = build_aa_report(df_did, cfg_did)

    explanation = explain_unit_difference(
        base, df_uid, df_did, config, agreement, rep_uid, rep_did
    )

    return {
        "type": "user_id_vs_device_id",
        "user_id": {
            "passed": aa_report_passed(rep_uid),
            "report": rep_uid,
            "df": df_uid,
        },
        "device_id": {
            "passed": aa_report_passed(rep_did),
            "report": rep_did,
            "df": df_did,
        },
        "agreement_rate": float(agreement),
        "explanation": explanation,
        "same_data": True,
    }


def explain_unit_difference(
    base: pd.DataFrame,
    df_uid: pd.DataFrame,
    df_did: pd.DataFrame,
    config: Dict[str, Any],
    agreement: float,
    rep_uid: Dict[str, Any],
    rep_did: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    missing_rate = base["user_id"].apply(user_id_is_missing).mean() if "user_id" in base.columns else 0

    lines.append(
        f"**版本一致率**：同一条请求在 user_id 与 device_id 分流下落入相同版本的比例为 **{agreement * 100:.1f}%**。"
    )
    if missing_rate > 0:
        lines.append(
            f"**user_id 缺失率 {missing_rate * 100:.1f}%**：缺失时 user_id 分流可能不稳定；"
            "device_id 分流基于设备哈希，通常更连续。"
        )
    lines.append(
        "**哈希键不同**：user_id 使用 `user_id:<id>|salt`，device_id 使用 `device_id:<id>|salt`，"
        "即使用户相同，桶号也可能不同。"
    )
    if not rep_uid["uniformity"]["pass"] and rep_did["uniformity"]["pass"]:
        lines.append(
            "**样本均匀性**：user_id 分流组别人数不均，而 device_id 通过——常见于缺失用户被随机丢弃或重复计入。"
        )
    elif rep_uid["overall_pass"] != rep_did["overall_pass"]:
        uid_p = rep_uid["core_test"]["p"]
        did_p = rep_did["core_test"]["p"]
        lines.append(
            f"**核心指标检验**：user_id 分流 p={uid_p:.4f}，device_id 分流 p={did_p:.4f}。"
            "指标相同但分桶不同，组内样本构成会变，导致检验结果分化。"
        )
    lines.append(
        "**建议**：以业务分析粒度选择实验单位；登录用户为主用 user_id，游客/未登录流量为主可考虑 device_id。"
    )
    return lines


def apply_bad_split_pattern(
    df: pd.DataFrame, pattern: str, labels: List[str]
) -> pd.DataFrame:
    """模拟错误的生产分流方式。"""
    out = df.copy()
    if "request_seq" in out.columns:
        out = out.sort_values("request_seq").reset_index(drop=True)
    n = len(out)
    if pattern == "round_robin":
        out["version"] = [labels[i % len(labels)] for i in range(n)]
    elif pattern == "random_per_request":
        rng = np.random.default_rng(99)
        out["version"] = rng.choice(labels, size=n)
    return out


def _add_temporal_covariate_structure_for_demo(
    df: pd.DataFrame, seed: int = 42
) -> pd.DataFrame:
    """
    模拟用户属性随请求序号呈周期性/阶段性变化。
    轮询分流（按 i%k 分桶）会把不同属性模式的请求拆到不同组，导致协变量失衡。
    """
    if "request_seq" not in df.columns:
        out = df.copy()
        out["request_seq"] = np.arange(len(out))
    else:
        out = df.sort_values("request_seq").reset_index(drop=True)
    n = len(out)
    if n < 30:
        return out

    levels = ["普通", "银牌", "金牌", "钻石"]
    cities = ["一线城市", "新一线城市", "其他城市"]
    out["user_level"] = [levels[i % len(levels)] for i in range(n)]
    out["city"] = [cities[i % len(cities)] for i in range(n)]
    return out


def analyze_temporal_metric_by_version(
    df: pd.DataFrame, labels: List[str], metric_col: str = "core_metric_value"
) -> Dict[str, Any]:
    """按时间四分位比较各版本核心指标，用于说明轮询分流的隐性偏差。"""
    if metric_col not in df.columns or len(df) < 40:
        return {"skip": True, "reason": "样本过少或无指标列"}

    out = df.copy()
    if "request_seq" in out.columns:
        out = out.sort_values("request_seq").reset_index(drop=True)
    else:
        out["request_seq"] = np.arange(len(out))

    n = len(out)
    q_size = max(n // 4, 1)
    windows = [
        ("前 25% 时段", 0, q_size),
        ("25%–50% 时段", q_size, 2 * q_size),
        ("50%–75% 时段", 2 * q_size, 3 * q_size),
        ("后 25% 时段", 3 * q_size, n),
    ]

    rows = []
    for win_name, lo, hi in windows:
        chunk = out.iloc[lo:hi]
        if len(chunk) < 5:
            continue
        for lb in labels:
            sub = chunk.loc[chunk["version"] == lb, metric_col]
            if len(sub) == 0:
                continue
            rows.append(
                {
                    "时段": win_name,
                    "版本": lb,
                    "样本量": len(sub),
                    "指标均值": float(sub.mean()),
                }
            )

    if len(rows) < 4:
        return {"skip": True, "reason": "时段样本不足"}

    wide = pd.DataFrame(rows)
    spread_notes: List[str] = []
    for win in wide["时段"].unique():
        sub = wide[wide["时段"] == win]
        if len(sub) >= 2:
            spread = sub["指标均值"].max() - sub["指标均值"].min()
            if spread > 0.02:
                spread_notes.append(f"{win} 各版本指标极差 **{spread:.3f}**")

    return {"skip": False, "rows": rows, "spread_notes": spread_notes}


def explain_hash_vs_round_robin(
    rep_hash: Dict[str, Any],
    rep_rr: Dict[str, Any],
    temporal: Dict[str, Any],
    cov_rr: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    hash_pass = rep_hash.get("overall_pass", False)
    rr_pass = rep_rr.get("overall_pass", False)

    lines.append(
        f"**表面结论**：正确哈希分流 AA **{'通过' if hash_pass else '未通过'}**，"
        f"按序轮询分流 AA **{'通过' if rr_pass else '未通过'}**。"
    )
    if hash_pass and rr_pass:
        lines.append(
            "两份报告都可能显示「通过」——**AA 仅能检验样本量与核心指标在组间是否统计一致，"
            "不能证明分流算法正确**。轮询按请求到达顺序分桶，在真实流量中极易引入隐性偏差。"
        )

    audit = analyze_split_algorithm_design(rep_rr["df"], config)
    if not audit.get("skip"):
        if audit.get("round_robin_agreement", 0) > 0.85:
            lines.append(
                f"**轮询特征**：轮询分流与请求序号吻合度 **{audit['round_robin_agreement'] * 100:.1f}%**；"
                f"序号-版本相关 r = **{audit.get('seq_version_corr', 0):.3f}**（哈希分流应接近 0）。"
            )
        if audit.get("version_autocorr") is not None and audit["version_autocorr"] > 0.2:
            lines.append(
                f"**时序粘连**：轮询分流版本 lag-1 自相关 **{audit['version_autocorr']:.3f}**，"
                "相邻请求更易落入同一版本，不符合哈希随机预期。"
            )

    failed_cov = [
        d["attr"] for d in cov_rr if not d.get("skip") and not d.get("pass")
    ]
    if failed_cov:
        lines.append(
            f"**协变量失衡（轮询）**：{', '.join(failed_cov)} 在组间分布不均。"
            "模拟数据中用户属性随请求序号呈周期性变化；"
            "轮询按序号分桶会把不同属性模式的请求拆到不同组。"
        )
    elif hash_pass and rr_pass:
        lines.append(
            "**协变量提示**：若生产流量存在时段差异（新客占比、城市、会员等级等随时间变化），"
            "轮询分流即使样本量均匀，也可能造成组间属性失衡——请结合下方协变量检验解读。"
        )

    if not temporal.get("skip") and temporal.get("spread_notes"):
        lines.append("**时段指标差异（轮询）**：" + "；".join(temporal["spread_notes"]))

    lines.append(
        "**正确做法**：使用基于 **user_id** 的确定性哈希分流，并通过 **协变量平衡检验** 或 **分层分流** 验证组间可比性。"
    )
    return lines


def compare_hash_vs_round_robin_same_data(
    df: pd.DataFrame, config: Dict[str, Any], covariate_specs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """同一份数据：正确 user_id 哈希 vs 按请求顺序轮询，并对比两份 AA 报告。"""
    from aa_test import aa_report_passed, build_aa_report, run_covariate_balance_checks

    base = _add_temporal_covariate_structure_for_demo(df.copy(), seed=42)
    if "request_seq" not in base.columns:
        base["request_seq"] = np.arange(len(base))

    df_hash = base.copy()
    df_rr = apply_bad_split_pattern(base.copy(), "round_robin", config["labels"])

    cov_hash = run_covariate_balance_checks(df_hash, covariate_specs, config["labels"])
    cov_rr = run_covariate_balance_checks(df_rr, covariate_specs, config["labels"])
    rep_hash = build_aa_report(df_hash, config, covariate_balance=cov_hash)
    rep_rr = build_aa_report(df_rr, config, covariate_balance=cov_rr)
    rep_hash["df"] = df_hash
    rep_rr["df"] = df_rr

    temporal = analyze_temporal_metric_by_version(df_rr, config["labels"])

    explanation = explain_hash_vs_round_robin(
        rep_hash, rep_rr, temporal, cov_rr, config
    )

    return {
        "type": "hash_vs_round_robin",
        "hash": {
            "passed": aa_report_passed(rep_hash),
            "report": rep_hash,
        },
        "round_robin": {
            "passed": aa_report_passed(rep_rr),
            "report": rep_rr,
        },
        "covariate_hash": cov_hash,
        "covariate_round_robin": cov_rr,
        "temporal_analysis": temporal,
        "explanation": explanation,
        "same_data": True,
    }


def run_aa_failure_diagnostics(
    df: pd.DataFrame,
    config: Dict[str, Any],
    report: Dict[str, Any],
    unit_comparison: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    missing = analyze_user_id_missing(df, config["labels"])
    autocorr = analyze_user_id_autocorrelation(df)
    algorithm_design = analyze_split_algorithm_design(df, config)
    bucket_cfg = analyze_hash_bucket_config(config)
    bucket_data = bucket_distribution_on_data(df, config, config.get("experiment_unit", "user_id"))
    suggestions = build_fix_suggestions(
        missing,
        autocorr,
        bucket_cfg,
        bucket_data,
        report,
        unit_comparison,
        algorithm_design,
    )
    primary_fix = suggestions[0]["fix_key"] if suggestions else "device_id_fallback"
    if algorithm_design.get("issue") and algorithm_design.get("recommended"):
        primary_fix = algorithm_design["recommended"]
    code_snippet = generate_split_code_snippet(config, primary_fix)

    return {
        "missing": missing,
        "autocorr": autocorr,
        "algorithm_design": algorithm_design,
        "bucket_cfg": bucket_cfg,
        "bucket_data": bucket_data,
        "suggestions": suggestions,
        "code_snippet": code_snippet,
        "primary_fix_key": primary_fix,
    }
