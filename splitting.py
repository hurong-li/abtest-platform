"""哈希分流：实验单位、分流比例、MD5 / MurmurHash。"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

HASH_BUCKETS = 10000

EXPERIMENT_UNITS = [
    ("user_id", "用户 ID"),
    ("device_id", "设备 ID"),
    ("session_id", "会话 ID"),
    ("cookie_id", "Cookie ID"),
]

HASH_ALGORITHMS = ["MD5", "MurmurHash"]

STRATUM_DIMENSION_PRESETS = [
    {"label": "用户等级", "col": "user_level", "values": ["普通", "银牌", "金牌", "钻石"]},
    {"label": "城市", "col": "city", "values": ["一线城市", "新一线城市", "其他城市"]},
    {"label": "用户类型", "col": "user_type", "values": ["新用户", "老用户"]},
    {"label": "设备类型", "col": "device_type", "values": ["移动端", "PC端", "平板"]},
    {"label": "渠道来源", "col": "channel", "values": ["自然流量", "付费投放", "社交分享"]},
]


def stratum_dimension_labels() -> List[str]:
    return [d["label"] for d in STRATUM_DIMENSION_PRESETS]


def stratum_preset_by_label(label: str) -> Dict[str, Any]:
    for preset in STRATUM_DIMENSION_PRESETS:
        if preset["label"] == label:
            return preset
    raise KeyError(f"未知分层维度：{label}")


def combine_stratum_parts(parts: List[str]) -> str:
    return "·".join(parts)


def simulate_strata(
    n_users: int,
    dimension_labels: List[str],
    rng: np.random.Generator,
) -> np.ndarray:
    presets = [stratum_preset_by_label(label) for label in dimension_labels]
    rows: List[str] = []
    for _ in range(n_users):
        parts = [str(rng.choice(preset["values"])) for preset in presets]
        rows.append(combine_stratum_parts(parts))
    return np.array(rows)


def format_stratified_summary(is_stratified: bool, dimensions: List[str]) -> str:
    if not is_stratified:
        return "分层分流未启用"
    if len(dimensions) == 1:
        return f"分层分流已启用（按{dimensions[0]}）"
    if len(dimensions) > 1:
        return f"分层分流已启用（按{'、'.join(dimensions)}）"
    return "分层分流已启用"


def _render_stratum_dimension_pickers(key_prefix: str) -> Tuple[List[str], bool]:
    dim_options = stratum_dimension_labels()
    max_dims = len(dim_options)
    count_key = f"{key_prefix}_stratum_dim_count"
    if count_key not in st.session_state:
        st.session_state[count_key] = 1

    selected: List[str] = []
    for i in range(st.session_state[count_key]):
        if i == 0:
            dim_col, add_col = st.columns([4, 1])
            with dim_col:
                selected.append(
                    st.selectbox(
                        "分层维度",
                        dim_options,
                        index=0,
                        key=f"{key_prefix}_stratum_dim_sel_{i}",
                        label_visibility="collapsed",
                    )
                )
            with add_col:
                if st.button("添加维度", key=f"{key_prefix}_add_stratum_dim"):
                    if st.session_state[count_key] < max_dims:
                        st.session_state[count_key] += 1
                        st.rerun()
        else:
            selected.append(
                st.selectbox(
                    f"分层维度 {i + 1}",
                    dim_options,
                    index=min(i, max_dims - 1),
                    key=f"{key_prefix}_stratum_dim_sel_{i}",
                )
            )

    valid = len(selected) == len(set(selected))
    if selected and not valid:
        st.error("分层维度不能重复，请调整。")
    return selected, valid


def render_stratified_split_config() -> Tuple[bool, List[str], bool]:
    """分层分流配置：复选框、维度选择与说明。返回 (是否启用, 维度列表, 配置是否有效)。"""
    use_stratified = st.checkbox(
        "启用分层分流",
        key="split_use_stratified",
        help="在各层内分别哈希分桶，适用于标准 AB 与多实验组。",
    )
    st.caption("分层分流可提升实验均衡性，但需确保每层样本量充足。")

    if not use_stratified:
        return False, [], True

    selected, valid = _render_stratum_dimension_pickers("split")
    st.caption(
        "模拟分层数据：按城市/等级等所选维度随机生成层标签；"
        "上传 CSV 时需含 **stratum** 列或所选维度对应列。"
    )
    return use_stratified, selected, valid


def render_aa_regenerate_stratified_config(
    default_enabled: bool,
    default_dimensions: Optional[List[str]] = None,
) -> Tuple[bool, List[str], bool]:
    """AA 重新分流模式：可编辑分层配置，默认与随机分流一致。"""
    if not st.session_state.get("aa_strat_defaults_applied"):
        st.session_state.aa_use_stratified = default_enabled
        dims = list(default_dimensions or [])
        if dims:
            st.session_state.aa_stratum_dim_count = len(dims)
            for i, label in enumerate(dims):
                st.session_state[f"aa_stratum_dim_sel_{i}"] = label
        st.session_state.aa_strat_defaults_applied = True

    use_stratified = st.checkbox(
        "启用分层分流",
        key="aa_use_stratified",
        help="可与固定数据集模式对比，观察分层对组间均衡性的影响。",
    )
    if not use_stratified:
        return False, [], True

    st.caption("分层分流可提升实验均衡性，但需确保每层样本量充足。")
    selected, valid = _render_stratum_dimension_pickers("aa")
    return use_stratified, selected, valid


def read_stratified_from_split(split: Dict[str, Any]) -> Tuple[bool, List[str]]:
    if not split:
        return False, []
    is_stratified = bool(
        split.get("is_stratified") or split.get("method") == "哈希分层分流"
    )
    dimensions = list(split.get("stratum_dimensions") or [])
    if is_stratified and not dimensions:
        count = st.session_state.get("split_stratum_dim_count", 1)
        for i in range(count):
            key = f"split_stratum_dim_sel_{i}"
            if key in st.session_state:
                dimensions.append(str(st.session_state[key]))
    return is_stratified, dimensions


VARIANT_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def default_variant_labels(n_versions: int) -> List[str]:
    """默认版本名：A 对照组、B 实验组…（多臂用不同字母区分）。"""
    if n_versions <= 0:
        return []
    if n_versions == 2:
        return ["A 对照组", "B 实验组"]
    labels = ["A 对照组"]
    for i in range(1, n_versions):
        letter = VARIANT_LETTERS[i] if i < len(VARIANT_LETTERS) else str(i)
        labels.append(f"{letter} 实验组")
    return labels


def variant_labels(n_versions: int) -> List[str]:
    return default_variant_labels(n_versions)


def _version_letter(label: str) -> Optional[str]:
    if len(label) >= 2 and label[0].isalpha() and label[1] == " ":
        return label[0].upper()
    return None


def version_visual(label: str) -> Dict[str, str]:
    """对照组 / 实验组视觉样式（底色、边框、图标）。"""
    letter = _version_letter(label)
    treatment_bars = {
        "B": "#F58518",
        "C": "#E45756",
        "D": "#72B7B2",
        "E": "#54A24B",
        "F": "#B279A2",
    }

    if "对照组" in label:
        return {
            "bg": "#E8F1FA",
            "border": "#4C78A8",
            "color": "#2B4C6F",
            "icon": letter or "A",
            "bar": "#4C78A8",
        }
    if "不参与实验" in label:
        return {
            "bg": "#F3F4F6",
            "border": "#9CA3AF",
            "color": "#4B5563",
            "icon": "○",
            "bar": "#9CA3AF",
        }
    if "实验组" in label or (letter and letter != "A"):
        bar = treatment_bars.get(letter or "B", "#F58518")
        return {
            "bg": "#FFF4E8",
            "border": bar,
            "color": "#9A4A0A",
            "icon": letter or "B",
            "bar": bar,
        }
    return {
        "bg": "#F5F5F5",
        "border": "#CCCCCC",
        "color": "#333333",
        "icon": letter or "·",
        "bar": "#888888",
    }


def version_display_label(label: str) -> str:
    if _version_letter(label):
        return label
    v = version_visual(label)
    return f"{v['icon']} {label}"


def version_metric_html(label: str, value: str, delta: str = "") -> str:
    v = version_visual(label)
    title = label if _version_letter(label) else f"{v['icon']} {label}"
    delta_html = (
        f'<div style="font-size:0.82rem;color:#666;margin-top:4px;">{delta}</div>'
        if delta
        else ""
    )
    return (
        f'<div style="background:{v["bg"]};border:1px solid {v["border"]};'
        f'border-left:4px solid {v["border"]};border-radius:8px;'
        f'padding:12px 14px;margin-bottom:4px;">'
        f'<div style="font-size:0.88rem;color:{v["color"]};font-weight:600;">'
        f"{title}</div>"
        f'<div style="font-size:1.45rem;font-weight:700;color:#111;margin-top:4px;">{value}</div>'
        f"{delta_html}</div>"
    )


def default_ratios(n_variants: int) -> List[float]:
    base, rem = divmod(100, n_variants)
    return [float(base + (1 if i < rem else 0)) for i in range(n_variants)]


def normalize_ratios(ratios: List[float], n_variants: int) -> List[float]:
    if len(ratios) != n_variants:
        return default_ratios(n_variants)
    total = sum(ratios)
    if total <= 0:
        return default_ratios(n_variants)
    return [r / total * 100.0 for r in ratios]


def build_hash_key(
    unit_value: str,
    experiment_unit: str,
    salt: str,
    stratum: Optional[str] = None,
) -> str:
    if stratum is not None:
        return f"{experiment_unit}:{unit_value}|{stratum}|{salt}"
    return f"{experiment_unit}:{unit_value}|{salt}"


def hash_bucket(key: str, algorithm: str = "MD5") -> int:
    if algorithm == "MurmurHash":
        try:
            import mmh3

            return mmh3.hash(key, signed=False) % HASH_BUCKETS
        except ImportError:
            pass
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % HASH_BUCKETS


def bucket_to_variant(bucket: int, ratios_percent: List[float]) -> int:
    """按累计流量比例将桶号映射到版本下标。"""
    counts = [int(round(r / 100.0 * HASH_BUCKETS)) for r in ratios_percent]
    # 确保所有变体至少获得 1 个桶，避免比例为 0 的变体被静默丢弃
    for i in range(len(counts)):
        if counts[i] <= 0:
            counts[i] = 1
    thresholds = np.cumsum(counts)
    if thresholds[-1] < HASH_BUCKETS:
        thresholds[-1] = HASH_BUCKETS
    for i, upper in enumerate(thresholds):
        if bucket < upper:
            return i
    return len(ratios_percent) - 1


def hash_assign(
    unit_values: np.ndarray,
    n_variants: int,
    salt: str,
    ratios: Optional[List[float]] = None,
    algorithm: str = "MD5",
    experiment_unit: str = "user_id",
    strata: Optional[np.ndarray] = None,
) -> np.ndarray:
    ratios_pct = normalize_ratios(ratios or default_ratios(n_variants), n_variants)
    assignments = np.empty(len(unit_values), dtype=int)
    for i, uid in enumerate(unit_values):
        stratum = strata[i] if strata is not None else None
        key = build_hash_key(str(uid), experiment_unit, salt, stratum)
        bucket = hash_bucket(key, algorithm)
        assignments[i] = bucket_to_variant(bucket, ratios_pct)
    return assignments


def make_unit_values(user_ids: np.ndarray, experiment_unit: str) -> np.ndarray:
    """按实验单位生成哈希键（user_id 可直接使用原 ID）。"""
    if experiment_unit == "user_id":
        return user_ids
    prefix = {"device_id": "dev", "session_id": "sess", "cookie_id": "ck"}.get(
        experiment_unit, "unit"
    )
    return np.array(
        [
            hashlib.md5(f"{prefix}:{u}".encode()).hexdigest()[:16]
            for u in user_ids.astype(str)
        ]
    )


def build_hash_split_rows(
    n_users: int,
    n_variants: int,
    labels: List[str],
    salt: str,
    experiment_unit: str = "user_id",
    algorithm: str = "MD5",
    ratios: Optional[List[float]] = None,
    strata: Optional[np.ndarray] = None,
    *,
    user_id_prefix: str = "aa_user",
    is_stratified: bool = False,
) -> List[Dict[str, Any]]:
    """生成用户列表并完成对照组/实验组哈希分桶。"""
    user_ids = np.array([f"{user_id_prefix}_{i+1}" for i in range(n_users)])
    unit_values = make_unit_values(user_ids, experiment_unit)
    variant_idx = hash_assign(
        unit_values,
        n_variants,
        salt,
        ratios=ratios,
        algorithm=algorithm,
        experiment_unit=experiment_unit,
        strata=strata,
    )
    assigned_labels = [labels[i] for i in variant_idx]
    rows: List[Dict[str, Any]] = []
    for i, uid in enumerate(user_ids):
        row: Dict[str, Any] = {
            "user_id": str(uid),
            "unit_id": str(unit_values[i]),
            "experiment_unit": experiment_unit,
            "version": assigned_labels[i],
        }
        if strata is not None:
            row["stratum"] = strata[i]
        rows.append(row)
    return rows


def split_result_payload(
    rows: List[Dict[str, Any]],
    *,
    exp_design: str,
    labels: List[str],
    ratios: List[float],
    algorithm: str,
    experiment_unit: str,
    is_stratified: bool,
    reuse_for_aa: bool = False,
    seed: Optional[int] = None,
    data_source: Optional[str] = None,
    stratum_dimensions: Optional[List[str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "rows": rows,
        "method": "哈希分层分流" if is_stratified else "哈希分流",
        "exp_design": exp_design,
        "labels": labels,
        "ratios": ratios,
        "algorithm": algorithm,
        "experiment_unit": experiment_unit,
        "reuse_for_aa": reuse_for_aa,
        "is_stratified": is_stratified,
    }
    if seed is not None:
        payload["seed"] = seed
    if data_source:
        payload["data_source"] = data_source
    if is_stratified and stratum_dimensions:
        payload["stratum_dimensions"] = list(stratum_dimensions)
    return payload
