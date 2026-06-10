"""统一数据加载 — 一份 CSV 多个阶段共享，自动提取各阶段需要的列。

使用方式（每个阶段调用）：
    _render_shared_uploader()              # 渲染上传控件 + 列提示 + 缺失警告
    df = load_for_stage("aa")              # 自动提取 AA 需要的列
    df = load_for_stage("gray")            # 自动提取灰度需要的列
    df = load_for_stage("ab")              # 自动提取 A/B 需要的列
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

# ═══════════════════════════════════════════
# 各阶段需要的列定义
# ═══════════════════════════════════════════

# AA 测试
AA_REQUIRED = ["user_id", "variant"]
AA_BIZ_HINT = "核心指标列（如「点击率」「转化率」— 与指标配置中的名称一致）"

# 灰度测试
GRAY_REQUIRED = ["timestamp", "user_id", "variant"]
GRAY_TECH_HINT = "技术指标列（如「P99 响应时间」「HTTP 5xx 错误率」— 与改动类型对应）"
GRAY_BIZ_HINT = "核心/护栏指标列（可选，与指标配置中的名称一致）"

# A/B 实验
AB_REQUIRED = ["user_id", "variant"]
AB_BIZ_HINT = "决策指标列（如「点击率」— 与指标配置中的核心指标名称一致）"
AB_OPTIONAL = ["experiment_day", "date"]


def _shared_cache_key() -> str:
    return "_shared_csv_cache"


def has_shared_csv() -> bool:
    return st.session_state.get(_shared_cache_key()) is not None


def get_shared_csv() -> Optional[pd.DataFrame]:
    return st.session_state.get(_shared_cache_key())


def set_shared_csv(df: pd.DataFrame):
    st.session_state[_shared_cache_key()] = df


def clear_shared_csv():
    st.session_state.pop(_shared_cache_key(), None)


# ═══════════════════════════════════════════
# 渲染上传控件
# ═══════════════════════════════════════════


def render_shared_uploader(stage: str) -> Optional[pd.DataFrame]:
    """渲染统一上传控件 + 各阶段列提示 + 缺失检查。

    stage: "aa" | "gray" | "ab"

    返回提取后的 DataFrame，列不足时返回 None 并展示错误。
    """
    required, tech_hint, biz_hint, optional = _stage_spec(stage)

    # — 共享开关 —
    share = st.checkbox(
        "共享到其他阶段",
        value=True,
        key=f"shared_csv_share_{stage}",
        help="勾选：上传后缓存，其他阶段可复用。取消：仅本阶段使用，不覆盖共享缓存。",
    )

    # — 上传区域 —
    uploaded = st.file_uploader(
        "上传实验数据 CSV",
        type=["csv"],
        key=f"shared_csv_upload_{stage}",
        help="可上传一份全量 CSV 供所有阶段共用，或每阶段上传各自需要的列。",
    )

    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"无法读取 CSV：{exc}")
            return None
        if share:
            set_shared_csv(raw)
            st.success(f"已加载 {len(raw):,} 行，所有阶段均可使用。")
        else:
            st.success(f"已加载 {len(raw):,} 行（仅本阶段使用）。")
    else:
        # 尝试从共享缓存读取
        shared = get_shared_csv()
        if shared is not None:
            raw = shared
            st.caption(f"使用已上传的共享数据（{len(raw):,} 行）")
        else:
            _show_stage_hint(stage, required, tech_hint, biz_hint, optional)
            return None

    # — 列检查 + 自动提取 —
    df, missing = _extract_stage_columns(raw, stage, required, optional)

    if missing:
        st.warning(
            f"当前阶段缺少以下列：**{', '.join(missing)}**。"
            f"请确保 CSV 包含这些列，或上传包含完整数据的文件。"
        )
        return None

    if df is not None:
        extracted = [c for c in df.columns if c not in required and c not in optional]
        st.caption(
            f"已提取 **{len(df.columns)}** 列（{', '.join(extracted[:5])}"
            + (f"...等**{len(extracted)}** 个指标" if len(extracted) > 5 else "")
            + f"），**{len(df)}** 行。"
        )

    return df


# ═══════════════════════════════════════════
# 内部
# ═══════════════════════════════════════════


def _stage_spec(stage: str) -> Tuple[List[str], str, str, List[str]]:
    """返回 (required_cols, tech_hint, biz_hint, optional_cols)。"""
    if stage == "aa":
        return AA_REQUIRED, "", AA_BIZ_HINT, []
    elif stage == "gray":
        return GRAY_REQUIRED, GRAY_TECH_HINT, GRAY_BIZ_HINT, []
    elif stage == "ab":
        return AB_REQUIRED, "", AB_BIZ_HINT, AB_OPTIONAL
    return [], "", "", []


def _show_stage_hint(stage: str, required: List[str], tech_hint: str,
                     biz_hint: str, optional: List[str]):
    """展示当前阶段需要的列提示。"""
    parts = [f"**基础列**：{', '.join(required)}"]
    if tech_hint:
        parts.append(f"**技术指标列**：{tech_hint}")
    if biz_hint:
        parts.append(f"**业务指标列**：{biz_hint}")
    if optional:
        parts.append(f"**可选列**：{', '.join(optional)}")
    st.info("\n\n".join(parts))
    st.caption("可上传一份全量 CSV 供所有阶段共用，或每阶段上传各自需要的列。")


def _extract_stage_columns(
    raw: pd.DataFrame,
    stage: str,
    required: List[str],
    optional: List[str],
) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """从原始 CSV 中提取当前阶段需要的列。

    返回 (提取后的 DataFrame, 缺失的必需列列表)。
    """
    # 检查必需列
    missing = [c for c in required if c not in raw.columns]
    if missing:
        return None, missing

    # 提取：必需列 + 所有额外列（技术/业务指标自动识别）
    keep = list(required)
    for col in raw.columns:
        if col not in keep:
            keep.append(col)

    df = raw[keep].copy()

    # 标准化列名
    if stage == "aa":
        # AA 需要 version 列（兼容 variant）
        if "variant" in df.columns and "version" not in df.columns:
            df = df.rename(columns={"variant": "version"})

    if stage == "gray":
        # 灰度需要 timestamp_hour
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["timestamp_hour"] = (
                (df["timestamp"] - df["timestamp"].min()).dt.total_seconds() / 3600.0
            )
        # 数值列规范化
        skip = {"timestamp", "user_id", "variant", "version", "timestamp_hour"}
        for col in df.columns:
            if col not in skip:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if stage == "ab":
        if "variant" in df.columns and "version" not in df.columns:
            df = df.rename(columns={"variant": "version"})

    return df, []