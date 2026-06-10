"""改动类型选择器：st.selectbox + help 悬停即时显示定义。"""

from __future__ import annotations

import streamlit as st

from rollout_simulation import CHANGE_TYPES, change_type_detail_lines  # change_type_detail_lines 用于 ℹ️ 悬停提示


def render_change_type_selector(*, ct_key: str, label: str = "改动类型") -> str:
    """下拉选项，? 图标悬停即时显示当前类型的定义。"""
    if ct_key not in st.session_state:
        st.session_state[ct_key] = CHANGE_TYPES[0]
    current = str(st.session_state.get(ct_key) or CHANGE_TYPES[0])

    definition, _ = change_type_detail_lines(current)

    idx = CHANGE_TYPES.index(current) if current in CHANGE_TYPES else 0
    selected = st.selectbox(
        label if label else "改动类型",
        CHANGE_TYPES,
        index=idx,
        key=ct_key,
        help=f"定义：{definition}",
    )

    return str(selected)
