"""改动类型选择器：展开列表内展示定义与案例。"""

from __future__ import annotations

import html

import streamlit as st

from rollout_simulation import CHANGE_TYPES, change_type_detail_lines


def _option_picker(*, ct_key: str, current: str) -> None:
    """Popover / expander 内的选项列表。"""
    st.caption("展开后可查看各类型的定义与案例，点击「选择」确认。")
    for idx, ct in enumerate(CHANGE_TYPES):
        definition, example = change_type_detail_lines(ct)
        is_current = ct == current
        with st.container(border=True):
            title = f"✓ {ct}" if is_current else ct
            st.markdown(
                f'<p style="margin:0;font-weight:600;font-size:0.92rem;color:#101828;">'
                f"{html.escape(title)}</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p style="margin:0.35rem 0 0.15rem;font-size:0.8rem;line-height:1.45;'
                f'color:#475467;"><span style="color:#344054;font-weight:500;">定义：</span>'
                f"{html.escape(definition)}</p>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p style="margin:0;font-size:0.8rem;line-height:1.45;color:#475467;">'
                f'<span style="color:#344054;font-weight:500;">案例：</span>'
                f"{html.escape(example)}</p>",
                unsafe_allow_html=True,
            )
            if not is_current:
                if st.button("选择", key=f"{ct_key}_pick_{idx}", use_container_width=True):
                    st.session_state[ct_key] = ct
                    st.rerun()


def render_change_type_selector(*, ct_key: str, label: str = "改动类型") -> str:
    """展开列表后查看各类型的定义与案例。"""
    if ct_key not in st.session_state:
        st.session_state[ct_key] = CHANGE_TYPES[0]
    current = str(st.session_state.get(ct_key) or CHANGE_TYPES[0])

    st.markdown(
        f'<p style="font-size:0.875rem;font-weight:500;color:#31333f;'
        f'margin:0 0 0.35rem 0;">{html.escape(label)}</p>',
        unsafe_allow_html=True,
    )

    trigger_label = current
    if hasattr(st, "popover"):
        with st.popover(trigger_label, use_container_width=True):
            _option_picker(ct_key=ct_key, current=current)
    else:
        with st.expander(trigger_label, expanded=False):
            _option_picker(ct_key=ct_key, current=current)

    return str(st.session_state.get(ct_key) or CHANGE_TYPES[0])
