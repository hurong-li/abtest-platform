"""工作流步骤切换与页面滚动。"""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

WORKFLOW_TOP_ANCHOR_ID = "abtest-workflow-top"


def request_workflow_scroll_to_top() -> None:
    st.session_state["workflow_scroll_to_top"] = True


def go_to_workflow_step(step_key: str, *, group_id: str | None = None) -> None:
    """切换工作流步骤并在下一帧滚至主内容顶部。"""
    st.session_state.workflow_step = step_key
    if group_id is not None:
        st.session_state.workflow_group = group_id
    request_workflow_scroll_to_top()
    st.rerun()


def should_scroll_workflow_to_top() -> bool:
    return bool(st.session_state.get("workflow_scroll_to_top"))


def render_workflow_scroll_anchor() -> None:
    """在主内容最顶部放置锚点，供滚动脚本定位。"""
    if not should_scroll_workflow_to_top():
        return
    st.markdown(
        f'<div id="{WORKFLOW_TOP_ANCHOR_ID}" '
        f'style="height:0;margin:0;padding:0;overflow:hidden;"></div>',
        unsafe_allow_html=True,
    )
    components.html(
        f"""
        <script>
        (function () {{
            var doc = window.parent.document;
            var anchor = doc.getElementById("{WORKFLOW_TOP_ANCHOR_ID}");
            if (anchor) {{
                anchor.scrollIntoView({{ block: "start", behavior: "auto" }});
            }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def render_workflow_scroll_to_top_if_needed() -> None:
    """步骤切换后的渲染末尾，将主区域滚回顶部。"""
    if not st.session_state.pop("workflow_scroll_to_top", False):
        return
    components.html(
        f"""
        <script>
        (function () {{
            var anchorId = "{WORKFLOW_TOP_ANCHOR_ID}";
            function scrollMainToTop() {{
                var doc = window.parent.document;
                var anchor = doc.getElementById(anchorId);
                if (anchor) {{
                    try {{
                        anchor.scrollIntoView({{ block: "start", inline: "nearest", behavior: "auto" }});
                    }} catch (e) {{}}
                    var node = anchor.parentElement;
                    while (node) {{
                        if (node.scrollTop > 0) {{
                            node.scrollTop = 0;
                        }}
                        node = node.parentElement;
                    }}
                }}
                [
                    '[data-testid="stAppViewContainer"]',
                    '[data-testid="stMainBlockContainer"]',
                    '[data-testid="stMain"]',
                    "section.main",
                    ".main",
                ].forEach(function (sel) {{
                    doc.querySelectorAll(sel).forEach(function (el) {{
                        el.scrollTop = 0;
                        if (el.scrollTo) {{
                            el.scrollTo({{ top: 0, left: 0, behavior: "auto" }});
                        }}
                    }});
                }});
                try {{
                    window.parent.scrollTo(0, 0);
                }} catch (e) {{}}
            }}
            scrollMainToTop();
            [0, 50, 150, 350, 600].forEach(function (delay) {{
                setTimeout(scrollMainToTop, delay);
            }});
        }})();
        </script>
        """,
        height=0,
        width=0,
    )
