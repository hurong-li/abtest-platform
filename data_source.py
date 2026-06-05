"""数据源抽象 — 分离"生成模拟数据"和"上传 CSV"两条路径。

使用：
    ds = resolve_data_source()
    ds.render_controls(...)
    if ds.ensure_data():
        df = ds.get_data()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


class DataSource(ABC):
    """实验数据源协议。"""

    @abstractmethod
    def label(self) -> str:
        """数据源显示名。"""
        ...

    @abstractmethod
    def render_controls(
        self,
        *,
        split_rows: List[Dict[str, Any]],
        core: Dict[str, Any],
        core_name: str,
        core_type: str,
        north_name: str,
        target_days: int,
        ab_experiment: Dict[str, Any],
    ) -> None:
        """渲染数据源特有的 UI 控件（种子/文件上传等）。"""
        ...

    @abstractmethod
    def ensure_data(self) -> bool:
        """确保数据已就绪（懒生成/校验）。返回 True 表示有数据。"""
        ...

    def get_data(self) -> Optional[pd.DataFrame]:
        """返回当前数据 DataFrame，无数据时返回 None。"""
        return st.session_state.get("ab_metric_data")

    @property
    def supports_guardrails(self) -> bool:
        """是否支持护栏指标模拟。"""
        return False

    @property
    def supports_traffic_expansion(self) -> bool:
        """是否支持扩大流量（需重新模拟）。"""
        return False

    @property
    def supports_lazy_init(self) -> bool:
        """是否支持懒初始化（推进天数时自动生成数据）。"""
        return False


class SimulationDataSource(DataSource):
    """生成模拟数据。"""

    def __init__(self):
        self._sim_params: Dict[str, Any] = {}

    def label(self) -> str:
        return "生成模拟数据"

    def render_controls(self, *, split_rows, core, core_name, core_type,
                        north_name, target_days, ab_experiment, **kwargs):
        seed = st.number_input(
            "随机种子（可复现）", min_value=0, max_value=99999, value=42, step=1,
            key="ab_sim_seed",
        )
        sim_seed = int(seed)

        # 缓存参数，供 ensure_data 懒生成使用
        self._sim_params = dict(
            split_rows=split_rows, core=core, core_type=core_type,
            seed=sim_seed, ab_experiment=ab_experiment,
        )

        if st.session_state.get("ab_metric_data") is not None:
            if st.button("重新生成模拟数据", key="ab_sim_regenerate"):
                try:
                    from ab_simulation import (
                        _run_full_simulation,
                        _traffic_pct_from_experiment,
                    )
                    # 用独立计数器偏移种子，避免重复结果
                    cnt = st.session_state.get("_ab_regen_offset", 0) + 1
                    st.session_state._ab_regen_offset = cnt

                    _run_full_simulation(
                        split_rows,
                        core=core,
                        core_type=core_type,
                        seed=sim_seed + cnt,
                        guard_names=st.session_state.get("guardrail_metrics_list") or [],
                        traffic_pct=_traffic_pct_from_experiment(ab_experiment),
                    )
                    st.session_state.ab_experiment_current_day = 0
                    st.session_state.ab_experiment_status = "ready"
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

            metric_df = st.session_state.ab_metric_data
            if metric_df is not None:
                with st.expander("模拟明细预览", expanded=False):
                    st.caption(
                        "修改随机种子后点击「重新生成模拟数据」可重跑；推进实验天不会逐日重抽，"
                        " 仅按 **experiment_day** 累计纳入样本。"
                        " 预览前几行常集中在第 1 天属正常。"
                    )
                    preview = metric_df.head(15)
                    if "experiment_day" in metric_df.columns:
                        preview = metric_df.sort_values("experiment_day").head(15)
                    st.dataframe(preview, use_container_width=True, hide_index=True)

    def ensure_data(self) -> bool:
        if st.session_state.get("ab_metric_data") is not None:
            return True
        # 懒生成：首次点击"推进一天"时自动生成模拟数据
        p = self._sim_params
        if not p:
            st.error("请先在上方配置种子后生成模拟数据。")
            return False
        try:
            from ab_simulation import (
                _run_full_simulation,
                _traffic_pct_from_experiment,
            )
            _run_full_simulation(
                p["split_rows"],
                core=p["core"],
                core_type=p["core_type"],
                seed=p["seed"],
                guard_names=st.session_state.get("guardrail_metrics_list") or [],
                traffic_pct=_traffic_pct_from_experiment(p["ab_experiment"]),
            )
            return True
        except ValueError as e:
            st.error(str(e))
            return False

    @property
    def supports_guardrails(self) -> bool:
        return True

    @property
    def supports_traffic_expansion(self) -> bool:
        return True

    @property
    def supports_lazy_init(self) -> bool:
        return True


class UploadDataSource(DataSource):
    """上传 CSV 数据。"""

    def label(self) -> str:
        return "上传 CSV"

    def render_controls(self, *, split_rows, core, core_name, core_type,
                        north_name, target_days, ab_experiment, **kwargs):
        st.markdown(
            "CSV 需含 **user_id**（或与分流一致的 ID 列）、**metric_value**（决策指标；"
            "比例类为 0/1）。"
            + (f"可选 **{north_name}** 或 **north_star_value**（北极星指标）。" if north_name else "")
            + " 可选 **date** / **day**（按日趋势）。可含 **version** 列。"
        )

        uploaded = st.file_uploader("上传实验数据 CSV", type=["csv"], key="ab_sim_csv")
        if uploaded is None:
            return

        raw = pd.read_csv(uploaded)

        # ID 列检测
        id_col = (
            "user_id" if "user_id" in raw.columns
            else ("unit_id" if "unit_id" in raw.columns else None)
        )
        if id_col is None:
            st.error("CSV 需包含 **user_id** 或 **unit_id** 列。")
            return

        # 指标列检测
        metric_col = None
        for cand in [core_name, "metric_value", "metric", "value", "converted"]:
            if cand in raw.columns:
                metric_col = cand
                break
        if metric_col is None:
            st.error(f"CSV 需包含指标列（如 **metric_value** 或 **{core_name}**）。")
            return

        # 北极星列检测
        north_col = None
        for cand in [north_name, "north_star_value", "north_star"]:
            if cand and cand in raw.columns:
                north_col = cand
                break

        rename_map = {metric_col: "metric_value"}
        if north_col:
            rename_map[north_col] = "north_star_value"
        prepared = raw.rename(columns=rename_map)

        if "version" in prepared.columns:
            metric_df = prepared
        else:
            from ab_simulation import _merge_upload_with_split  # noqa: F811
            metric_df = _merge_upload_with_split(prepared, split_rows, id_col)

        from ab_simulation import _ensure_experiment_day_column, _invalidate_experiment_decision
        st.session_state.ab_metric_data = _ensure_experiment_day_column(
            metric_df, target_days
        )
        _invalidate_experiment_decision()
        st.dataframe(metric_df.head(15), use_container_width=True, hide_index=True)

    def ensure_data(self) -> bool:
        df = st.session_state.get("ab_metric_data")
        if df is not None and not df.empty:
            return True
        st.info("请先在上方上传 CSV 文件。")
        return False

    @property
    def supports_guardrails(self) -> bool:
        return False

    @property
    def supports_traffic_expansion(self) -> bool:
        return False

    @property
    def supports_lazy_init(self) -> bool:
        return False


# ═══════════════════════════════════════════
# 工厂函数
# ═══════════════════════════════════════════

def resolve_data_source() -> DataSource:
    """根据 session_state 返回当前数据源实例。"""
    source_label = st.session_state.get("ab_sim_data_source", "生成模拟数据")
    if source_label == "上传 CSV":
        return UploadDataSource()
    return SimulationDataSource()
