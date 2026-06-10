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
        with st.container(border=True):
            st.caption("以下参数仅对模拟数据生效。")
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

class LiveDataSource(DataSource):
    """实时接入 — 从 API 上报的事件数据中读取实验指标。"""

    def label(self) -> str:
        return "实时接入"

    def render_controls(self, *, split_rows, core, core_name, core_type,
                        north_name, target_days, ab_experiment, **kwargs):
        import persistence

        exp_id = st.session_state.get("_live_experiment_id")
        if not exp_id:
            exps = persistence.list_experiments()
            if exps:
                exp_id = exps[0]["id"]
                st.session_state._live_experiment_id = exp_id
            else:
                st.warning("还没有保存过实验，请先保存：")
                save_name = st.text_input("实验名称", key="live_quick_save_name",
                                          placeholder="例如：首页AB测试")
                if st.button("💾 快速保存实验", disabled=not save_name,
                             key="live_quick_save_btn"):
                    persistence.save_experiment(save_name)
                    exps = persistence.list_experiments()
                    if exps:
                        st.session_state._live_experiment_id = exps[0]["id"]
                    st.success("已保存！")
                    st.rerun()
                st.caption("保存后即可通过 API 上报数据。")
                return

        events_count = persistence.get_events_count(exp_id)
        users_count = persistence.get_events_user_count(exp_id)

        st.metric("已上报事件", f"{events_count:,}")
        st.metric("去重用户", f"{users_count:,}")

        if st.button("🔄 刷新数据", key="refresh_live_data"):
            # 刷新时同时尝试加载数据到 ab_metric_data
            try:
                df = persistence.get_experiment_events_df(exp_id)
                if not df.empty:
                    core_list = st.session_state.get("core_metrics_list") or []
                    core_name = (core_list[0] if core_list else
                                 st.session_state.get("core_metric", {}).get("name", ""))
                    north_name = (st.session_state.get("north_star") or {}).get("name", "")
                    metric_df = _pivot_events_to_metric_df(df, core_name, north_name)
                    if not metric_df.empty:
                        st.session_state.ab_metric_data = metric_df
            except Exception:
                pass
            st.rerun()

        if events_count > 0:
            # 展示事件预聚合
            agg = persistence.aggregate_events_by_variant(exp_id)
            if agg:
                with st.expander("事件聚合预览", expanded=False):
                    rows = []
                    for variant, metrics in agg.items():
                        for ev_name, info in metrics.items():
                            rows.append({
                                "变体": variant,
                                "事件/指标": ev_name,
                                "均值": f"{info['mean']:.4f}",
                                "事件数": info["count"],
                                "用户数": info["users"],
                            })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # 显示 API 示例
        with st.expander("API 使用示例", expanded=False):
            st.code(
                f"# 1. 用户分流\n"
                f"curl -X POST http://localhost:8502/api/assign \\\n"
                f"  -H 'Content-Type: application/json' \\\n"
                f"  -d '{{\"experiment_id\": {exp_id}, \"user_id\": \"user_123\"}}'\n\n"
                f"# 2. 上报事件（前端曝光 → 上报 conversion）\n"
                f"curl -X POST http://localhost:8502/api/events \\\n"
                f"  -H 'Content-Type: application/json' \\\n"
                f"  -d '{{\"experiment_id\": {exp_id}, \"user_id\": \"user_123\", "
                f"\"variant\": \"B 实验组\", \"event_name\": \"conversion\", \"event_value\": 1}}'",
                language="bash",
            )

    def ensure_data(self) -> bool:
        import persistence
        exp_id = st.session_state.get("_live_experiment_id")
        if not exp_id:
            exps = persistence.list_experiments()
            if exps:
                exp_id = exps[0]["id"]
                st.session_state._live_experiment_id = exp_id
        if not exp_id:
            st.info("请先在左侧「实验存档」中保存实验，然后通过 API 上报数据。")
            return False

        # 从 SQLite 读取事件并构建 metric DataFrame
        df = persistence.get_experiment_events_df(exp_id)
        if df.empty:
            st.info("暂无实时数据。请在 demo app 中点击按钮，然后点🔄刷新。")
            return False

        # 将事件转换为 A/B 实验 DataFrame 格式
        # 每个事件的 event_value 作为指标值
        core_list = st.session_state.get("core_metrics_list") or []
        core_name = (core_list[0] if core_list else
                     st.session_state.get("core_metric", {}).get("name", "metric_value"))
        north_name = (st.session_state.get("north_star") or {}).get("name", "")

        # 透视：每个用户一行，variant + 各指标值
        metric_df = _pivot_events_to_metric_df(df, core_name, north_name)
        if metric_df.empty:
            st.info("事件数据无法转换为实验格式，请检查事件上报内容。")
            return False

        st.session_state.ab_metric_data = metric_df
        return True

    def get_data(self) -> Optional[pd.DataFrame]:
        return st.session_state.get("ab_metric_data")

    @property
    def supports_guardrails(self) -> bool:
        return True

    @property
    def supports_traffic_expansion(self) -> bool:
        return False

    @property
    def supports_lazy_init(self) -> bool:
        return False


def _pivot_events_to_metric_df(
    events_df: "pd.DataFrame", core_name: str, north_name: str = ""
) -> "pd.DataFrame":
    """将原始事件 DataFrame 转换为实验分析用的 metric DataFrame。

    事件格式: user_id, variant, event_name, event_value, timestamp
    输出格式: user_id, variant, metric_value[, north_star_value], experiment_day
    """
    if events_df.empty:
        return pd.DataFrame()

    work = events_df.copy()

    # 尝试解析 timestampe → experiment_day
    try:
        work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
        work["experiment_day"] = (
            (work["timestamp"] - work["timestamp"].min()).dt.total_seconds() / 86400.0
        ).astype(int) + 1
    except Exception:
        work["experiment_day"] = 1

    # 按 user_id + variant 聚合：取各 event_name 的 mean
    pivot_idx = ["user_id", "variant", "experiment_day"]
    metric_pivot = work.pivot_table(
        index=pivot_idx,
        columns="event_name",
        values="event_value",
        aggfunc="mean",
    ).reset_index()

    # 重命名为 metric_value / north_star_value
    if core_name and core_name in metric_pivot.columns:
        metric_pivot = metric_pivot.rename(columns={core_name: "metric_value"})
    elif "metric_value" not in metric_pivot.columns and len(metric_pivot.columns) > len(pivot_idx):
        # 取第一个 event_name 作为 metric_value
        first_ev = [c for c in metric_pivot.columns if c not in pivot_idx][0]
        metric_pivot = metric_pivot.rename(columns={first_ev: "metric_value"})
    else:
        metric_pivot["metric_value"] = 0

    if north_name and north_name in metric_pivot.columns:
        metric_pivot = metric_pivot.rename(columns={north_name: "north_star_value"})

    # 去掉 NaN
    metric_pivot["metric_value"] = metric_pivot["metric_value"].fillna(0)

    return metric_pivot


def resolve_data_source() -> DataSource:
    """根据 session_state 返回当前数据源实例。"""
    source_label = st.session_state.get("ab_sim_data_source", "生成模拟数据")
    if source_label == "上传 CSV":
        return UploadDataSource()
    if source_label == "实时接入":
        return LiveDataSource()
    return SimulationDataSource()
