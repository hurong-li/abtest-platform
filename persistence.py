"""SQLite 持久化 — 实验配置、分析结果、决策记录存档。

基于 Python stdlib sqlite3，无需额外安装。
数据库文件位于 .abtest_experiments.db，已加入 .gitignore。
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from typing import Any, Dict, List, Optional

import streamlit as st

DB_PATH = ".abtest_experiments.db"

# ---- 需要序列化保存的 session_state key ----
_SAVE_KEYS = [
    # 实验基础配置
    "exp_design_final",
    "version_count_num",
    "experiment_basic_variant_labels",
    "experiment_basic_treatment_configs",
    # 指标配置
    "north_star",
    "core_metrics_list",
    "guardrail_metrics_list",
    "guardrail_rules",
    "core_metric_inference_config",
    "core_metric",
    "metrics_configured",
    # 样本量
    "sample_result",
    "traffic_history_stats",
    # 分流
    "split_result",
    "formal_split_result",
    "split_experiment_unit",
    "split_hash_algorithm",
    "split_experiment_salt",
    "split_use_stratified",
    "split_use_manual_ratios",
    # 灰度 / 启动
    "gray_validation_passed",
    "ab_transition_mode",
    "experiment_launch_config",
    "experiment_launched",
    "experiment_launch_time",
    # A/B 实验 (不存大数据 DataFrame)
    "ab_experiment",
    # 最终决策
    "final_decision_choice",
    "final_decision_confirmed",
    "final_decision_recommendation",
    "final_decision_history",
]

# 不能直接 JSON 序列化的 key（DataFrame 等）
_SKIP_KEYS = {
    "ab_metric_data",
    "rollout_sim_requests",
    "ab_guardrail_summaries",
    "ab_guardrail_display_rows",
}


# ═══════════════════════════════════════════
# 数据库初始化
# ═══════════════════════════════════════════


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """创建表（幂等）。"""
    with _get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            );
            CREATE TABLE IF NOT EXISTS analysis_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                snapshot_at TEXT NOT NULL,
                analysis_result_json TEXT,
                core_metrics_json TEXT,
                guardrail_results_json TEXT,
                FOREIGN KEY (experiment_id) REFERENCES experiments(id)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                event_name TEXT NOT NULL,
                event_value REAL,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_exp_id
            ON events(experiment_id);
            CREATE INDEX IF NOT EXISTS idx_events_exp_ts
            ON events(experiment_id, timestamp);
        """)
        conn.commit()


# ═══════════════════════════════════════════
# 序列化 / 反序列化
# ═══════════════════════════════════════════


def _serialize_config() -> Dict[str, Any]:
    """提取当前 session_state 中所有可序列化的配置 key。"""
    config: Dict[str, Any] = {}
    for key in _SAVE_KEYS:
        if key in _SKIP_KEYS:
            continue
        value = st.session_state.get(key)
        if value is None:
            continue
        try:
            json.dumps(value, ensure_ascii=False, default=str)
            config[key] = value
        except (TypeError, ValueError):
            continue
    return config


def _deserialize_to_session(config: Dict[str, Any]):
    """将序列化配置恢复至 st.session_state。"""
    for key, value in config.items():
        if key in _SKIP_KEYS:
            continue
        st.session_state[key] = value


# ═══════════════════════════════════════════
# CRUD
# ═══════════════════════════════════════════


def save_experiment(name: str, description: str = "") -> int:
    """保存当前实验配置到数据库，返回实验 ID。"""
    init_db()
    config = _serialize_config()
    now = datetime.datetime.now().isoformat()
    with _get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO experiments
               (name, description, created_at, updated_at, config_json, status)
               VALUES (?, ?, ?, ?, ?, 'active')""",
            (name, description, now, now, json.dumps(config, ensure_ascii=False, default=str)),
        )
        conn.commit()
        return cur.lastrowid


def update_experiment(experiment_id: int, name: str = "", description: str = ""):
    """更新已有实验的配置。"""
    init_db()
    config = _serialize_config()
    now = datetime.datetime.now().isoformat()
    with _get_conn() as conn:
        if name:
            conn.execute("UPDATE experiments SET name = ?, updated_at = ? WHERE id = ?",
                         (name, now, experiment_id))
        conn.execute(
            "UPDATE experiments SET config_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(config, ensure_ascii=False, default=str), now, experiment_id),
        )
        if description:
            conn.execute("UPDATE experiments SET description = ? WHERE id = ?",
                         (description, experiment_id))
        conn.commit()


def load_experiment(experiment_id: int) -> bool:
    """从数据库恢复实验配置到 st.session_state。成功返回 True。"""
    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
    if not row:
        return False
    config = json.loads(row["config_json"])
    _deserialize_to_session(config)
    return True


def list_experiments() -> List[Dict[str, Any]]:
    """列出所有已保存的实验。"""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT id, name, description, created_at, updated_at, status
               FROM experiments ORDER BY updated_at DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def delete_experiment(experiment_id: int):
    """删除实验及其关联快照。"""
    with _get_conn() as conn:
        conn.execute("DELETE FROM analysis_snapshots WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        conn.commit()


# ═══════════════════════════════════════════
# 分析快照
# ═══════════════════════════════════════════


def snapshot_analysis(experiment_id: int) -> Optional[int]:
    """保存当前分析结果快照。"""
    result = st.session_state.get("ab_analysis_result")
    if not result:
        return None

    init_db()
    now = datetime.datetime.now().isoformat()
    core_json = json.dumps(
        st.session_state.get("ab_core_metrics_analyses", []),
        ensure_ascii=False, default=str,
    )
    guard_json = json.dumps(
        st.session_state.get("ab_guardrail_display_rows", []),
        ensure_ascii=False, default=str,
    )
    result_json = json.dumps(result, ensure_ascii=False, default=str)

    with _get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO analysis_snapshots
               (experiment_id, snapshot_at, analysis_result_json, core_metrics_json, guardrail_results_json)
               VALUES (?, ?, ?, ?, ?)""",
            (experiment_id, now, result_json, core_json, guard_json),
        )
        conn.commit()
        return cur.lastrowid


def list_snapshots(experiment_id: int) -> List[Dict[str, Any]]:
    """列出某个实验的所有分析快照。"""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT id, snapshot_at FROM analysis_snapshots
               WHERE experiment_id = ? ORDER BY snapshot_at DESC""",
            (experiment_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ═══════════════════════════════════════════
# 导出
# ═══════════════════════════════════════════


def export_experiment_json(experiment_id: int) -> Optional[str]:
    """导出完整实验记录为 JSON 字符串。"""
    init_db()
    with _get_conn() as conn:
        exp = conn.execute(
            "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        if not exp:
            return None
        snaps = conn.execute(
            "SELECT * FROM analysis_snapshots WHERE experiment_id = ? ORDER BY snapshot_at",
            (experiment_id,),
        ).fetchall()
    data = {
        "experiment": dict(exp),
        "snapshots": [dict(s) for s in snaps],
        "exported_at": datetime.datetime.now().isoformat(),
    }
    return json.dumps(data, ensure_ascii=False, default=str, indent=2)


# ═══════════════════════════════════════════
# 实时事件聚合（API 上报数据）
# ═══════════════════════════════════════════


def get_experiment_events_df(experiment_id: int) -> "pd.DataFrame":
    """获取指定实验的全部上报事件，返回 DataFrame。"""
    import pandas as pd
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT user_id, variant, event_name, event_value, timestamp
               FROM events WHERE experiment_id = ?
               ORDER BY timestamp""",
            (experiment_id,),
        ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["user_id", "variant", "event_name", "event_value", "timestamp"])
    return pd.DataFrame([dict(r) for r in rows])


def get_events_count(experiment_id: int) -> int:
    """返回实验的事件总数。"""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM events WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
    return row["cnt"] if row else 0


def get_events_user_count(experiment_id: int) -> int:
    """返回实验的去重用户数。"""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT user_id) as cnt FROM events WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
    return row["cnt"] if row else 0


def aggregate_events_by_variant(experiment_id: int) -> Dict[str, Any]:
    """按 variant + event_name 聚合事件，返回 {variant: {event_name: mean_value}}。"""
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT variant, event_name,
                      AVG(event_value) as avg_val,
                      COUNT(*) as cnt,
                      COUNT(DISTINCT user_id) as users
               FROM events WHERE experiment_id = ? AND event_value IS NOT NULL
               GROUP BY variant, event_name""",
            (experiment_id,),
        ).fetchall()
    result: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        v = r["variant"]
        if v not in result:
            result[v] = {}
        result[v][r["event_name"]] = {
            "mean": r["avg_val"],
            "count": r["cnt"],
            "users": r["users"],
        }
    return result


# ═══════════════════════════════════════════
# 实验管理
# ═══════════════════════════════════════════


def set_experiment_status(experiment_id: int, status: str):
    """更新实验状态：active / paused / completed。"""
    with _get_conn() as conn:
        conn.execute(
            "UPDATE experiments SET status = ?, updated_at = ? WHERE id = ?",
            (status, datetime.datetime.now().isoformat(), experiment_id),
        )
        conn.commit()


def search_experiments(query: str) -> List[Dict[str, Any]]:
    """按名称/描述模糊搜索实验。"""
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT id, name, description, created_at, updated_at, status
               FROM experiments
               WHERE name LIKE ? OR description LIKE ?
               ORDER BY updated_at DESC""",
            (f"%{query}%", f"%{query}%"),
        ).fetchall()
    return [dict(r) for r in rows]


def get_experiment_stats() -> Dict[str, int]:
    """实验统计：各状态数量。"""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM experiments GROUP BY status"
        ).fetchall()
    return {r["status"]: r["cnt"] for r in rows}


def get_events_as_requests_df(experiment_id: int) -> "pd.DataFrame":
    """将事件表转换为请求级 DataFrame（供灰度监控使用）。

    每个事件变为一行，event_name 作为列名，event_value 作为列值。
    同一 user_id + timestamp 的多个事件合并为一行。
    """
    import pandas as pd
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT user_id, variant, event_name, event_value, timestamp
               FROM events WHERE experiment_id = ?
               ORDER BY timestamp""",
            (experiment_id,),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    # 透视：event_name → 列
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    pivot = df.pivot_table(
        index=["user_id", "variant", "timestamp"],
        columns="event_name",
        values="event_value",
        aggfunc="mean",
    ).reset_index()
    # 计算 timestamp_hour（与模拟数据格式一致）
    min_ts = pivot["timestamp"].min()
    pivot["timestamp_hour"] = (pivot["timestamp"] - min_ts).dt.total_seconds() / 3600.0
    return pivot


def compare_experiments(exp_id_a: int, exp_id_b: int) -> Dict[str, Any]:
    """对比两个实验的基本信息。"""
    with _get_conn() as conn:
        a = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id_a,)).fetchone()
        b = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id_b,)).fetchone()
    return {
        "a": dict(a) if a else None,
        "b": dict(b) if b else None,
        "events_a": get_events_count(exp_id_a),
        "events_b": get_events_count(exp_id_b),
        "users_a": get_events_user_count(exp_id_a),
        "users_b": get_events_user_count(exp_id_b),
    }
