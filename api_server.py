"""A/B 实验平台 REST API — 实时分流 + 数据上报。

启动方式（独立于 Streamlit）：
    uvicorn api_server:app --host 0.0.0.0 --port 8502

端点：
    POST /api/assign       用户分流（返回 variant）
    POST /api/events       上报用户事件/指标
    GET  /api/experiments  列出可用实验
    GET  /api/health       健康检查
"""

from __future__ import annotations

import datetime
import json
import sqlite3
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# — 复用分流逻辑（无 Streamlit 依赖）—
import splitting

DB_PATH = ".abtest_experiments.db"


# ═══════════════════════════════════════════
# DB 工具
# ═══════════════════════════════════════════

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_events_table():
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                event_name TEXT NOT NULL,
                event_value REAL,
                timestamp TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_exp_id
            ON events(experiment_id)
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_exp_ts
            ON events(experiment_id, timestamp)
        """)
        conn.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_events_table()
    yield


app = FastAPI(title="A/B 实验平台 API", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════
# 请求/响应模型
# ═══════════════════════════════════════════

class AssignRequest(BaseModel):
    experiment_id: int
    user_id: str
    stratum: Optional[str] = None  # 可选分层维度值


class AssignResponse(BaseModel):
    experiment_id: int
    user_id: str
    variant: str
    variant_index: int
    hash_algorithm: str
    timestamp: str


class EventRequest(BaseModel):
    experiment_id: int
    user_id: str
    variant: str
    event_name: str
    event_value: Optional[float] = None
    timestamp: Optional[str] = None


class EventResponse(BaseModel):
    status: str
    event_id: int


class ExperimentInfo(BaseModel):
    id: int
    name: str
    description: str
    status: str
    created_at: str


# ═══════════════════════════════════════════
# 健康检查
# ═══════════════════════════════════════════

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "ab-platform-api"}


# ═══════════════════════════════════════════
# 用户分流
# ═══════════════════════════════════════════

def _load_experiment_config(experiment_id: int) -> Dict[str, Any]:
    """从 SQLite 加载实验配置（分流参数）。"""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT config_json, status FROM experiments WHERE id = ?",
            (experiment_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"实验 {experiment_id} 不存在")
    if row["status"] != "active":
        raise HTTPException(status_code=400, detail=f"实验 {experiment_id} 已结束/暂停")
    return json.loads(row["config_json"])


@app.post("/api/assign", response_model=AssignResponse)
def assign_user(req: AssignRequest):
    """对单个用户执行确定性分流，返回分配的变体名。"""
    config = _load_experiment_config(req.experiment_id)

    # 从实验配置中提取分流参数
    split_result = config.get("split_result") or {}
    formal = config.get("formal_split_result") or split_result or {}

    labels = formal.get("labels") or []
    if len(labels) < 2:
        raise HTTPException(status_code=400, detail="实验配置缺少变体标签")

    ratios = formal.get("ratios") or splitting.default_ratios(len(labels))
    algorithm = config.get("split_hash_algorithm") or "MD5"
    unit = config.get("split_experiment_unit") or "user_id"
    salt = config.get("split_experiment_salt") or "abtest"
    use_stratified = config.get("split_use_stratified") or False

    # 构建 hash key
    stratum_val = req.stratum if use_stratified and req.stratum else None
    hash_key = splitting.build_hash_key(req.user_id, unit, salt, stratum_val)

    # 计算 bucket → 变体
    bucket = splitting.hash_bucket(hash_key, algorithm)
    ratios_pct = splitting.normalize_ratios(ratios, len(labels))
    variant_idx = splitting.bucket_to_variant(bucket, ratios_pct)

    return AssignResponse(
        experiment_id=req.experiment_id,
        user_id=req.user_id,
        variant=labels[variant_idx] if variant_idx < len(labels) else labels[0],
        variant_index=variant_idx,
        hash_algorithm=algorithm,
        timestamp=datetime.datetime.now().isoformat(),
    )


# ═══════════════════════════════════════════
# 数据上报
# ═══════════════════════════════════════════

@app.post("/api/events", response_model=EventResponse)
def report_event(req: EventRequest):
    """上报单个用户事件/指标值（应用层在用户触发行为时调用）。"""
    _init_events_table()

    # 验证实验存在
    with _get_conn() as conn:
        exp = conn.execute(
            "SELECT id FROM experiments WHERE id = ?", (req.experiment_id,)
        ).fetchone()
    if not exp:
        raise HTTPException(status_code=404, detail=f"实验 {req.experiment_id} 不存在")

    ts = req.timestamp or datetime.datetime.now().isoformat()

    with _get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO events
               (experiment_id, user_id, variant, event_name, event_value, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (req.experiment_id, req.user_id, req.variant,
             req.event_name, req.event_value, ts),
        )
        conn.commit()
        event_id = cur.lastrowid

    return EventResponse(status="ok", event_id=event_id)


# ═══════════════════════════════════════════
# 实验配置（供应用获取改动类型和技术指标名）
# ═══════════════════════════════════════════

class TechMetricInfo(BaseModel):
    name: str
    low: float
    high: float
    unit: str


class ExperimentConfigResponse(BaseModel):
    experiment_id: int
    name: str
    change_type: str = ""
    tech_metrics: List[TechMetricInfo] = []


@app.get("/api/experiments/{experiment_id}/config", response_model=ExperimentConfigResponse)
def get_experiment_config(experiment_id: int):
    """返回实验的改动类型和对应的 4 项技术指标（供应用端中间件使用）。"""
    config = _load_experiment_config(experiment_id)

    # 从配置中提取改动类型
    treatment_configs = config.get("experiment_basic_treatment_configs") or []
    change_type = ""
    for tc in treatment_configs:
        ct = tc.get("change_type", "")
        if ct:
            change_type = ct
            break

    # 获取对应的 4 项技术指标
    import rollout_simulation as rs
    metrics = rs.CHANGE_TYPE_METRICS.get(change_type,
                                         rs.CHANGE_TYPE_METRICS.get("后端接口逻辑变更", []))
    tech_metrics = [
        TechMetricInfo(name=m[0], low=m[1], high=m[2], unit=m[3])
        for m in metrics
    ]

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT name FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
    exp_name = row["name"] if row else ""

    return ExperimentConfigResponse(
        experiment_id=experiment_id,
        name=exp_name,
        change_type=change_type,
        tech_metrics=tech_metrics,
    )


# ═══════════════════════════════════════════
# 实验列表
# ═══════════════════════════════════════════

@app.get("/api/experiments", response_model=List[ExperimentInfo])
def list_experiments():
    """列出所有已保存的实验（供外部应用选择）。"""
    with _get_conn() as conn:
        rows = conn.execute(
            """SELECT id, name, description, status, created_at
               FROM experiments ORDER BY updated_at DESC"""
        ).fetchall()
    return [dict(r) for r in rows]
