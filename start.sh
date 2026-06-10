#!/bin/bash
# A/B 实验平台一键启动
# Streamlit UI (端口 8501) + FastAPI (端口 8502)

echo "=== A/B 实验平台 ==="
echo "Streamlit UI : http://localhost:8501"
echo "API 文档     : http://localhost:8502/docs"
echo ""

# 启动 API 服务器（后台）
uvicorn api_server:app --host 0.0.0.0 --port 8502 &
API_PID=$!
echo "API 服务器已启动 (PID: $API_PID)"

# 启动 Streamlit（前台）
streamlit run app.py --server.port 8501

# Streamlit 退出后关闭 API
kill $API_PID 2>/dev/null
echo "已关闭。"
