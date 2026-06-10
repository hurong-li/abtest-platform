"""极简示例应用 — 演示如何接入 A/B 实验平台 API。

这是一个虚拟的电商首页，有两种版本：
- A 对照组：蓝色按钮，"立即购买"
- B 实验组：橙色按钮，"限时抢购"

运行方式（先启动平台再启动这个）：
1. ./start.sh                          # 启动 A/B 平台
2. python demo_app.py                  # 启动示例应用
3. 浏览器打开 http://localhost:8503    # 模拟用户访问
"""

import random
import time

from flask import Flask, render_template_string, request, session, g
import requests

API_BASE = "http://localhost:8502"

# 全局：当前实验的改动类型和 4 项技术指标名（启动时从 API 获取）
_tech_metric_names: set = set()
_change_type: str = ""


def _fetch_experiment_config():
    """启动时从 API 获取实验的改动类型和对应的技术指标。"""
    global _tech_metric_names, _change_type
    try:
        resp = requests.get(f"{API_BASE}/api/experiments/{EXPERIMENT_ID}/config", timeout=3)
        data = resp.json()
        _change_type = data.get("change_type", "后端接口逻辑变更")
        _tech_metric_names = {m["name"] for m in data.get("tech_metrics", [])}
        print(f"[demo] 改动类型: {_change_type}")
        print(f"[demo] 技术指标: {_tech_metric_names}")
    except Exception as e:
        print(f"[demo] 获取实验配置失败: {e}，使用默认")
        _tech_metric_names = {"P99 响应时间", "HTTP 5xx 错误率",
                              "业务错误码率", "日志丢失率"}


def _should_report(metric_name: str) -> bool:
    """只有属于当前改动类型的 4 项指标才上报。"""
    return metric_name in _tech_metric_names


def _report_tech_metric(event_name: str, event_value: float):
    """上报技术指标（非阻塞，仅上报当前改动类型对应的指标）。"""
    if not _should_report(event_name):
        return
    try:
        requests.post(f"{API_BASE}/api/events", json={
            "experiment_id": EXPERIMENT_ID,
            "user_id": str(session.get("user_id", request.remote_addr)),
            "variant": str(session.get("variant", "A 对照组")),
            "event_name": event_name,
            "event_value": event_value,
        }, timeout=1)
    except Exception:
        pass


def _auto_detect_experiment():
    """自动检测最近保存的实验 ID。"""
    try:
        resp = requests.get(f"{API_BASE}/api/experiments", timeout=2)
        exps = resp.json()
        if exps:
            return exps[0]["id"]
    except Exception:
        pass
    return 1


EXPERIMENT_ID = _auto_detect_experiment()
_fetch_experiment_config()  # 获取改动类型和对应的 4 项技术指标

app = Flask(__name__)
app.secret_key = "demo-secret-key"


# ═══════════════════════════════════════════
# 技术指标中间件：自动上报每次请求的耗时和状态码
# 覆盖所有后端可采集的指标（9 种改动类型 × 4 项）
# ═══════════════════════════════════════════

@app.before_request
def _start_timer():
    g._req_start = time.time()


@app.after_request
def _report_tech_metrics(response):
    elapsed = (time.time() - getattr(g, '_req_start', time.time())) * 1000
    status = response.status_code

    # 延迟类
    _report_tech_metric("P99 响应时间", elapsed)
    _report_tech_metric("下游调用P99", elapsed * 0.7)       # 模拟下游耗时 ≈ 主请求的 70%
    _report_tech_metric("推理P99耗时", elapsed * 1.5)       # 模拟推理耗时 ≈ 主请求的 150%
    _report_tech_metric("首屏时间", elapsed * 0.3)          # 模拟后端处理时间
    _report_tech_metric("锁等待时间", elapsed * 0.05)       # 模拟锁等待
    _report_tech_metric("首屏可交互时间", elapsed * 0.4)    # 模拟 TTI

    # 错误/异常类
    is_5xx = 1.0 if status >= 500 else 0.0
    is_4xx = 1.0 if 400 <= status < 500 else 0.0
    _report_tech_metric("HTTP 5xx 错误率", is_5xx)
    _report_tech_metric("业务错误码率", is_4xx)              # 4xx 视为业务错误
    _report_tech_metric("API 错误率", is_5xx)
    _report_tech_metric("下游错误率", 0.0)                   # 无下游调用时记为 0
    _report_tech_metric("下游超时率", 0.0)
    _report_tech_metric("配置错误率", 0.0)
    _report_tech_metric("推理超时率", 0.0)
    _report_tech_metric("渲染错误率", 0.0)

    # 系统资源类（模拟值：基于响应时间的相对值）
    cpu_est = min(0.9, 0.1 + elapsed / 5000)
    mem_est = min(0.9, 0.3 + elapsed / 10000)
    _report_tech_metric("CPU 使用率", cpu_est)
    _report_tech_metric("内存使用率", mem_est)
    _report_tech_metric("数据库连接数使用率", 0.3 + elapsed / 20000)
    _report_tech_metric("慢查询占比", 0.02 if elapsed > 500 else 0.01)
    _report_tech_metric("熔断触发次数", 0.0)
    _report_tech_metric("日志丢失率", 0.0)
    _report_tech_metric("配置覆盖率", 1.0)
    _report_tech_metric("业务指标突跳幅度", 0.0)

    return response

HTML = """
<!DOCTYPE html>
<html>
<head><title>电商首页 - A/B 测试 Demo</title>
<style>
  body { font-family: sans-serif; max-width: 600px; margin: 80px auto; text-align: center; }
  .variant-badge { display: inline-block; padding: 4px 12px; border-radius: 12px;
                   font-size: 12px; margin-bottom: 20px; }
  .btn { padding: 14px 40px; border: none; border-radius: 8px;
         font-size: 18px; cursor: pointer; color: white; margin-top: 20px; }
  .btn-a { background: #2563EB; }
  .btn-b { background: #EA580C; }
  .stats { margin-top: 40px; font-size: 14px; color: #666; }
  .metric { display: inline-block; margin: 0 20px; }
  .metric span { font-size: 24px; font-weight: bold; }
</style></head>
<body>
  <h2>🛒 电商首页</h2>
  <div class="variant-badge" style="background:{{ badge_color }};color:white">
    你看到的版本：{{ variant }}
  </div>

  <p>{{ product_desc }}</p>
  <button class="btn {{ btn_class }}" onclick="handleClick()">{{ btn_text }}</button>

  <div class="stats">
    <div class="metric">总访问 <span>{{ total_visits }}</span></div>
    <div class="metric">总点击 <span>{{ total_clicks }}</span></div>
  </div>

  <script>
    async function handleClick() {
      await fetch('/click', {method:'POST'});
      alert('✅ 点击事件已上报到 A/B 平台！');
      location.reload();
    }

    // ══════ 前端技术指标自动上报 ══════

    // 首屏时间 / 首屏可交互时间
    window.addEventListener('load', () => {
      const perf = performance.getEntriesByType('navigation')[0] || performance.timing;
      if (perf) {
        const fcp = perf.domContentLoadedEventEnd - perf.fetchStart;
        const tti = perf.domInteractive - perf.fetchStart;
        if (fcp > 0) reportFrontend('首屏时间', fcp);
        if (tti > 0) reportFrontend('首屏可交互时间', tti);
      }
    });

    // JS 异常率
    window.onerror = function(msg, url, line) {
      reportFrontend('JS 异常率', 1);
      reportFrontend('渲染错误率', 1);
    };

    // 资源加载失败率
    window.addEventListener('error', function(e) {
      if (e.target && e.target !== window) {
        reportFrontend('资源加载失败率', 1);
      }
    }, true);

    // 布局偏移 CLS
    let clsValue = 0;
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        if (!entry.hadRecentInput) clsValue += entry.value;
      }
      reportFrontend('布局偏移CLS', clsValue);
    }).observe({type: 'layout-shift', buffered: true});

    // 长任务占比
    let longTaskCount = 0, totalTaskCount = 0;
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        totalTaskCount++;
        if (entry.duration > 50) longTaskCount++;
      }
      reportFrontend('长任务占比', totalTaskCount > 0 ? longTaskCount / totalTaskCount : 0);
    }).observe({type: 'longtask', buffered: true});

    function reportFrontend(name, value) {
      fetch('/report-frontend', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({event_name: name, event_value: value}),
      }).catch(() => {});  // 静默失败
    }
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    """用户访问首页 — 调 API 确定看到哪个版本"""
    # 本地测试用随机用户 ID 模拟不同用户（生产环境用真实用户 ID）
    user_id = str(session.get("user_id", f"user_{random.randint(1, 100)}"))

    # ---- 核心：分流 ----
    try:
        resp = requests.post(f"{API_BASE}/api/assign", json={
            "experiment_id": EXPERIMENT_ID,
            "user_id": user_id,
        }, timeout=2)
        data = resp.json()
        variant = data["variant"]
    except Exception:
        variant = "A 对照组"  # API 不可用时默认版本

    session["user_id"] = user_id
    session["variant"] = variant

    # ---- 核心：上报曝光事件 ----
    try:
        requests.post(f"{API_BASE}/api/events", json={
            "experiment_id": EXPERIMENT_ID,
            "user_id": user_id,
            "variant": variant,
            "event_name": "visit",
            "event_value": 1,
        }, timeout=2)
    except Exception:
        pass

    session["visit_count"] = session.get("visit_count", 0) + 1

    is_a = "对照组" in variant
    return render_template_string(
        HTML,
        variant=variant,
        badge_color="#DBEAFE" if is_a else "#FEF3C7",
        badge_text_color="#1E40AF" if is_a else "#92400E",
        product_desc="精选好物，品质保证" if is_a else "🔥 限时特惠，全场5折起",
        btn_text="立即购买" if is_a else "限时抢购",
        btn_class="btn-a" if is_a else "btn-b",
        total_visits=session.get("visit_count", 0),
        total_clicks=session.get("click_count", 0),
    )


@app.route("/click", methods=["POST"])
def click():
    """用户点击按钮 — 调 API 上报点击事件"""
    user_id = session.get("user_id", request.remote_addr)
    variant = session.get("variant", "A 对照组")

    # ---- 核心：上报点击事件 ----
    try:
        requests.post(f"{API_BASE}/api/events", json={
            "experiment_id": EXPERIMENT_ID,
            "user_id": user_id,
            "variant": variant,
            "event_name": "click_rate",
            "event_value": 1,
        }, timeout=2)
    except Exception:
        pass

    session["click_count"] = session.get("click_count", 0) + 1
    return "ok"


@app.route("/report-frontend", methods=["POST"])
def report_frontend():
    """接收前端 JS 上报的浏览器端技术指标。"""
    data = request.get_json(silent=True) or {}
    event_name = data.get("event_name", "")
    event_value = data.get("event_value", 0)
    if event_name:
        _report_tech_metric(event_name, event_value)
    return "ok"


if __name__ == "__main__":
    print(f"\n  示例应用启动: http://localhost:8503\n")
    print(f"  确保 A/B 平台已启动: {API_BASE}\n")
    print(f"  打开浏览器访问 http://localhost:8503")
    print(f"  多刷新几次或换浏览器，可以看到不同版本\n")
    app.run(host="0.0.0.0", port=8503, debug=False)
