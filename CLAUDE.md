# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the app (Streamlit)
streamlit run app.py

# Install dependencies
pip install -r requirements.txt
```

There are no tests, linting, or build steps in this codebase.

## Architecture

This is a **Streamlit A/B test analysis tool** — a single-page stateful app driven by `st.session_state`. There is no database or backend server; all state lives in the Streamlit session.

### App entry point

[app.py](app.py) defines the full app. It has two modes toggled via `st.session_state.page`:
- `"welcome"` → `render_welcome()`: landing page with "Yes/No" to start
- `"app"` → `render_app()`: the main workflow

### Workflow (9 sequential steps in 4 groups)

Steps are defined in `WORKFLOW_GROUPS` in app.py. Each step is a key that gates the next — `_workflow_step_ready()` enforces preconditions:

| Group | Step Key | Description |
|-------|----------|-------------|
| 📊 实验设计 | `basic` | Experiment type (standard A/B vs multi-arm), version naming |
| | `metrics` | North star / core / guardrail metric config |
| | `calc` | Sample size calculation |
| | `split` | Traffic splitting (hash-based, stratified) |
| 🧪 实验运行 | `aa` | AA test — validates split uniformity |
| | `launch` | Gradual rollout (灰度启动): staged traffic increase + tech validation |
| | `sim` | A/B experiment simulation: generate/upload data, run cumulative analysis |
| 📈 结果分析 | `stats` | Statistical tests on experiment results |
| | `export` | Report export with final decision (full rollout / observe / stop) |

Sidebar navigation calls `go_to_workflow_step()` from [workflow_nav.py](workflow_nav.py), which sets state and triggers a rerun with a scroll-to-top anchor.

### Module dependency graph

```
app.py (orchestrator, all render functions)
├── workflow_nav.py          # scroll anchors, step switching
├── plot_style.py            # matplotlib CJK font setup (imported by report/simulation)
├── metric_config.py ──────── metric UI + state init
│   ├── ab_inference.py      # auto-detect inference method from data shape
│   ├── ab_stats.py          # sample size formulas, traffic analysis
│   └── guardrail_config.py  # guardrail thresholds (bound type, pp/pct)
├── splitting.py             # MD5/MurmurHash bucket assignment, strata simulation
├── aa_test.py               # AA test rendering + logic
│   ├── aa_diagnostic.py     # failure diagnostics (missing IDs, autocorrelation, bucket config)
│   └── splitting.py
├── experiment_launch.py     # rollout plan UI + gray validation
│   ├── rollout_simulation.py    # change types, request simulation engine, CSV validation
│   ├── rollout_evaluation.py    # stage templates, tech metric thresholds, evaluation rules
│   └── ab_transition.py         # seamless vs independent A/B transition
└── experiment_report.py     # final decision, north star trend caching, CI formatting
    └── ab_simulation.py     # experiment runtime: synthetic data gen, cumulative day-by-day analysis
```

### Key architectural patterns

1. **Session state as database**: All experiment config, split results, analysis outputs, and workflow progress are stored in `st.session_state`. Keys like `split_result`, `ab_experiment`, `ab_analysis_result`, `aa_report`, `rollout_stages`, `core_metrics_analyses` act as the "tables." Module-level `init_*_state()` functions (e.g., `init_metric_state()`, `init_launch_state()`) seed defaults.

2. **Formal vs transition splits**: `splitting.py` generates `split_result` during random traffic splitting. `ab_transition.py` may generate its own split for the A/B transition. To avoid clobbering the original, `preserve_formal_split_result()` saves a `formal_split_result` snapshot, and `get_formal_split_result()` is used by downstream consumers (AA test, simulation) to read the original.

3. **Cumulative experiment analysis**: The A/B simulation in `ab_simulation.py` assigns an `experiment_day` column to data and filters rows cumulatively (`≤ current_day`), then re-runs statistical tests. The `_invalidate_experiment_decision()` function clears cached analyses when data or traffic config changes.

4. **Hash-based traffic splitting** ([splitting.py](splitting.py)): Users are assigned to variants by hashing `{user_id}:{experiment_unit}:{salt}` with MD5 or MurmurHash, mapping into 10000 buckets, then partitioning buckets by ratio. Stratified splitting simulates strata by concatenating dimension values (e.g., "金牌·一线城市") before hashing.

5. **Inference method auto-detection** ([ab_inference.py](ab_inference.py)): Based on data characteristics — proportion (0/1 binary), continuous normal (skew ≤ 2, zeros ≤ 30%), continuous skewed, Poisson count (variance/mean ≤ 3), overdispersed count — a recommended test method is selected, with alternatives available.

6. **Gray rollout stages** ([rollout_evaluation.py](rollout_evaluation.py)): Default stages are 5% → 20% → 50% → 100% traffic. Each stage evaluates tech metrics (HTTP 5xx, P99 latency, JS exceptions, log loss rate) against warn/severe thresholds. Change type categorization affects the quality score weighting.

### Module roles (one line each)

- **`ab_stats.py`**: Pure statistical computation — sample sizes, traffic analysis, experiment day assignment.
- **`ab_inference.py`**: Inference method recommendation engine based on data distribution characteristics.
- **`splitting.py`**: Deterministic hash-based user-to-variant assignment with stratification support.
- **`aa_diagnostic.py`**: Root cause analysis for AA test failures — missing user IDs, autocorrelation, bucket configuration, bad split pattern detection.
- **`guardrail_config.py`**: Data structures for guardrail threshold rules (two-sided/one-sided, absolute pp/relative pct).
- **`rollout_simulation.py`**: Request-level simulation engine — generates synthetic hourly request data with tech metrics, plus CSV upload validation.
- **`rollout_evaluation.py`**: Evaluation logic for rollout stages — threshold checking, metric aggregation, hourly trend analysis.
- **`change_type_ui.py`**: Reusable change type picker component (popover/expander) wrapping types from `rollout_simulation.py`.
- **`plot_style.py`**: One-time matplotlib CJK font configuration to prevent garbled Chinese labels in charts.
- **`workflow_nav.py`**: Navigation helpers — step switching, JS-based scroll-to-top after navigation.
