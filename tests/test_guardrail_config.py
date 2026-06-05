"""Comprehensive tests for guardrail_config.py functions."""

from __future__ import annotations

import sys

import pytest

# Ensure the abtest package is importable
sys.path.insert(0, "/Users/lihurong/Desktop/abtest")

from guardrail_config import (
    BOUND_ONE_SIDED_WORSE,
    BOUND_TWO_SIDED,
    MODE_ABSOLUTE_PP,
    MODE_RELATIVE_PCT,
    default_rule_for_metric,
    enrich_guardrail_row,
    ensure_guardrail_rules,
    evaluate_guardrail_status,
    format_acceptable_range,
)


# ============================================================================
# 1. default_rule_for_metric
# ============================================================================

class TestDefaultRuleForMetric:
    """Tests for default_rule_for_metric(name)."""

    def test_returns_dict_with_all_expected_keys(self):
        rule = default_rule_for_metric("退款率")
        assert isinstance(rule, dict)
        assert set(rule.keys()) == {
            "name",
            "enabled",
            "bound_type",
            "threshold_mode",
            "limit_pp",
            "limit_rel_pct",
        }

    def test_name_is_set_from_argument(self):
        rule = default_rule_for_metric("投诉率")
        assert rule["name"] == "投诉率"

    def test_enabled_is_true_by_default(self):
        rule = default_rule_for_metric("x")
        assert rule["enabled"] is True

    def test_bound_type_defaults_to_two_sided(self):
        rule = default_rule_for_metric("x")
        assert rule["bound_type"] == BOUND_TWO_SIDED

    def test_threshold_mode_defaults_to_absolute_pp(self):
        rule = default_rule_for_metric("x")
        assert rule["threshold_mode"] == MODE_ABSOLUTE_PP

    def test_limit_pp_defaults_to_5(self):
        rule = default_rule_for_metric("x")
        assert rule["limit_pp"] == 5.0

    def test_limit_rel_pct_defaults_to_20(self):
        rule = default_rule_for_metric("x")
        assert rule["limit_rel_pct"] == 20.0

    def test_empty_string_name_is_allowed(self):
        rule = default_rule_for_metric("")
        assert rule["name"] == ""

    def test_unicode_name_handled(self):
        rule = default_rule_for_metric("中文指标名 🚀")
        assert rule["name"] == "中文指标名 🚀"


# ============================================================================
# 2. ensure_guardrail_rules
# ============================================================================

class TestEnsureGuardrailRules:
    """Tests for ensure_guardrail_rules(guard_names, existing)."""

    # -- no existing rules ---------------------------------------------------

    def test_all_new_names_creates_rules_for_each(self):
        rules = ensure_guardrail_rules(["a", "b", "c"])
        assert set(rules.keys()) == {"a", "b", "c"}
        for name in ("a", "b", "c"):
            assert rules[name]["name"] == name
            assert rules[name]["enabled"] is True

    def test_empty_guard_names_returns_empty_dict(self):
        rules = ensure_guardrail_rules([])
        assert rules == {}

    def test_existing_is_none_treated_as_empty(self):
        rules = ensure_guardrail_rules(["x"], existing=None)
        assert set(rules.keys()) == {"x"}

    # -- existing rules preserved --------------------------------------------

    def test_existing_rule_preserved_with_custom_values(self):
        existing = {"a": default_rule_for_metric("a")}
        existing["a"]["limit_pp"] = 10.0
        existing["a"]["enabled"] = False
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["limit_pp"] == 10.0
        assert rules["a"]["enabled"] is False

    def test_existing_rules_filtered_to_guard_names(self):
        """Keys in existing but not in guard_names are dropped."""
        existing = {"a": default_rule_for_metric("a"), "b": default_rule_for_metric("b")}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert set(rules.keys()) == {"a"}
        assert "b" not in rules

    def test_new_name_added_alongside_existing(self):
        existing = {"a": default_rule_for_metric("a")}
        existing["a"]["limit_pp"] = 7.0
        rules = ensure_guardrail_rules(["a", "b"], existing=existing)
        assert rules["a"]["limit_pp"] == 7.0
        assert rules["b"]["limit_pp"] == 5.0  # default for new

    # -- missing defaults filled ---------------------------------------------

    def test_existing_rule_missing_bound_type_gets_default(self):
        existing = {"a": {"name": "a", "enabled": True}}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["bound_type"] == BOUND_TWO_SIDED

    def test_existing_rule_missing_threshold_mode_gets_default(self):
        existing = {"a": {"name": "a", "enabled": False}}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["threshold_mode"] == MODE_ABSOLUTE_PP

    def test_existing_rule_missing_limit_pp_gets_default(self):
        existing = {"a": {"name": "a"}}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["limit_pp"] == 5.0

    def test_existing_rule_missing_limit_rel_pct_gets_default(self):
        existing = {"a": {"name": "a"}}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["limit_rel_pct"] == 20.0

    def test_existing_rule_missing_name_gets_default(self):
        existing = {"a": {"enabled": False}}
        rules = ensure_guardrail_rules(["a"], existing=existing)
        assert rules["a"]["name"] == "a"

    def test_existing_rule_empty_dict_fills_all_defaults(self):
        """ensure_guardrail_rules fills setdefault keys but NOT 'enabled'."""
        existing = {"x": {}}
        rules = ensure_guardrail_rules(["x"], existing=existing)
        assert rules["x"]["name"] == "x"
        # "enabled" is NOT filled by setdefault in ensure_guardrail_rules
        assert "enabled" not in rules["x"]
        assert rules["x"]["bound_type"] == BOUND_TWO_SIDED
        assert rules["x"]["threshold_mode"] == MODE_ABSOLUTE_PP
        assert rules["x"]["limit_pp"] == 5.0
        assert rules["x"]["limit_rel_pct"] == 20.0

    def test_existing_rule_different_from_default_keeps_value(self):
        existing = {"m": {"name": "m", "bound_type": BOUND_ONE_SIDED_WORSE, "threshold_mode": MODE_RELATIVE_PCT, "limit_pp": 3.0, "limit_rel_pct": 15.0}}
        rules = ensure_guardrail_rules(["m"], existing=existing)
        assert rules["m"]["bound_type"] == BOUND_ONE_SIDED_WORSE
        assert rules["m"]["threshold_mode"] == MODE_RELATIVE_PCT
        assert rules["m"]["limit_pp"] == 3.0
        assert rules["m"]["limit_rel_pct"] == 15.0


# ============================================================================
# 3. format_acceptable_range
# ============================================================================

class TestFormatAcceptableRange:
    """Tests for format_acceptable_range(rule)."""

    # -- bilateral pp --------------------------------------------------------

    def test_bilateral_pp(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_ABSOLUTE_PP, "limit_pp": 5.0}
        assert format_acceptable_range(rule) == "±5 pp"

    def test_bilateral_pp_custom_limit(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_ABSOLUTE_PP, "limit_pp": 3.5}
        result = format_acceptable_range(rule)
        assert "±" in result
        assert "3.5" in result
        assert "pp" in result

    # -- unilateral pp -------------------------------------------------------

    def test_unilateral_pp(self):
        rule = {"bound_type": BOUND_ONE_SIDED_WORSE, "threshold_mode": MODE_ABSOLUTE_PP, "limit_pp": 5.0}
        assert format_acceptable_range(rule) == "≤ +5 pp"

    def test_unilateral_pp_custom_limit(self):
        rule = {"bound_type": BOUND_ONE_SIDED_WORSE, "threshold_mode": MODE_ABSOLUTE_PP, "limit_pp": 2.0}
        result = format_acceptable_range(rule)
        assert "≤ +" in result
        assert "2" in result
        assert "pp" in result

    # -- bilateral rel -------------------------------------------------------

    def test_bilateral_rel(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_RELATIVE_PCT, "limit_rel_pct": 20.0}
        assert format_acceptable_range(rule) == "相对变化 ±20%"

    def test_bilateral_rel_custom_limit(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_RELATIVE_PCT, "limit_rel_pct": 15.5}
        result = format_acceptable_range(rule)
        assert "相对变化 ±" in result
        assert "15.5" in result
        assert "%" in result

    # -- unilateral rel ------------------------------------------------------

    def test_unilateral_rel(self):
        rule = {"bound_type": BOUND_ONE_SIDED_WORSE, "threshold_mode": MODE_RELATIVE_PCT, "limit_rel_pct": 20.0}
        assert format_acceptable_range(rule) == "相对上升 ≤ +20%"

    def test_unilateral_rel_custom_limit(self):
        rule = {"bound_type": BOUND_ONE_SIDED_WORSE, "threshold_mode": MODE_RELATIVE_PCT, "limit_rel_pct": 30.0}
        result = format_acceptable_range(rule)
        assert "相对上升 ≤ +" in result
        assert "30" in result
        assert "%" in result

    # -- defaults when keys missing ------------------------------------------

    def test_missing_keys_fall_back_to_defaults(self):
        """When bound_type / threshold_mode are missing, defaults apply."""
        rule: dict = {}
        assert format_acceptable_range(rule) == "±5 pp"

    def test_missing_limit_pp_falls_back_to_5(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_ABSOLUTE_PP}
        assert format_acceptable_range(rule) == "±5 pp"

    def test_missing_limit_rel_pct_falls_back_to_20(self):
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_RELATIVE_PCT}
        assert format_acceptable_range(rule) == "相对变化 ±20%"


# ============================================================================
# 4. evaluate_guardrail_status
# ============================================================================

class TestEvaluateGuardrailStatus:
    """Tests for evaluate_guardrail_status(metric_name, control_rate, treatment_rate, rule)."""

    # -- disabled ------------------------------------------------------------

    def test_disabled_rule_returns_not_enabled(self):
        rule = default_rule_for_metric("m")
        rule["enabled"] = False
        icon, label, msg = evaluate_guardrail_status("m", 0.3, 0.4, rule)
        assert icon == "—"
        assert label == "未启用"
        assert "未配置监控阈值" in msg

    def test_disabled_rule_when_enabled_key_missing(self):
        """When 'enabled' key is missing, get(..., True) returns True — so it IS enabled."""
        rule = {"bound_type": BOUND_TWO_SIDED, "threshold_mode": MODE_ABSOLUTE_PP, "limit_pp": 5.0}
        # enabled is not in the dict → rule.get("enabled", True) → True
        icon, label, _ = evaluate_guardrail_status("m", 0.3, 0.4, rule)
        assert icon != "—"  # not disabled
        assert label != "未启用"

    # -- bilateral / absolute pp ---------------------------------------------

    def test_bilateral_pp_normal_small_diff(self):
        rule = default_rule_for_metric("m")
        icon, label, msg = evaluate_guardrail_status("m", 0.30, 0.31, rule)
        assert icon == "✅"
        assert label == "正常"

    def test_bilateral_pp_warning_approaching_boundary(self):
        rule = default_rule_for_metric("m")  # limit_pp=5, warn_lim=4
        # diff = (0.34 - 0.30) * 100 = 4.0 pp — exactly at warn_lim (not exceeded)
        # wait: warn_lim = 4.0. abs(4.0) > 4.0? No. So this should be normal.
        # Let's use 4.1 pp diff:
        # diff = (0.341 - 0.30) * 100 = 4.1 pp. abs(4.1) > 4.0 → 关注
        icon, label, msg = evaluate_guardrail_status("m", 0.30, 0.341, rule)
        assert icon == "⚠️"
        assert label == "关注"

    def test_bilateral_pp_exceeded_positive(self):
        rule = default_rule_for_metric("m")  # limit_pp=5
        # diff = (0.36 - 0.30) * 100 = 6.0 pp. abs(6.0) > 5.0 → 超限
        icon, label, msg = evaluate_guardrail_status("m", 0.30, 0.36, rule)
        assert icon == "❌"
        assert label == "超限"

    def test_bilateral_pp_exceeded_negative(self):
        rule = default_rule_for_metric("m")  # limit_pp=5
        # diff = (0.24 - 0.30) * 100 = -6.0 pp. abs(-6.0) > 5.0 → 超限
        icon, label, msg = evaluate_guardrail_status("m", 0.30, 0.24, rule)
        assert icon == "❌"
        assert label == "超限"

    def test_bilateral_pp_warning_negative_approaching(self):
        rule = default_rule_for_metric("m")  # warn_lim=4
        # diff = (0.26 - 0.30) * 100 = -4.0 pp. abs(-4.0) > 4.0? No (==).
        # diff = (0.259 - 0.30) * 100 = -4.1 pp. abs(-4.1) > 4.0 → 关注
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.259, rule)
        assert icon == "⚠️"
        assert label == "关注"

    def test_bilateral_pp_custom_limit(self):
        rule = default_rule_for_metric("m")
        rule["limit_pp"] = 2.0  # warn_lim = 1.6
        # diff = 1.0 — normal
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.31, rule)
        assert label == "正常"
        # diff = 1.8 — warning
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.318, rule)
        assert label == "关注"
        # diff = 2.5 — exceeded
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.325, rule)
        assert label == "超限"

    # -- unilateral / absolute pp --------------------------------------------

    def test_unilateral_pp_normal_small_increase(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        # diff = 2 pp, limit=5, warn=4
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.32, rule)
        assert label == "正常"

    def test_unilateral_pp_warning_approaching(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        # diff = 4.1 pp > warn_lim=4
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.341, rule)
        assert label == "关注"

    def test_unilateral_pp_exceeded(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        # diff = 6 pp > limit=5
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.36, rule)
        assert label == "超限"

    def test_unilateral_pp_improvement_still_normal(self):
        """One-sided (worse-only) should NOT flag improvement (negative diff)."""
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        # diff = -10 pp (big improvement)
        icon, label, _ = evaluate_guardrail_status("m", 0.40, 0.30, rule)
        assert label == "正常"
        assert icon == "✅"

    # -- bilateral / relative % ----------------------------------------------

    def test_bilateral_rel_normal(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0  # warn=16
        # rel = (0.33-0.30)/0.30*100 = 10% — within limit
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.33, rule)
        assert label == "正常"

    def test_bilateral_rel_warning(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0  # warn=16
        # rel = (0.35-0.30)/0.30*100 = 16.67% — > 16, < 20
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.35, rule)
        assert label == "关注"

    def test_bilateral_rel_exceeded(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel = (0.37-0.30)/0.30*100 = 23.33% — > 20
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.37, rule)
        assert label == "超限"

    def test_bilateral_rel_negative_exceeded(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel = (0.23-0.30)/0.30*100 = -23.33% — abs > 20
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.23, rule)
        assert label == "超限"

    # -- unilateral / relative % ---------------------------------------------

    def test_unilateral_rel_normal(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel = 10% — within
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.33, rule)
        assert label == "正常"

    def test_unilateral_rel_warning(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0  # warn=16
        # rel = 17% — > 16, < 20
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.351, rule)
        assert label == "关注"

    def test_unilateral_rel_exceeded(self):
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel = 25% — > 20
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.375, rule)
        assert label == "超限"

    def test_unilateral_rel_improvement_still_normal(self):
        """One-sided worse-only: negative rel (improvement) should be normal."""
        rule = default_rule_for_metric("m")
        rule["bound_type"] = BOUND_ONE_SIDED_WORSE
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel = (0.20-0.30)/0.30*100 = -33.33% — big improvement
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.20, rule)
        assert label == "正常"

    # -- edge case: control_rate = 0 -----------------------------------------

    def test_control_rate_zero_relative_mode(self):
        """When control_rate=0, rel_pct is forced to 0 to avoid division by zero."""
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 20.0
        # rel_pct=0 → abs(0) not > 16 → normal
        icon, label, msg = evaluate_guardrail_status("m", 0.0, 0.50, rule)
        assert label == "正常"

    def test_control_rate_zero_absolute_mode(self):
        """Absolute mode should still work when control_rate=0."""
        rule = default_rule_for_metric("m")  # limit_pp=5
        # diff = (0.10-0.00)*100 = 10 pp > 5 → 超限
        icon, label, _ = evaluate_guardrail_status("m", 0.0, 0.10, rule)
        assert label == "超限"

    # -- message contents ----------------------------------------------------

    def test_message_contains_metric_name(self):
        rule = default_rule_for_metric("退款率")
        _, _, msg = evaluate_guardrail_status("退款率", 0.30, 0.30, rule)
        assert "退款率" in msg

    def test_message_contains_pp_in_absolute_mode(self):
        rule = default_rule_for_metric("m")
        _, _, msg = evaluate_guardrail_status("m", 0.30, 0.36, rule)
        assert "pp" in msg

    def test_message_contains_percent_in_relative_mode(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        rule["limit_rel_pct"] = 5.0
        _, _, msg = evaluate_guardrail_status("m", 0.30, 0.32, rule)
        assert "%" in msg

    # -- boundary: exactly at warn limit -------------------------------------

    def test_below_warn_limit_is_normal(self):
        """diff just below warn_lim (4.0) stays normal."""
        rule = default_rule_for_metric("m")  # limit_pp=5, warn_lim=4
        # Use integer-scaled rates: control=0.0, treatment gives diff exactly
        # diff = (0.0399 - 0.0) * 100 = 3.99 pp < 4.0
        icon, label, _ = evaluate_guardrail_status("m", 0.0, 0.0399, rule)
        assert label == "正常"

    def test_at_warn_limit_triggers_warning(self):
        """Due to fp precision, diff at 4 pp boundary can trigger 关注.
        e.g. (0.34-0.30)*100 = 4.000…001 > 4.0 → 关注."""
        rule = default_rule_for_metric("m")  # limit_pp=5, warn_lim=4
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.34, rule)
        assert label == "关注"

    def test_at_limit_is_warning_not_exceeded(self):
        """abs_diff = 5.0 pp is NOT > 5.0, so only triggers 关注 not 超限."""
        rule = default_rule_for_metric("m")  # limit_pp=5, warn_lim=4
        # (0.35-0.30)*100 ≈ 5.000… > 4 → 关注, NOT > 5 → not 超限
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.35, rule)
        assert label == "关注"
        assert label != "超限"

    def test_just_above_limit_is_exceeded(self):
        rule = default_rule_for_metric("m")  # limit_pp=5
        # diff = 5.1 pp (well above 5.0, avoids fp ambiguity)
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.351, rule)
        assert label == "超限"

    # -- no difference -------------------------------------------------------

    def test_zero_difference_is_normal(self):
        rule = default_rule_for_metric("m")
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.30, rule)
        assert label == "正常"
        assert icon == "✅"

    def test_zero_difference_relative_mode_is_normal(self):
        rule = default_rule_for_metric("m")
        rule["threshold_mode"] = MODE_RELATIVE_PCT
        icon, label, _ = evaluate_guardrail_status("m", 0.30, 0.30, rule)
        assert label == "正常"


# ============================================================================
# 5. enrich_guardrail_row
# ============================================================================

class TestEnrichGuardrailRow:
    """Tests for enrich_guardrail_row(row, rule)."""

    def _make_row(self, name="投诉率", ctrl="30%", treat="35%"):
        return {"护栏指标": name, "对照组": ctrl, "实验组": treat}

    # -- normal case ---------------------------------------------------------

    def test_adds_acceptable_range_column(self):
        row = self._make_row()
        rule = default_rule_for_metric("投诉率")
        out = enrich_guardrail_row(row, rule)
        assert "可接受范围（用户预设）" in out
        assert out["可接受范围（用户预设）"] == format_acceptable_range(rule)

    def test_adds_status_column(self):
        row = self._make_row(ctrl="30%", treat="31%")  # 1 pp diff → normal
        rule = default_rule_for_metric("投诉率")
        out = enrich_guardrail_row(row, rule)
        assert "状态" in out
        assert "✅" in str(out["状态"])

    def test_preserves_original_columns(self):
        row = {"护栏指标": "a", "对照组": "30%", "实验组": "32%", "extra": 123}
        rule = default_rule_for_metric("a")
        out = enrich_guardrail_row(row, rule)
        assert out["护栏指标"] == "a"
        assert out["extra"] == 123

    def test_filters_out_underscore_prefixed_keys(self):
        row = {"护栏指标": "a", "对照组": "30%", "实验组": "32%", "_internal": "secret", "_debug": True}
        rule = default_rule_for_metric("a")
        out = enrich_guardrail_row(row, rule)
        assert "_internal" not in out
        assert "_debug" not in out

    def test_falls_back_to_rule_name_when_guardrail_key_missing(self):
        row = {"对照组": "30%", "实验组": "32%"}  # no 护栏指标 key
        rule = default_rule_for_metric("fallback_name")
        out = enrich_guardrail_row(row, rule)
        # name comes from rule
        assert "fallback_name" in str(out["状态"])

    # -- unparseable strings -------------------------------------------------

    def test_unparseable_control_returns_warning(self):
        row = {"护栏指标": "x", "对照组": "N/A", "实验组": "35%"}
        rule = default_rule_for_metric("x")
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" in str(out["状态"])
        assert "可接受范围（用户预设）" in out

    def test_unparseable_treatment_returns_warning(self):
        row = {"护栏指标": "x", "对照组": "30%", "实验组": "???"}
        rule = default_rule_for_metric("x")
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" in str(out["状态"])

    def test_empty_strings_return_warning(self):
        row = {"护栏指标": "x", "对照组": "", "实验组": ""}
        rule = default_rule_for_metric("x")
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" in str(out["状态"])

    # -- percent sign stripped -----------------------------------------------

    def test_percent_sign_stripped_from_values(self):
        """Values like '30.5%' should be parsed correctly after stripping %."""
        row = {"护栏指标": "m", "对照组": "30.5%", "实验组": "35.5%"}
        rule = default_rule_for_metric("m")  # limit_pp=5, diff=5.0 pp → exactly at limit, normal
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" not in str(out["状态"])

    def test_no_percent_sign_still_parsable(self):
        """Values without % like '30' should parse as-is."""
        row = {"护栏指标": "m", "对照组": "30", "实验组": "31"}
        rule = default_rule_for_metric("m")
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" not in str(out["状态"])

    # -- disabled rule -------------------------------------------------------

    def test_disabled_rule_produces_not_enabled_status(self):
        row = self._make_row()
        rule = default_rule_for_metric("投诉率")
        rule["enabled"] = False
        out = enrich_guardrail_row(row, rule)
        assert "—" in str(out["状态"])
        assert "未配置监控阈值" in str(out["状态"])

    # -- space trimming ------------------------------------------------------

    def test_whitespace_trimmed(self):
        row = {"护栏指标": "m", "对照组": "  30  %  ", "实验组": " 35 % "}
        rule = default_rule_for_metric("m")
        out = enrich_guardrail_row(row, rule)
        assert "数据不可用" not in str(out["状态"])

    # -- multiple extra keys preserved ---------------------------------------

    def test_multiple_custom_keys_preserved(self):
        row = {"护栏指标": "m", "对照组": "30%", "实验组": "31%", "A": 1, "B": 2, "C": 3}
        rule = default_rule_for_metric("m")
        out = enrich_guardrail_row(row, rule)
        assert out["A"] == 1
        assert out["B"] == 2
        assert out["C"] == 3
        # underscore keys excluded
        assert "_internal" not in out
