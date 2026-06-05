"""Comprehensive tests for splitting.py hash-based assignment functions."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from splitting import (
    HASH_BUCKETS,
    build_hash_key,
    bucket_to_variant,
    combine_stratum_parts,
    default_ratios,
    default_variant_labels,
    format_stratified_summary,
    hash_assign,
    hash_bucket,
    normalize_ratios,
    split_result_payload,
)

# ============================================================================
# hash_bucket
# ============================================================================


class TestHashBucket:
    """Tests for hash_bucket(key, algorithm)."""

    def test_md5_same_key_same_bucket(self):
        key = "user_id:12345|my_salt"
        b1 = hash_bucket(key, "MD5")
        b2 = hash_bucket(key, "MD5")
        assert b1 == b2

    def test_md5_different_keys_different_buckets(self):
        b1 = hash_bucket("user_id:aaaa|salt", "MD5")
        b2 = hash_bucket("user_id:bbbb|salt", "MD5")
        assert b1 != b2

    def test_md5_bucket_in_range(self):
        for key in ["user_id:1|s", "device_id:abc|t", "", "x"]:
            b = hash_bucket(key, "MD5")
            assert 0 <= b < HASH_BUCKETS

    def test_md5_empty_key(self):
        b = hash_bucket("", "MD5")
        assert 0 <= b < HASH_BUCKETS
        # determinism still holds
        assert hash_bucket("", "MD5") == b

    def test_md5_special_characters(self):
        key = "user_id:中文|salt|!@#$%^&*()"
        b = hash_bucket(key, "MD5")
        assert 0 <= b < HASH_BUCKETS

    def test_murmurhash_same_key_same_bucket(self):
        pytest.importorskip("mmh3")
        key = "user_id:12345|my_salt"
        b1 = hash_bucket(key, "MurmurHash")
        b2 = hash_bucket(key, "MurmurHash")
        assert b1 == b2

    def test_murmurhash_bucket_in_range(self):
        pytest.importorskip("mmh3")
        for key in ["user_id:1|s", "device_id:abc|t", "", "x"]:
            b = hash_bucket(key, "MurmurHash")
            assert 0 <= b < HASH_BUCKETS

    def test_murmurhash_empty_key(self):
        pytest.importorskip("mmh3")
        b = hash_bucket("", "MurmurHash")
        assert 0 <= b < HASH_BUCKETS
        assert hash_bucket("", "MurmurHash") == b

    def test_different_algorithms_give_different_results(self):
        """MD5 vs MurmurHash should produce different buckets for the same key."""
        pytest.importorskip("mmh3")
        key = "user_id:test_user|experiment_salt"
        b_md5 = hash_bucket(key, "MD5")
        b_mm = hash_bucket(key, "MurmurHash")
        assert b_md5 != b_mm

    def test_fallback_to_md5_when_mmh3_missing(self, monkeypatch):
        """When mmh3 unavailable, MurmurHash should silently fall back to MD5."""
        # Simulate mmh3 not being importable
        import builtins
        original_import = builtins.__import__

        def block_mmh3(name, *args, **kwargs):
            if name == "mmh3":
                raise ImportError("No module named 'mmh3'")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_mmh3)

        key = "user_id:fallback_test|salt"
        b_md5 = hash_bucket(key, "MD5")
        b_mm = hash_bucket(key, "MurmurHash")
        # When mmh3 import fails, MurmurHash should produce the same as MD5
        assert b_md5 == b_mm

    def test_unknown_algorithm_falls_back_to_md5(self):
        """Any unrecognized algorithm string should fall through to MD5."""
        b = hash_bucket("user_id:x|salt", "SHA256")
        b_md5 = hash_bucket("user_id:x|salt", "MD5")
        assert b == b_md5
        assert 0 <= b < HASH_BUCKETS


# ============================================================================
# build_hash_key
# ============================================================================


class TestBuildHashKey:
    """Tests for build_hash_key(unit_value, experiment_unit, salt, stratum)."""

    def test_without_stratum(self):
        key = build_hash_key("user_001", "user_id", "exp1")
        assert key == "user_id:user_001|exp1"

    def test_with_stratum(self):
        key = build_hash_key("user_001", "user_id", "exp1", stratum="金牌")
        assert key == "user_id:user_001|金牌|exp1"

    def test_different_salt_different_key(self):
        k1 = build_hash_key("u1", "user_id", "salt_a")
        k2 = build_hash_key("u1", "user_id", "salt_b")
        assert k1 != k2

    def test_different_unit_different_key(self):
        k1 = build_hash_key("u1", "user_id", "s")
        k2 = build_hash_key("u1", "device_id", "s")
        assert k1 != k2

    def test_different_stratum_different_key(self):
        k1 = build_hash_key("u1", "user_id", "s", stratum="普通")
        k2 = build_hash_key("u1", "user_id", "s", stratum="钻石")
        assert k1 != k2

    def test_empty_unit_value(self):
        key = build_hash_key("", "user_id", "salt")
        assert key == "user_id:|salt"

    def test_none_stratum_omitted(self):
        key = build_hash_key("u1", "user_id", "s", stratum=None)
        assert key == "user_id:u1|s"

    def test_empty_salt(self):
        key = build_hash_key("u1", "user_id", "")
        assert key == "user_id:u1|"

    def test_empty_stratum(self):
        key = build_hash_key("u1", "user_id", "s", stratum="")
        assert key == "user_id:u1||s"


# ============================================================================
# bucket_to_variant
# ============================================================================


class TestBucketToVariant:
    """Tests for bucket_to_variant(bucket, ratios_percent)."""

    def test_50_50_split(self):
        ratios = [50.0, 50.0]
        assert bucket_to_variant(0, ratios) == 0
        assert bucket_to_variant(HASH_BUCKETS // 2 - 1, ratios) == 0
        assert bucket_to_variant(HASH_BUCKETS // 2, ratios) == 1
        assert bucket_to_variant(HASH_BUCKETS - 1, ratios) == 1

    def test_33_33_33_split(self):
        ratios = [33.0, 33.0, 34.0]
        # First third goes to variant 0
        b0 = bucket_to_variant(0, ratios)
        assert b0 == 0
        # Middle goes to variant 1
        mid = HASH_BUCKETS // 3 + 100
        b1 = bucket_to_variant(mid, ratios)
        assert b1 == 1
        # End goes to variant 2
        b2 = bucket_to_variant(HASH_BUCKETS - 1, ratios)
        assert b2 == 2

    def test_bucket_zero(self):
        ratios = [30.0, 70.0]
        assert bucket_to_variant(0, ratios) == 0

    def test_bucket_max_minus_one(self):
        ratios = [50.0, 50.0]
        assert bucket_to_variant(HASH_BUCKETS - 1, ratios) in (0, 1)

    def test_extreme_ratio_100_0(self):
        """Even with 0%, the variant gets at least 1 bucket so index is valid."""
        ratios = [100.0, 0.0]
        idx = bucket_to_variant(HASH_BUCKETS - 1, ratios)
        # The "0%" variant is guaranteed at least 1 bucket due to the count floor
        assert idx in (0, 1)

    def test_all_assignments_in_range(self):
        """Every bucket from 0..HASH_BUCKETS-1 resolves to a valid variant index."""
        for ratios in (
            [50.0, 50.0],
            [33.0, 33.0, 34.0],
            [25.0, 25.0, 25.0, 25.0],
            [10.0, 90.0],
            [1.0, 99.0],
            [0.1, 99.9],
        ):
            for bucket in range(HASH_BUCKETS):
                v = bucket_to_variant(bucket, ratios)
                assert 0 <= v < len(ratios), (
                    f"bucket={bucket} ratios={ratios} -> variant={v}"
                )

    def test_single_variant(self):
        ratios = [100.0]
        for b in [0, HASH_BUCKETS // 2, HASH_BUCKETS - 1]:
            assert bucket_to_variant(b, ratios) == 0

    def test_distribution_matches_ratios_50_50(self):
        """For 50/50, variants 0 and 1 should each get roughly half."""
        ratios = [50.0, 50.0]
        counts = [0, 0]
        for b in range(HASH_BUCKETS):
            counts[bucket_to_variant(b, ratios)] += 1
        assert counts[0] >= HASH_BUCKETS * 0.45
        assert counts[1] >= HASH_BUCKETS * 0.45

    def test_distribution_matches_ratios_70_30(self):
        ratios = [70.0, 30.0]
        counts = [0, 0]
        for b in range(HASH_BUCKETS):
            counts[bucket_to_variant(b, ratios)] += 1
        assert counts[0] >= HASH_BUCKETS * 0.65
        assert counts[1] >= HASH_BUCKETS * 0.25


# ============================================================================
# normalize_ratios
# ============================================================================


class TestNormalizeRatios:
    """Tests for normalize_ratios(ratios, n_variants)."""

    def test_already_normalized(self):
        result = normalize_ratios([50.0, 50.0], 2)
        np.testing.assert_array_almost_equal(result, [50.0, 50.0])

    def test_renormalize_to_100(self):
        result = normalize_ratios([1.0, 1.0, 1.0], 3)
        total = sum(result)
        assert abs(total - 100.0) < 1e-9
        np.testing.assert_array_almost_equal(result, [100 / 3] * 3)

    def test_renormalize_arbitrary_sum(self):
        result = normalize_ratios([3.0, 7.0], 2)
        np.testing.assert_array_almost_equal(result, [30.0, 70.0])

    def test_wrong_length_falls_back_to_default(self):
        result = normalize_ratios([50.0, 50.0], 3)
        expected = default_ratios(3)
        np.testing.assert_array_almost_equal(result, [34.0, 33.0, 33.0])

    def test_all_zeros_falls_back_to_default(self):
        result = normalize_ratios([0.0, 0.0, 0.0], 3)
        expected = default_ratios(3)
        np.testing.assert_array_almost_equal(result, [34.0, 33.0, 33.0])

    def test_negative_values_renormalize(self):
        """Negative values still sum, so they renormalize (sum=10 -> scale to 100)."""
        result = normalize_ratios([-10.0, 20.0], 2)
        # sum is 10.0 (> 0), so each ratio is scaled by 100/sum:
        # -10/10*100 = -100, 20/10*100 = 200
        np.testing.assert_array_almost_equal(result, [-100.0, 200.0])

    def test_single_variant(self):
        result = normalize_ratios([50.0], 1)
        np.testing.assert_array_almost_equal(result, [100.0])

    def test_empty_ratios_list(self):
        result = normalize_ratios([], 2)
        expected = default_ratios(2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_large_numbers(self):
        result = normalize_ratios([5000.0, 5000.0], 2)
        np.testing.assert_array_almost_equal(result, [50.0, 50.0])

    def test_floats_with_precision(self):
        result = normalize_ratios([1.0 / 3.0, 2.0 / 3.0], 2)
        total = sum(result)
        assert abs(total - 100.0) < 1e-9


# ============================================================================
# hash_assign
# ============================================================================


class TestHashAssign:
    """Tests for hash_assign(...)."""

    def test_assignments_in_valid_range(self):
        units = np.array([f"u{i}" for i in range(100)])
        assignments = hash_assign(units, 3, "test_salt")
        assert len(assignments) == 100
        assert np.all(assignments >= 0)
        assert np.all(assignments < 3)

    def test_deterministic(self):
        units = np.array([f"u{i}" for i in range(50)])
        a1 = hash_assign(units, 2, "salt", algorithm="MD5")
        a2 = hash_assign(units, 2, "salt", algorithm="MD5")
        np.testing.assert_array_equal(a1, a2)

    def test_different_salt_different_assignment(self):
        units = np.array([f"u{i}" for i in range(100)])
        a1 = hash_assign(units, 2, "salt_a")
        a2 = hash_assign(units, 2, "salt_b")
        assert not np.array_equal(a1, a2)

    def test_different_algorithm_may_differ(self):
        pytest.importorskip("mmh3")
        units = np.array([f"u{i}" for i in range(100)])
        a_md5 = hash_assign(units, 2, "salt", algorithm="MD5")
        a_mm = hash_assign(units, 2, "salt", algorithm="MurmurHash")
        assert not np.array_equal(a_md5, a_mm)

    def test_with_stratification(self):
        units = np.array([f"u{i}" for i in range(60)])
        strata = np.array(["普通"] * 20 + ["银牌"] * 20 + ["钻石"] * 20)
        assignments = hash_assign(units, 2, "salt", strata=strata)
        assert len(assignments) == 60
        assert np.all(assignments >= 0) and np.all(assignments < 2)

    def test_stratification_changes_assignment(self):
        """Same users in different strata should produce different distributions."""
        n = 200
        units = np.array([f"shared_{i}" for i in range(n)])
        strata_a = np.array(["普通"] * n)
        strata_b = np.array(["钻石"] * n)
        a1 = hash_assign(units.copy(), 2, "salt", strata=strata_a)
        a2 = hash_assign(units.copy(), 2, "salt", strata=strata_b)
        # Different stratum prefix in the hash key should yield a different
        # assignment pattern, not identical across all users
        assert not np.array_equal(a1, a2)

    def test_with_custom_ratios(self):
        units = np.array([f"u{i}" for i in range(200)])
        ratios = [10.0, 90.0]
        assignments = hash_assign(units, 2, "salt", ratios=ratios)
        assert len(assignments) == 200

    def test_none_strata_same_as_no_strata(self):
        units = np.array([f"u{i}" for i in range(50)])
        a1 = hash_assign(units, 2, "salt", strata=None)
        a2 = hash_assign(units, 2, "salt")
        np.testing.assert_array_equal(a1, a2)

    def test_empty_units(self):
        units = np.array([], dtype=str)
        assignments = hash_assign(units, 2, "salt")
        assert len(assignments) == 0

    def test_single_variant_all_zero(self):
        units = np.array([f"u{i}" for i in range(20)])
        assignments = hash_assign(units, 1, "salt")
        assert np.all(assignments == 0)

    def test_experiment_unit_parameter(self):
        units = np.array([f"u{i}" for i in range(30)])
        a1 = hash_assign(units, 2, "salt", experiment_unit="user_id")
        a2 = hash_assign(units, 2, "salt", experiment_unit="device_id")
        assert not np.array_equal(a1, a2)


# ============================================================================
# default_ratios
# ============================================================================


class TestDefaultRatios:
    """Tests for default_ratios(n_variants)."""

    def test_two_variants(self):
        result = default_ratios(2)
        assert result == [50.0, 50.0]
        assert sum(result) == 100.0

    def test_three_variants(self):
        result = default_ratios(3)
        assert result == [34.0, 33.0, 33.0]
        assert sum(result) == 100.0

    def test_four_variants(self):
        result = default_ratios(4)
        assert result == [25.0, 25.0, 25.0, 25.0]
        assert sum(result) == 100.0

    def test_single_variant(self):
        result = default_ratios(1)
        assert result == [100.0]
        assert sum(result) == 100.0

    def test_five_variants(self):
        result = default_ratios(5)
        assert result == [20.0, 20.0, 20.0, 20.0, 20.0]
        assert sum(result) == 100.0

    def test_sum_always_100(self):
        for n in range(1, 20):
            result = default_ratios(n)
            assert sum(result) == 100.0, f"n={n} sum={sum(result)}"
            # remainder is distributed evenly among first variants
            base = 100 // n
            rem = 100 % n
            for i, r in enumerate(result):
                expected = float(base + (1 if i < rem else 0))
                assert r == expected, f"n={n} i={i}"

    def test_zero_variants(self):
        """divmod(100, 0) raises ZeroDivisionError — verify the function raises."""
        with pytest.raises(ZeroDivisionError):
            default_ratios(0)


# ============================================================================
# default_variant_labels
# ============================================================================


class TestDefaultVariantLabels:
    """Tests for default_variant_labels(n_versions)."""

    def test_two_versions(self):
        labels = default_variant_labels(2)
        assert labels == ["A 对照组", "B 实验组"]

    def test_three_versions(self):
        labels = default_variant_labels(3)
        assert labels == ["A 对照组", "B 实验组", "C 实验组"]

    def test_single_version(self):
        labels = default_variant_labels(1)
        assert labels == ["A 对照组"]

    def test_zero_versions(self):
        labels = default_variant_labels(0)
        assert labels == []

    def test_negative_versions(self):
        labels = default_variant_labels(-1)
        assert labels == []

    def test_many_versions(self):
        labels = default_variant_labels(28)
        assert len(labels) == 28
        assert labels[0] == "A 对照组"
        # i=25 is Z (the 26th letter in VARIANT_LETTERS), so labels[25] = "Z 实验组"
        assert labels[25] == "Z 实验组"
        # i=26 >= 26 letters, falls back to str(26) -> "26 实验组"
        assert labels[26] == "26 实验组"
        assert labels[-1] == "27 实验组"

    def test_beyond_letter_limit(self):
        """Beyond 26 letters (A-Z) the function uses numeric strings, not AA wraps."""
        labels = default_variant_labels(30)
        assert len(labels) == 30
        assert labels[0] == "A 对照组"
        # indices 1-25 use B-Z from VARIANT_LETTERS
        assert labels[25] == "Z 实验组"
        # i >= 26: letter = str(i), so labels[26] = "26 实验组"
        assert labels[26] == "26 实验组"
        assert labels[27] == "27 实验组"
        assert labels[28] == "28 实验组"
        assert labels[29] == "29 实验组"


# ============================================================================
# split_result_payload
# ============================================================================


class TestSplitResultPayload:
    """Tests for split_result_payload(...)."""

    def test_contains_expected_keys(self):
        rows = [{"user_id": "u1", "version": "A 对照组"}]
        payload = split_result_payload(
            rows,
            exp_design="标准AB实验",
            labels=["A 对照组", "B 实验组"],
            ratios=[50.0, 50.0],
            algorithm="MD5",
            experiment_unit="user_id",
            is_stratified=False,
        )
        expected_keys = {
            "rows",
            "method",
            "exp_design",
            "labels",
            "ratios",
            "algorithm",
            "experiment_unit",
            "reuse_for_aa",
            "is_stratified",
        }
        assert expected_keys <= set(payload.keys())

    def test_non_stratified_method(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
        )
        assert payload["method"] == "哈希分流"

    def test_stratified_method(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=True,
            stratum_dimensions=["用户等级"],
        )
        assert payload["method"] == "哈希分层分流"

    def test_reuse_default_is_false(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
        )
        assert payload["reuse_for_aa"] is False

    def test_reuse_set_to_true(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False, reuse_for_aa=True,
        )
        assert payload["reuse_for_aa"] is True

    def test_seed_included_when_provided(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False, seed=123,
        )
        assert payload["seed"] == 123

    def test_seed_absent_when_none(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
        )
        assert "seed" not in payload

    def test_data_source_included(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
            data_source="uploaded.csv",
        )
        assert payload["data_source"] == "uploaded.csv"

    def test_data_source_absent_when_none(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
        )
        assert "data_source" not in payload

    def test_stratum_dimensions_included_when_stratified(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=True,
            stratum_dimensions=["城市", "用户等级"],
        )
        assert payload["stratum_dimensions"] == ["城市", "用户等级"]

    def test_stratum_dimensions_absent_when_not_stratified(self):
        payload = split_result_payload(
            [], exp_design="X", labels=[], ratios=[], algorithm="MD5",
            experiment_unit="user_id", is_stratified=False,
            stratum_dimensions=["城市"],
        )
        assert "stratum_dimensions" not in payload

    def test_rows_preserved(self):
        rows = [
            {"user_id": "u1", "version": "A 对照组"},
            {"user_id": "u2", "version": "B 实验组"},
        ]
        payload = split_result_payload(
            rows, exp_design="AB", labels=["A", "B"], ratios=[50, 50],
            algorithm="MD5", experiment_unit="user_id", is_stratified=False,
        )
        assert payload["rows"] == rows

    def test_correctly_preserves_labels_and_ratios(self):
        labels = ["A 对照组", "B 实验组", "C 实验组"]
        ratios = [34.0, 33.0, 33.0]
        payload = split_result_payload(
            [], exp_design="多臂", labels=labels, ratios=ratios,
            algorithm="MurmurHash", experiment_unit="device_id",
            is_stratified=False,
        )
        assert payload["labels"] == labels
        assert payload["ratios"] == ratios
        assert payload["algorithm"] == "MurmurHash"
        assert payload["experiment_unit"] == "device_id"
        assert payload["exp_design"] == "多臂"


# ============================================================================
# combine_stratum_parts
# ============================================================================


class TestCombineStratumParts:
    """Tests for combine_stratum_parts(parts)."""

    def test_single_part(self):
        result = combine_stratum_parts(["普通"])
        assert result == "普通"

    def test_two_parts(self):
        result = combine_stratum_parts(["一线城市", "普通"])
        assert result == "一线城市·普通"

    def test_three_parts(self):
        result = combine_stratum_parts(["移动端", "一线城市", "新用户"])
        assert result == "移动端·一线城市·新用户"

    def test_empty_list(self):
        result = combine_stratum_parts([])
        assert result == ""

    def test_empty_strings(self):
        result = combine_stratum_parts(["", ""])
        assert result == "·"

    def test_numeric_parts(self):
        result = combine_stratum_parts(["等级1", "等级2"])
        assert result == "等级1·等级2"


# ============================================================================
# format_stratified_summary
# ============================================================================


class TestFormatStratifiedSummary:
    """Tests for format_stratified_summary(is_stratified, dimensions)."""

    def test_not_enabled(self):
        result = format_stratified_summary(False, [])
        assert result == "分层分流未启用"

    def test_not_enabled_with_dimensions(self):
        """Even with dimensions, if not enabled, should say not enabled."""
        result = format_stratified_summary(False, ["城市", "用户等级"])
        assert result == "分层分流未启用"

    def test_one_dimension(self):
        result = format_stratified_summary(True, ["用户等级"])
        assert result == "分层分流已启用（按用户等级）"

    def test_two_dimensions(self):
        result = format_stratified_summary(True, ["城市", "用户等级"])
        assert result == "分层分流已启用（按城市、用户等级）"

    def test_three_dimensions(self):
        result = format_stratified_summary(True, ["城市", "用户等级", "设备类型"])
        assert result == "分层分流已启用（按城市、用户等级、设备类型）"

    def test_empty_dimensions_but_enabled(self):
        result = format_stratified_summary(True, [])
        assert result == "分层分流已启用"


# ============================================================================
# Integration / round-trip tests
# ============================================================================


class TestIntegration:
    """End-to-end tests exercising multiple functions together."""

    def test_full_round_trip_no_stratification(self, rng):
        """Build keys, hash, assign, verify all assignments are valid."""
        n_users = 500
        n_variants = 2
        user_ids = np.array([f"user_{i}" for i in range(n_users)])
        ratios = [50.0, 50.0]
        salt = "integration_test"

        assignments = hash_assign(
            user_ids, n_variants, salt, ratios=ratios,
            algorithm="MD5", experiment_unit="user_id",
        )
        assert len(assignments) == n_users
        assert set(np.unique(assignments)) <= {0, 1}

    def test_full_round_trip_with_stratification(self, rng):
        n_users = 300
        user_ids = np.array([f"user_{i}" for i in range(n_users)])
        strata = np.array(
            ["普通"] * 100 + ["银牌"] * 100 + ["钻石"] * 100
        )
        assignments = hash_assign(
            user_ids, 3, "strat_salt", strata=strata,
        )
        assert len(assignments) == n_users
        assert set(np.unique(assignments)) <= {0, 1, 2}

        # Within each stratum, both variants should appear
        for stratum_label in ["普通", "银牌", "钻石"]:
            mask = strata == stratum_label
            stratum_assignments = assignments[mask]
            unique = np.unique(stratum_assignments)
            assert len(unique) >= 2, (
                f"Stratum {stratum_label} has only {len(unique)} variant(s)"
            )

    def test_build_key_then_hash(self):
        """build_hash_key output is valid input to hash_bucket."""
        key = build_hash_key("user_42", "user_id", "test", stratum="一线城市")
        bucket = hash_bucket(key, "MD5")
        assert 0 <= bucket < HASH_BUCKETS

    def test_ratios_flow_to_assignment(self):
        """normalize_ratios -> bucket_to_variant produces valid results."""
        ratios = normalize_ratios([3.0, 7.0], 2)
        # These should be [30, 70]
        for b in range(0, HASH_BUCKETS, 500):
            v = bucket_to_variant(b, ratios)
            assert v in (0, 1)

    def test_payload_round_trip_no_stratified(self):
        """Build rows, create payload, verify payload structure is self-consistent."""
        rows = [
            {"user_id": "u1", "version": "A 对照组"},
            {"user_id": "u2", "version": "B 实验组"},
        ]
        payload = split_result_payload(
            rows, exp_design="AB", labels=["A 对照组", "B 实验组"],
            ratios=[50.0, 50.0], algorithm="MD5", experiment_unit="user_id",
            is_stratified=False,
        )
        assert payload["is_stratified"] is False
        assert payload["method"] == "哈希分流"
        assert payload["exp_design"] == "AB"
        assert len(payload["rows"]) == 2

    def test_payload_round_trip_stratified(self):
        rows = [
            {"user_id": "u1", "version": "A 对照组", "stratum": "普通"},
        ]
        payload = split_result_payload(
            rows, exp_design="标准AB实验",
            labels=["A 对照组", "B 实验组"],
            ratios=[50.0, 50.0], algorithm="MurmurHash",
            experiment_unit="device_id", is_stratified=True,
            stratum_dimensions=["用户等级"],
        )
        assert payload["is_stratified"] is True
        assert payload["method"] == "哈希分层分流"
        assert payload["stratum_dimensions"] == ["用户等级"]

    def test_deterministic_across_calls(self):
        """Multiple calls with the same inputs produce identical assignments."""
        units = np.array([f"u{i}" for i in range(100)])
        for _ in range(3):
            a = hash_assign(units, 2, "fixed_salt", algorithm="MD5")
            b = hash_assign(units, 2, "fixed_salt", algorithm="MD5")
            np.testing.assert_array_equal(a, b)
