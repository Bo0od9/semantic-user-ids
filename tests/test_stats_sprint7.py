from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_stats_sprint7():
    """Load scripts/stats_sprint7.py as a module without invoking main()."""
    if "stats_sprint7" in sys.modules:
        return sys.modules["stats_sprint7"]
    path = REPO_ROOT / "scripts" / "stats_sprint7.py"
    spec = importlib.util.spec_from_file_location("stats_sprint7", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["stats_sprint7"] = module
    spec.loader.exec_module(module)
    return module


def test_align_diffs_across_seeds_handles_mismatched_uid_order():
    """Critical regression: seeds may emit uids in different orders."""
    mod = _load_stats_sprint7()
    seed1 = (np.array([1, 2, 3]), np.array([0.1, 0.2, 0.3]))
    seed2 = (np.array([3, 1, 2]), np.array([0.6, 0.4, 0.5]))
    common, stack = mod.align_diffs_across_seeds([seed1, seed2])
    np.testing.assert_array_equal(common, np.array([1, 2, 3]))
    expected_means = np.array([(0.1 + 0.4) / 2, (0.2 + 0.5) / 2, (0.3 + 0.6) / 2])
    np.testing.assert_allclose(stack.mean(axis=1), expected_means)


def test_align_diffs_across_seeds_intersects_uid_sets():
    """When seeds emit different uid SETS, only the intersection survives."""
    mod = _load_stats_sprint7()
    seed1 = (np.array([1, 2, 3, 4]), np.array([0.1, 0.2, 0.3, 0.4]))
    seed2 = (np.array([2, 3, 5]), np.array([0.5, 0.6, 0.7]))
    common, stack = mod.align_diffs_across_seeds([seed1, seed2])
    np.testing.assert_array_equal(common, np.array([2, 3]))
    np.testing.assert_array_equal(stack[:, 0], np.array([0.2, 0.3]))
    np.testing.assert_array_equal(stack[:, 1], np.array([0.5, 0.6]))


def test_align_diffs_across_seeds_empty_intersection():
    """Disjoint uid sets → empty common, empty stack with correct second dim."""
    mod = _load_stats_sprint7()
    seed1 = (np.array([1, 2]), np.array([0.1, 0.2]))
    seed2 = (np.array([3, 4]), np.array([0.3, 0.4]))
    common, stack = mod.align_diffs_across_seeds([seed1, seed2])
    assert common.size == 0
    assert stack.shape == (0, 2)


def test_align_diffs_across_seeds_single_seed_passthrough():
    mod = _load_stats_sprint7()
    seed1 = (np.array([3, 1, 2]), np.array([0.3, 0.1, 0.2]))
    common, stack = mod.align_diffs_across_seeds([seed1])
    np.testing.assert_array_equal(common, np.array([1, 2, 3]))
    np.testing.assert_array_equal(stack[:, 0], np.array([0.1, 0.2, 0.3]))


def test_align_diffs_across_seeds_three_seeds_consistent_order():
    """Three seeds with three different orders — per-uid means must be"""
    mod = _load_stats_sprint7()
    seed1 = (np.array([1, 2, 3]), np.array([1.0, 2.0, 3.0]))
    seed2 = (np.array([2, 1, 3]), np.array([20.0, 10.0, 30.0]))
    seed3 = (np.array([3, 2, 1]), np.array([300.0, 200.0, 100.0]))
    common, stack = mod.align_diffs_across_seeds([seed1, seed2, seed3])
    np.testing.assert_array_equal(common, np.array([1, 2, 3]))
    expected = np.array(
        [
            (1.0 + 10.0 + 100.0) / 3,
            (2.0 + 20.0 + 200.0) / 3,
            (3.0 + 30.0 + 300.0) / 3,
        ]
    )
    np.testing.assert_allclose(stack.mean(axis=1), expected)


def test_aligned_pairs_returns_common_uid():
    """_aligned_pairs (within-seed) must return common_uid as the first"""
    mod = _load_stats_sprint7()
    treat = (np.array([3, 1, 2]), np.array([0.3, 0.1, 0.2]))
    base = (np.array([2, 1, 3, 4]), np.array([0.5, 0.4, 0.6, 0.7]))
    common, t_v, b_v = mod._aligned_pairs(treat, base)
    np.testing.assert_array_equal(common, np.array([1, 2, 3]))
    np.testing.assert_array_equal(t_v, np.array([0.1, 0.2, 0.3]))
    np.testing.assert_array_equal(b_v, np.array([0.4, 0.5, 0.6]))
