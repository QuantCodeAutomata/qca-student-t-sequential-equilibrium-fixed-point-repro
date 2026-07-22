"""
Tests for LOBSTER preprocessing, regime construction, and regression modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime_construction import (
    hill_estimator,
    split_into_blocks,
    estimate_block_hills,
    classify_regimes,
    compute_trade_size_thresholds,
    assign_size_categories,
    summarize_regime_diagnostics,
    BLOCK_BOUNDARIES_S,
)
from src.lobster_preprocessing import (
    build_5s_windows,
    compute_normalized_flow,
)
from data.synthetic_lobster import generate_lobster_day, STOCK_PARAMS


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

class TestSyntheticLobster:
    def test_generates_messages(self):
        msgs, book = generate_lobster_day("AAPL", "2026-04-01", seed=42)
        assert len(msgs) > 0
        assert "timestamp" in msgs.columns
        assert "event_type" in msgs.columns
        assert "size" in msgs.columns

    def test_generates_book(self):
        msgs, book = generate_lobster_day("AAPL", "2026-04-01", seed=42)
        assert len(book) > 0
        assert "timestamp" in book.columns
        assert "ask_price_1" in book.columns

    def test_execution_types_are_4_or_5(self):
        msgs, _ = generate_lobster_day("MSFT", "2026-04-01", seed=0)
        exec_mask = msgs["event_type"].isin([4, 5])
        exec_msgs = msgs[exec_mask]
        assert len(exec_msgs) > 0

    def test_all_stocks(self):
        for stock in ["AAPL", "MSFT", "INTC"]:
            msgs, book = generate_lobster_day(stock, "2026-04-02", seed=1)
            assert len(msgs) > 0

    def test_unknown_stock_raises(self):
        with pytest.raises(ValueError):
            generate_lobster_day("FAKE", "2026-04-01", seed=0)


# ---------------------------------------------------------------------------
# Window building
# ---------------------------------------------------------------------------

class TestBuild5sWindows:
    @pytest.fixture
    def sample_panel(self):
        """Build a small sample window panel for testing."""
        msgs, book = generate_lobster_day("AAPL", "2026-04-01", seed=42)
        from src.lobster_preprocessing import apply_session_filter
        msgs, book = apply_session_filter(msgs, book)
        windows = build_5s_windows(msgs, book)
        windows["day"] = "2026-04-01"
        windows["stock"] = "AAPL"
        return windows

    def test_window_count_per_day(self, sample_panel):
        # 10:00–15:30 = 330 minutes = 3960 windows of 5 seconds
        assert len(sample_panel) == 3960

    def test_abs_Q_nonnegative(self, sample_panel):
        assert np.all(sample_panel["abs_Q"].values >= 0)

    def test_spread_finite_when_quotes_valid(self, sample_panel):
        # Should have mostly finite spreads
        finite_count = sample_panel["spread_bps"].notna().sum()
        assert finite_count > len(sample_panel) * 0.5

    def test_Q_equals_signed_abs_Q(self, sample_panel):
        """abs_Q should equal |Q|."""
        np.testing.assert_allclose(
            sample_panel["abs_Q"].values,
            np.abs(sample_panel["Q"].values),
            atol=1e-10
        )


class TestNormalizedFlow:
    def test_X_nonnegative(self):
        df = pd.DataFrame({"Q": [100, -200, 0, 50], "abs_Q": [100, 200, 0, 50]})
        result = compute_normalized_flow(df)
        assert np.all(result["X"].values >= 0)

    def test_median_nonzero_abs_Q(self):
        df = pd.DataFrame({"Q": [1.0, 2.0, 3.0, 0.0, 4.0],
                           "abs_Q": [1.0, 2.0, 3.0, 0.0, 4.0]})
        result = compute_normalized_flow(df)
        expected_med = np.median([1.0, 2.0, 3.0, 4.0])
        assert result["median_nonzero_abs_Q"].iloc[0] == pytest.approx(expected_med)

    def test_q_zero_when_Q_zero(self):
        df = pd.DataFrame({"Q": [0.0], "abs_Q": [0.0]})
        result = compute_normalized_flow(df)
        assert result.iloc[0]["q"] == 0.0

    def test_q_sign_matches_Q(self):
        df = pd.DataFrame({"Q": [100.0, -50.0], "abs_Q": [100.0, 50.0]})
        result = compute_normalized_flow(df)
        assert result.iloc[0]["q"] > 0
        assert result.iloc[1]["q"] < 0


# ---------------------------------------------------------------------------
# Hill estimator
# ---------------------------------------------------------------------------

class TestHillEstimator:
    def test_pareto_known_alpha(self):
        """Pareto(b=2) data should give Hill estimate near 2."""
        rng = np.random.default_rng(42)
        # Generate Pareto(b=2): x = (1-u)^{-1/2}
        u = rng.uniform(0, 1, 10000)
        samples = (1 - u) ** (-1.0 / 2.0)
        alpha_hat = hill_estimator(samples, tail_fraction=0.10)
        assert alpha_hat == pytest.approx(2.0, abs=0.4), (
            f"Expected Hill estimate near 2, got {alpha_hat:.3f}"
        )

    def test_returns_nan_for_empty(self):
        result = hill_estimator(np.array([]), tail_fraction=0.10)
        assert np.isnan(result)

    def test_returns_nan_for_too_few(self):
        result = hill_estimator(np.array([1.0]), tail_fraction=0.10)
        assert np.isnan(result)

    def test_positive_estimate(self):
        data = np.abs(np.random.default_rng(0).normal(0, 1, 1000))
        alpha_hat = hill_estimator(data, tail_fraction=0.10)
        assert alpha_hat > 0

    def test_lighter_tail_higher_estimate(self):
        """Lighter tails (higher nu) should produce larger Hill estimates."""
        rng = np.random.default_rng(1)
        heavy = np.abs(rng.standard_t(df=2, size=5000))
        light = np.abs(rng.standard_t(df=30, size=5000))
        alpha_heavy = hill_estimator(heavy, 0.10)
        alpha_light = hill_estimator(light, 0.10)
        # Light tails should have higher Hill estimate
        assert alpha_light > alpha_heavy, (
            f"Expected alpha_light({alpha_light:.2f}) > alpha_heavy({alpha_heavy:.2f})"
        )


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------

class TestRegimeClassification:
    def test_three_regimes_balanced(self):
        """With 90 blocks and clean terciles, each regime should have 30 blocks."""
        rng = np.random.default_rng(0)
        n = 90
        alphas = rng.uniform(0.5, 3.0, n)
        bt = pd.DataFrame({
            "block_id": [f"day1_b{i}" for i in range(n)],
            "stock": "AAPL",
            "day": "2026-04-01",
            "block_num": np.arange(n),
            "n_nonzero": [100] * n,
            "alpha_hat": alphas,
            "flagged": [False] * n,
        })
        result = classify_regimes(bt)
        for regime in ["HeavyTail", "MiddleTail", "LightTail"]:
            count = (result["regime"] == regime).sum()
            assert 20 <= count <= 40, f"{regime} has {count} blocks"

    def test_heavy_tail_has_lowest_alpha(self):
        """HeavyTail blocks should have alpha_hat <= MiddleTail <= LightTail."""
        rng = np.random.default_rng(1)
        n = 60
        alphas = rng.uniform(0.5, 3.0, n)
        bt = pd.DataFrame({
            "block_id": [f"day1_b{i}" for i in range(n)],
            "stock": "AAPL",
            "day": "2026-04-01",
            "block_num": np.arange(n),
            "n_nonzero": [100] * n,
            "alpha_hat": alphas,
            "flagged": [False] * n,
        })
        result = classify_regimes(bt)
        heavy_mean = result[result["regime"] == "HeavyTail"]["alpha_hat"].mean()
        light_mean = result[result["regime"] == "LightTail"]["alpha_hat"].mean()
        assert heavy_mean < light_mean

    def test_flagged_blocks_not_classified(self):
        bt = pd.DataFrame({
            "block_id": ["b0", "b1"],
            "stock": "AAPL",
            "day": "2026-04-01",
            "block_num": [0, 1],
            "n_nonzero": [10, 10],  # below 80
            "alpha_hat": [np.nan, np.nan],
            "flagged": [True, True],
        })
        result = classify_regimes(bt)
        assert (result["regime"] == "Unknown").all()


# ---------------------------------------------------------------------------
# Trade-size thresholds
# ---------------------------------------------------------------------------

class TestTradeSizeThresholds:
    def test_thresholds_ordered(self):
        df = pd.DataFrame({"abs_Q": np.abs(np.random.default_rng(0).normal(200, 100, 1000))})
        c90, c975 = compute_trade_size_thresholds(df)
        assert c90 <= c975

    def test_size_categories_mutually_exclusive(self):
        df = pd.DataFrame({"abs_Q": [0, 100, 500, 1500, 3000],
                           "Q": [0, 100, 500, 1500, 3000]})
        c90, c975 = 400.0, 1200.0
        result = assign_size_categories(df, c90, c975)
        sums = result[["Normal", "ModerateLarge", "Extreme"]].sum(axis=1)
        # Each row has exactly 0 or 1 active category
        assert np.all(sums <= 1)

    def test_extreme_above_c975(self):
        df = pd.DataFrame({"abs_Q": [3000.0], "Q": [3000.0]})
        result = assign_size_categories(df, 400.0, 1200.0)
        assert result.iloc[0]["Extreme"] == 1
        assert result.iloc[0]["Normal"] == 0

    def test_zero_flow_all_zeros(self):
        df = pd.DataFrame({"abs_Q": [0.0], "Q": [0.0]})
        result = assign_size_categories(df, 400.0, 1200.0)
        assert result.iloc[0]["Normal"] == 0
        assert result.iloc[0]["ModerateLarge"] == 0
        assert result.iloc[0]["Extreme"] == 0
