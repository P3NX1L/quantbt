"""Unit tests for the quantbt backtester.

The most important tests are the look-ahead and leakage checks — these are the
mistakes that quietly inflate published backtests. We test them explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantbt.data import SyntheticConfig, generate_synthetic_prices
from quantbt.engine import BacktestConfig, run_backtest
from quantbt.metrics import compute_metrics, drawdown_series
from quantbt.momentum import MomentumConfig, cross_sectional_momentum_weights


def test_synthetic_data_shape_and_continuity():
    px = generate_synthetic_prices(SyntheticConfig(n_assets=10, n_days=500, seed=1))
    assert px.shape == (500, 10)
    assert px.index.is_monotonic_increasing
    assert not px.isna().any().any()


def test_engine_no_look_ahead_bias():
    """The CRITICAL test: weights at time t should govern returns from t+1 onward.

    Build a setup where today's weight 'predicts' today's return perfectly.
    Without the shift the backtest would print money; with the shift it should
    earn nothing (the weight is decided on the same day's return that already
    happened — the engine must lag it).
    """
    rng = np.random.default_rng(0)
    n = 200
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = pd.DataFrame(rng.normal(0, 0.01, size=(n, 2)), index=dates, columns=["A", "B"])
    px = (1.0 + rets).cumprod() * 100.0

    # Oracle weights: long the asset that's UP today, short the one that's DOWN.
    # If the engine didn't shift, this would be a free lunch.
    oracle = pd.DataFrame(np.sign(rets.values), index=px.index, columns=px.columns)

    result = run_backtest(px, oracle, BacktestConfig(cost_bps=0, slippage_bps=0))
    # With proper lagging, the Sharpe should be close to zero (no real edge);
    # without lagging, it would be enormous.
    sharpe = result.returns.mean() / result.returns.std() * np.sqrt(252)
    assert abs(sharpe) < 2.0, f"Possible look-ahead bias: Sharpe={sharpe:.2f}"


def test_engine_costs_reduce_returns():
    px = generate_synthetic_prices(SyntheticConfig(n_assets=10, seed=2))
    eq = pd.DataFrame(0.1, index=px.index, columns=px.columns)
    r_zero = run_backtest(px, eq, BacktestConfig(cost_bps=0, slippage_bps=0))
    r_high = run_backtest(px, eq, BacktestConfig(cost_bps=50, slippage_bps=20))
    assert r_high.equity_curve.iloc[-1] < r_zero.equity_curve.iloc[-1]


def test_engine_gross_leverage_normalisation():
    px = generate_synthetic_prices(SyntheticConfig(n_assets=5, seed=3))
    raw_weights = pd.DataFrame(2.0, index=px.index, columns=px.columns)  # |w|=10 per row
    result = run_backtest(px, raw_weights, BacktestConfig(gross_leverage=1.0))
    # After normalisation, held position abs-sum should be at the target leverage
    held_gross = result.positions.abs().sum(axis=1)
    nonzero = held_gross[held_gross > 0]
    assert np.allclose(nonzero, 1.0, atol=1e-9)


def test_metrics_zero_volatility_returns_zero_sharpe():
    flat = pd.Series([0.0] * 100, index=pd.bdate_range("2020-01-01", periods=100))
    equity = pd.Series(1e6, index=flat.index)
    m = compute_metrics(flat, equity)
    assert m.sharpe == 0.0
    assert m.ann_vol == 0.0


def test_drawdown_is_non_positive():
    rng = np.random.default_rng(4)
    rets = pd.Series(rng.normal(0.0005, 0.01, size=500),
                     index=pd.bdate_range("2020-01-01", periods=500))
    equity = (1.0 + rets).cumprod() * 1e6
    dd = drawdown_series(equity)
    assert (dd <= 1e-12).all()  # tiny float tolerance


def test_momentum_is_dollar_neutral_on_rebalance_dates():
    px = generate_synthetic_prices(SyntheticConfig(n_assets=20, n_days=500, seed=5))
    w = cross_sectional_momentum_weights(px, MomentumConfig(rebalance_days=21))
    # After ffill, every row that has any weight should be dollar-neutral
    nonzero_rows = w[w.abs().sum(axis=1) > 1e-9]
    sums = nonzero_rows.sum(axis=1)
    assert (sums.abs() < 1e-9).all(), f"Not dollar-neutral. Max |sum|={sums.abs().max()}"


def test_momentum_skip_period_excludes_recent_return():
    """The skip period should ignore the most recent N days when ranking.

    Construct two assets with the OPPOSITE story over the lookback vs the
    skip period:
      - A trends UP over the lookback, then crashes in the last skip_days.
      - B trends DOWN over the lookback, then spikes in the last skip_days.
    Without skip, the recent reversal would dominate; WITH skip, ranking
    should reflect the longer-term trend (A > B).
    """
    n = 400
    dates = pd.bdate_range("2020-01-01", periods=n)
    skip = 21
    # A: positive trend for n-skip days, sharp negative tail
    a_rets = np.concatenate([np.full(n - skip, 0.002), np.full(skip, -0.03)])
    # B: negative trend for n-skip days, sharp positive tail
    b_rets = np.concatenate([np.full(n - skip, -0.002), np.full(skip, 0.03)])
    px = pd.DataFrame({
        "A": (1.0 + a_rets).cumprod() * 100,
        "B": (1.0 + b_rets).cumprod() * 100,
    }, index=dates)
    w = cross_sectional_momentum_weights(
        px, MomentumConfig(lookback_days=252, skip_days=skip, rebalance_days=10,
                           top_quantile=0.5, bottom_quantile=0.5)
    )
    # On the last rebalance, A should be long (it was the long-term winner
    # before the recent tail) and B should be short.
    final_w = w.iloc[-1]
    assert final_w["A"] > 0, f"A should be long; got weight {final_w['A']}"
    assert final_w["B"] < 0, f"B should be short; got weight {final_w['B']}"
