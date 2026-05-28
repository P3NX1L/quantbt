"""Walk-forward (rolling out-of-sample) backtest evaluation.

Why this matters: a single in-sample backtest is almost always optimistic
because the strategy's parameters were tuned with full hindsight. Walk-forward
splits the timeline into rolling train/test windows: parameters are chosen on
the training window, then evaluated *only* on the immediately following test
window. The reported metrics aggregate across all test windows.

This module supports two patterns:
  - parameter-free strategies (just run on each test window)
  - parameterised strategies (placeholder for a fit() step before evaluation)

For the momentum and pairs strategies in this repo, the parameters are
fixed by domain convention rather than fitted, so walk-forward acts mainly
as a sanity check on stability across regimes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import compute_metrics


@dataclass
class WalkForwardConfig:
    train_days: int = 252        # length of training window (1 year)
    test_days: int = 63          # length of test window (one quarter)
    step_days: int = 63          # how far to advance the window each fold


def walk_forward(
    prices: pd.DataFrame,
    weight_fn: Callable[[pd.DataFrame], pd.DataFrame],
    config: WalkForwardConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> tuple[pd.DataFrame, BacktestResult]:
    """Run a walk-forward evaluation.

    Parameters
    ----------
    prices    : full price panel.
    weight_fn : function(prices_window) -> weights. Called once per fold on the
                CONCATENATED [train+test] window; the engine's lag-by-one then
                ensures we only trade on test-window dates (the train portion is
                used only to warm up the signal).
    config    : walk-forward window sizes.
    backtest_config : passed through to run_backtest.

    Returns
    -------
    (folds_df, stitched_result)
        folds_df: one row per fold with its OOS metrics.
        stitched_result: the concatenated OOS returns / equity curve.
    """
    cfg = config or WalkForwardConfig()
    bt_cfg = backtest_config or BacktestConfig()
    n = len(prices)

    fold_rows: list[dict] = []
    oos_returns_chunks: list[pd.Series] = []

    start = 0
    fold = 0
    while start + cfg.train_days + cfg.test_days <= n:
        train_end = start + cfg.train_days
        test_end = train_end + cfg.test_days
        window = prices.iloc[start:test_end]

        weights = weight_fn(window)
        result = run_backtest(window, weights, bt_cfg)

        # Slice to the OOS test portion only
        oos_returns = result.returns.iloc[cfg.train_days:]
        if oos_returns.std() == 0:
            start += cfg.step_days
            continue
        oos_equity = (1.0 + oos_returns).cumprod() * bt_cfg.initial_capital
        oos_turnover = result.turnover.iloc[cfg.train_days:]

        m = compute_metrics(oos_returns, oos_equity, oos_turnover)
        row = {"fold": fold, "train_start": prices.index[start].date(),
               "test_start": prices.index[train_end].date(),
               "test_end": prices.index[test_end - 1].date(),
               **m.as_row()}
        fold_rows.append(row)
        oos_returns_chunks.append(oos_returns)

        fold += 1
        start += cfg.step_days

    if not oos_returns_chunks:
        raise RuntimeError("Not enough data for any walk-forward fold")

    stitched_returns = pd.concat(oos_returns_chunks)
    stitched_equity = (1.0 + stitched_returns).cumprod() * bt_cfg.initial_capital
    stitched_result = BacktestResult(
        equity_curve=stitched_equity,
        returns=stitched_returns,
        positions=pd.DataFrame(),  # not meaningful when stitched
        turnover=pd.Series(dtype=float),
        costs=pd.Series(dtype=float),
    )
    return pd.DataFrame(fold_rows), stitched_result
