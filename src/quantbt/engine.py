"""Vectorized backtesting engine.

Design choices:

1. **No look-ahead bias.** Signals computed at the close of day t are used to set
   positions for day t+1 onward. The engine enforces this by shifting positions
   by one day before computing P&L. Violating this is the single most common
   error in published backtests; a unit test guards it explicitly.

2. **Transaction costs as first-class.** Costs are charged on the *change* in
   position, not on the position level. Both proportional cost (bps of notional
   traded) and a simple slippage model are supported.

3. **Vectorized.** The whole P&L path is computed with pandas/numpy operations,
   no Python-level day loop. Fast enough that walk-forward experiments are cheap.

4. **Long-short capable.** Positions are signed weights in [-1, 1] summing to a
   target gross exposure; the engine handles longs and shorts symmetrically.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""

    initial_capital: float = 1_000_000.0
    cost_bps: float = 5.0       # 5 basis points = 0.05% per unit of turnover
    slippage_bps: float = 2.0   # additional 2 bps slippage on traded notional
    gross_leverage: float = 1.0  # sum(|weights|) target


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    equity_curve: pd.Series       # portfolio value over time
    returns: pd.Series            # daily portfolio returns
    positions: pd.DataFrame       # actual held positions (after shift)
    turnover: pd.Series           # |delta position| summed across assets per day
    costs: pd.Series              # cost drag per day


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a vectorized backtest.

    Parameters
    ----------
    prices : DataFrame [date x ticker]
        Adjusted close prices. Date index must be monotonic.
    target_weights : DataFrame [date x ticker]
        Desired weights as of each date's CLOSE. The engine shifts these by one
        day to avoid look-ahead — i.e. weights produced from close-of-day-t data
        govern returns from day t+1 onward.
    config : BacktestConfig, optional

    Returns
    -------
    BacktestResult
    """
    cfg = config or BacktestConfig()
    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices must be sorted by date")

    # Align weights to price index/columns; missing -> 0 (no position)
    weights = target_weights.reindex(index=prices.index, columns=prices.columns).fillna(0.0)

    # Normalize to target gross leverage where any weight is set
    gross = weights.abs().sum(axis=1).replace(0.0, np.nan)
    scale = (cfg.gross_leverage / gross).fillna(0.0)
    weights = weights.mul(scale, axis=0)

    # CRITICAL: shift weights by 1 day so positions held during day t were
    # decided using information available no later than close of day t-1.
    held = weights.shift(1).fillna(0.0)

    rets = prices.pct_change().fillna(0.0)
    gross_pnl = (held * rets).sum(axis=1)

    # Turnover = sum |Δ weight| across names. Costs charged on turnover.
    delta = held.diff().abs().fillna(held.abs().iloc[0])
    turnover = delta.sum(axis=1)
    cost_rate = (cfg.cost_bps + cfg.slippage_bps) / 10_000.0
    costs = turnover * cost_rate

    net_pnl = gross_pnl - costs
    equity = cfg.initial_capital * (1.0 + net_pnl).cumprod()

    return BacktestResult(
        equity_curve=equity,
        returns=net_pnl,
        positions=held,
        turnover=turnover,
        costs=costs,
    )


if __name__ == "__main__":
    from .data import generate_synthetic_prices

    px = generate_synthetic_prices()
    # Equal-weight long-only as a sanity check
    eq_weights = pd.DataFrame(1.0 / px.shape[1], index=px.index, columns=px.columns)
    out = run_backtest(px, eq_weights)
    print(f"Equal-weight buy-and-hold sanity:")
    print(f"  Final equity: ${out.equity_curve.iloc[-1]:,.0f}")
    print(f"  Total return: {(out.equity_curve.iloc[-1] / 1e6 - 1) * 100:.1f}%")
    print(f"  Mean daily turnover: {out.turnover.mean() * 100:.3f}%")
