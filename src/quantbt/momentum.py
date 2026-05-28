"""Cross-sectional momentum strategy.

Classical Jegadeesh-Titman style construction:
  - Each rebalance date, rank the universe by trailing N-month return,
    SKIPPING the most recent month to avoid short-term reversal contamination.
  - Long top quantile, short bottom quantile, dollar-neutral, equal-weighted
    within legs.
  - Hold until the next rebalance.

This is the textbook factor strategy. Anyone in quant has seen it; the value
of implementing it is showing you handle the standard pitfalls correctly:
the skip period, the in-sample look-ahead, the cost sensitivity, and the
quantile (not just top-N) construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MomentumConfig:
    lookback_days: int = 252      # 12-month formation period
    skip_days: int = 21           # skip most recent month (short-term reversal)
    rebalance_days: int = 21      # monthly rebalance
    top_quantile: float = 0.2     # long top 20% by momentum
    bottom_quantile: float = 0.2  # short bottom 20%


def cross_sectional_momentum_weights(
    prices: pd.DataFrame, config: MomentumConfig | None = None
) -> pd.DataFrame:
    """Generate target weights for a cross-sectional momentum strategy.

    Returns a DataFrame of weights (rows=dates, cols=tickers). Weights are zero
    on non-rebalance dates between rebalances (the engine carries them forward
    via shift+fill); on rebalance dates the long leg sums to +0.5 and the short
    leg to -0.5 (dollar-neutral, gross leverage 1.0 before engine rescaling).
    """
    cfg = config or MomentumConfig()
    n = len(prices)

    # Momentum signal: return from t-lookback to t-skip (excludes the most
    # recent skip_days). Using log returns avoids compounding artifacts.
    log_px = np.log(prices)
    momentum = log_px.shift(cfg.skip_days) - log_px.shift(cfg.lookback_days)

    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

    # First rebalance is the first day with enough history
    start_idx = cfg.lookback_days
    rebal_indices = list(range(start_idx, n, cfg.rebalance_days))

    for idx in rebal_indices:
        sig = momentum.iloc[idx]
        valid = sig.dropna().sort_values()
        n_assets = len(valid)
        if n_assets < 2:  # need at least one long and one short
            continue
        # Use COUNT-based quantiles and force long/short to have the same number
        # of names — this guarantees dollar-neutrality even when the universe
        # is small enough that quantile thresholds would give unequal counts.
        k = max(1, int(round(cfg.top_quantile * n_assets)))
        shorts = valid.index[:k]                # lowest momentum
        longs = valid.index[-k:]                # highest momentum

        # Reset row to zero, then set the long/short legs.
        w = pd.Series(0.0, index=prices.columns)
        w[longs] = 0.5 / k
        w[shorts] = -0.5 / k
        weights.iloc[idx] = w.values

    # Forward-fill weights between rebalance dates so positions are held.
    # Pre-warmup rows stay NaN until ffill propagates the first valid row.
    weights = weights.ffill().fillna(0.0)
    return weights


if __name__ == "__main__":
    from .data import generate_synthetic_prices
    from .engine import BacktestConfig, run_backtest
    from .metrics import compute_metrics

    px = generate_synthetic_prices()
    w = cross_sectional_momentum_weights(px)
    res = run_backtest(px, w, BacktestConfig(cost_bps=5, slippage_bps=2))
    m = compute_metrics(res.returns, res.equity_curve, res.turnover)
    print("Cross-sectional momentum on synthetic data:")
    for k, v in m.as_row().items():
        print(f"  {k:14s} {v:>9.4f}")
