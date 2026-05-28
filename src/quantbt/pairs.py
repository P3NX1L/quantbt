"""Statistical-arbitrage pairs trading via cointegration.

Method:
  1. **Pair selection.** Over an in-sample window, run an Engle-Granger
     cointegration test on every candidate pair. Keep pairs whose ADF p-value
     on the spread residual is below a threshold (e.g. 0.05).
  2. **Hedge ratio.** OLS regression of one leg on the other on the in-sample
     window gives the hedge ratio beta. The spread is logP_a - beta * logP_b.
  3. **Trading rule.** On the out-of-sample window, compute a rolling z-score
     of the spread. Enter long-spread when z < -entry, short-spread when
     z > +entry. Exit when |z| < exit_thr. Stop out at |z| > stop.
  4. **Portfolio construction.** Equal-weight across active pairs.

Why this signal matters: cointegration is the canonical example of a
non-trivial time-series relationship in finance. Doing it correctly (test on
in-sample, trade on out-of-sample) demonstrates understanding of statistical
inference vs. mining.

Note: this implementation prioritises clarity over speed; for the synthetic
data and small universes used here it's fast enough. A production version
would use a proper Johansen test for multi-leg portfolios and a Kalman
filter for time-varying hedge ratios.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


def _ols_slope(y: pd.Series, x: pd.Series) -> float:
    """Closed-form OLS slope (no intercept) of y on x."""
    xv = x.values
    yv = y.values
    return float((xv * yv).sum() / (xv * xv).sum())


def _adf_pvalue(series: pd.Series) -> float:
    """Augmented Dickey-Fuller p-value via statsmodels.

    Imported lazily so the module loads in environments where statsmodels isn't
    installed (e.g. for static analysis or running the data/engine modules
    standalone). statsmodels is required to actually trade pairs.
    """
    from statsmodels.tsa.stattools import adfuller

    return float(adfuller(series, autolag="AIC")[1])


@dataclass
class PairsConfig:
    in_sample_days: int = 252       # window for cointegration testing
    coint_pvalue: float = 0.05      # ADF p-value threshold
    z_window: int = 60              # rolling window for z-score
    entry_z: float = 2.0            # entry threshold (|z|)
    exit_z: float = 0.5             # exit threshold (|z|)
    stop_z: float = 4.0             # stop-out threshold
    max_pairs: int = 5              # cap number of pairs traded


def find_cointegrated_pairs(
    prices: pd.DataFrame, p_value_threshold: float = 0.05
) -> list[tuple[str, str, float, float]]:
    """Test all pairs for cointegration on the given price window.

    Returns a list of (ticker_a, ticker_b, p_value, hedge_ratio) for pairs that
    pass the threshold, sorted by p-value ascending (strongest signal first).
    """
    log_px = np.log(prices.dropna(axis=1, how="any"))
    cols = log_px.columns.tolist()
    results = []
    for a, b in combinations(cols, 2):
        try:
            beta = _ols_slope(log_px[a], log_px[b])
            spread = log_px[a] - beta * log_px[b]
            adf_p = _adf_pvalue(spread)
            if adf_p < p_value_threshold:
                results.append((a, b, float(adf_p), float(beta)))
        except Exception:
            continue
    results.sort(key=lambda r: r[2])
    return results


def pairs_strategy_weights(
    prices: pd.DataFrame, config: PairsConfig | None = None
) -> pd.DataFrame:
    """Generate target weights for a pairs-trading strategy.

    Selects pairs on the first `in_sample_days` then trades them on the
    remainder of the data. Each active pair contributes equally to portfolio
    weight; per-pair, the long leg gets +w and the short leg -beta * w where
    beta is the in-sample hedge ratio.
    """
    cfg = config or PairsConfig()
    log_px = np.log(prices)
    in_sample = prices.iloc[: cfg.in_sample_days]
    pairs = find_cointegrated_pairs(in_sample, cfg.coint_pvalue)[: cfg.max_pairs]

    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    if not pairs:
        return weights

    per_pair_w = 1.0 / len(pairs)

    for a, b, _pval, beta in pairs:
        spread = log_px[a] - beta * log_px[b]
        z = (spread - spread.rolling(cfg.z_window).mean()) / spread.rolling(cfg.z_window).std()

        # Generate positions per pair: +1 = long spread (long a, short beta*b),
        # -1 = short spread. We use a simple state machine on the z-series.
        pair_pos = np.zeros(len(z))
        state = 0  # -1, 0, +1
        zv = z.values
        for i in range(cfg.in_sample_days, len(z)):
            zi = zv[i]
            if np.isnan(zi):
                pair_pos[i] = state
                continue
            if state == 0:
                if zi < -cfg.entry_z:
                    state = 1
                elif zi > cfg.entry_z:
                    state = -1
            elif state == 1 and (zi >= -cfg.exit_z or zi < -cfg.stop_z):
                state = 0
            elif state == -1 and (zi <= cfg.exit_z or zi > cfg.stop_z):
                state = 0
            pair_pos[i] = state

        pos_series = pd.Series(pair_pos, index=prices.index)
        weights[a] = weights[a] + pos_series * per_pair_w
        weights[b] = weights[b] - pos_series * beta * per_pair_w

    return weights


if __name__ == "__main__":
    from .data import generate_synthetic_prices
    from .engine import BacktestConfig, run_backtest
    from .metrics import compute_metrics

    px = generate_synthetic_prices()
    w = pairs_strategy_weights(px)
    res = run_backtest(px, w, BacktestConfig(cost_bps=5, slippage_bps=2))
    m = compute_metrics(res.returns, res.equity_curve, res.turnover)
    print("Pairs trading on synthetic data:")
    for k, v in m.as_row().items():
        print(f"  {k:14s} {v:>9.4f}")
