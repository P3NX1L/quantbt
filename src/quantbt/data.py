"""Price data loading.

Primary path: pull adjusted closes from Yahoo Finance via yfinance. This requires
network access. Fallback path: a synthetic generator that produces a panel of
returns with realistic cross-sectional correlation structure, so the backtester
and its tests are reproducible offline.

Public entrypoints:
    load_prices(tickers, start, end)            -> wide DataFrame [date x ticker]
    generate_synthetic_prices(...)              -> same shape, offline
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_UNIVERSE = [
    # Tech
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS",
    # Healthcare
    "JNJ", "PFE", "UNH", "MRK", "ABT",
    # Consumer
    "WMT", "PG", "KO", "PEP", "MCD", "NKE",
    # Industrials / energy
    "BA", "CAT", "GE", "XOM", "CVX",
]


def load_prices(
    tickers: list[str], start: str, end: str
) -> pd.DataFrame:
    """Pull adjusted-close prices for `tickers` from yfinance.

    Returns a wide DataFrame indexed by date with one column per ticker. Tickers
    that yfinance fails to return are silently dropped (logged via print).
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is required for load_prices(). Install with `pip install yfinance`, "
            "or use generate_synthetic_prices() for offline testing."
        ) from exc

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    prices = prices.dropna(how="all")
    missing = set(tickers) - set(prices.columns)
    if missing:
        print(f"[load_prices] dropped (no data): {sorted(missing)}")
    return prices.sort_index()


@dataclass
class SyntheticConfig:
    """Configuration for synthetic price generation."""

    n_assets: int = 25
    n_days: int = 252 * 5  # 5 years of trading days
    seed: int = 42
    mean_annual_return: float = 0.08
    annual_vol: float = 0.20
    n_factors: int = 3  # latent factors driving cross-sectional correlation
    market_factor_loading: float = 0.55


def generate_synthetic_prices(config: SyntheticConfig | None = None) -> pd.DataFrame:
    """Generate a synthetic price panel with realistic correlation structure.

    Uses a low-rank factor model: each asset's daily return is a loading-weighted
    sum of a few latent factors plus idiosyncratic noise. This reproduces the key
    statistical features that make cross-sectional strategies non-trivial — namely
    that assets move together but not identically.
    """
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)

    daily_drift = cfg.mean_annual_return / 252
    daily_vol = cfg.annual_vol / np.sqrt(252)

    # Factor returns (market + a few style factors)
    factor_returns = rng.normal(0.0, daily_vol * 0.7, size=(cfg.n_days, cfg.n_factors))
    factor_returns[:, 0] += daily_drift  # market factor carries the drift

    # Asset loadings on each factor: market loading concentrated near a mean,
    # other-factor loadings more dispersed.
    loadings = np.zeros((cfg.n_assets, cfg.n_factors))
    loadings[:, 0] = rng.normal(cfg.market_factor_loading, 0.15, size=cfg.n_assets)
    for k in range(1, cfg.n_factors):
        loadings[:, k] = rng.normal(0.0, 0.25, size=cfg.n_assets)

    # Asset returns = loadings @ factors + idiosyncratic noise
    common = factor_returns @ loadings.T
    idio = rng.normal(0.0, daily_vol * 0.6, size=(cfg.n_days, cfg.n_assets))
    returns = common + idio

    # Build a business-day calendar ending today
    end = pd.Timestamp("2025-12-31")
    dates = pd.bdate_range(end=end, periods=cfg.n_days)
    tickers = [f"SYN{i:02d}" for i in range(cfg.n_assets)]

    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple (arithmetic) daily returns. Drops the first row (NaN)."""
    return prices.pct_change().dropna(how="all")


if __name__ == "__main__":
    panel = generate_synthetic_prices()
    print(panel.tail())
    print("\nshape:", panel.shape, "| ann vol of avg asset:",
          round(daily_returns(panel).mean(axis=1).std() * np.sqrt(252), 3))
