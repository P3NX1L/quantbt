"""Performance and risk metrics for backtest results.

All metrics use trading-day annualization (252 days/yr). Returns are assumed to
be simple (arithmetic) daily portfolio returns net of costs.

Headline metrics:
    Sharpe        — excess-return / total volatility, annualized
    Sortino       — excess-return / downside volatility, annualized
    Max drawdown  — worst peak-to-trough on the equity curve
    Calmar        — annualized return / |max drawdown|
    CAGR          — compound annual growth rate
    Hit rate      — fraction of periods with positive return
    Win/Loss      — average gain on up days / |average loss| on down days
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Metrics:
    cagr: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    win_loss_ratio: float
    turnover_ann: float

    def as_row(self) -> dict:
        return {
            "CAGR": self.cagr,
            "AnnVol": self.ann_vol,
            "Sharpe": self.sharpe,
            "Sortino": self.sortino,
            "MaxDrawdown": self.max_drawdown,
            "Calmar": self.calmar,
            "HitRate": self.hit_rate,
            "WinLoss": self.win_loss_ratio,
            "TurnoverAnn": self.turnover_ann,
        }


def _drawdown(equity: pd.Series) -> pd.Series:
    """Drawdown series (always <= 0): equity / running max - 1."""
    running_max = equity.cummax()
    return equity / running_max - 1.0


def compute_metrics(
    returns: pd.Series,
    equity: pd.Series,
    turnover: pd.Series | None = None,
    risk_free: float = 0.0,
) -> Metrics:
    """Compute the full metric pack for a backtest result.

    Parameters
    ----------
    returns : daily simple returns of the portfolio, net of costs
    equity  : portfolio equity curve (same index as returns)
    turnover : optional per-day turnover series for turnover annualization
    risk_free : annual risk-free rate (default 0 for simplicity); used in Sharpe
    """
    n = len(returns)
    if n == 0:
        raise ValueError("returns is empty")

    daily_rf = risk_free / TRADING_DAYS
    excess = returns - daily_rf

    # Annualized volatility uses sample std (ddof=1); standard quant convention.
    ann_vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = (
        float(excess.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
        if returns.std(ddof=1) > 0
        else 0.0
    )

    downside = returns[returns < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else 0.0
    sortino = float(excess.mean() * TRADING_DAYS / downside_vol) if downside_vol > 0 else 0.0

    years = n / TRADING_DAYS
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    dd = _drawdown(equity)
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    pos = returns[returns > 0]
    neg = returns[returns < 0]
    hit_rate = float(len(pos) / n) if n > 0 else 0.0
    win_loss = float(pos.mean() / abs(neg.mean())) if len(neg) > 0 and neg.mean() < 0 else 0.0

    turnover_ann = float(turnover.sum() / years) if turnover is not None and years > 0 else 0.0

    return Metrics(
        cagr=cagr,
        ann_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        hit_rate=hit_rate,
        win_loss_ratio=win_loss,
        turnover_ann=turnover_ann,
    )


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Public accessor for the drawdown series — useful for plotting."""
    return _drawdown(equity)
