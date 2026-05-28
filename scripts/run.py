"""Command-line entrypoint.

Usage:
    python -m scripts.run report               # generate plots + metrics
    python -m scripts.run momentum             # run momentum, print metrics
    python -m scripts.run walkforward          # walk-forward eval
    python -m scripts.run real --tickers AAPL,MSFT,GOOGL --start 2018-01-01
"""
from __future__ import annotations

import argparse

import pandas as pd

from quantbt.data import generate_synthetic_prices, load_prices
from quantbt.engine import BacktestConfig, run_backtest
from quantbt.metrics import compute_metrics
from quantbt.momentum import cross_sectional_momentum_weights
from quantbt.walkforward import WalkForwardConfig, walk_forward


def _print_metrics(label: str, returns, equity, turnover):
    m = compute_metrics(returns, equity, turnover)
    print(f"\n=== {label} ===")
    for k, v in m.as_row().items():
        print(f"  {k:14s} {v:>9.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="quantbt CLI")
    parser.add_argument("command", choices=["report", "momentum", "walkforward", "real"])
    parser.add_argument("--tickers", help="Comma-separated tickers for `real` mode")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2024-12-31")
    args = parser.parse_args()

    bt_cfg = BacktestConfig(cost_bps=5, slippage_bps=2)

    if args.command == "report":
        from quantbt.report import main as report_main
        report_main()
    elif args.command == "momentum":
        px = generate_synthetic_prices()
        w = cross_sectional_momentum_weights(px)
        res = run_backtest(px, w, bt_cfg)
        _print_metrics("Momentum L/S (synthetic)", res.returns, res.equity_curve, res.turnover)
    elif args.command == "walkforward":
        px = generate_synthetic_prices()
        folds, stitched = walk_forward(px, cross_sectional_momentum_weights,
                                       WalkForwardConfig(), bt_cfg)
        print("\nWalk-forward folds (head):")
        print(folds.head().to_string(index=False))
        print(f"\nFolds: {len(folds)} | mean OOS Sharpe: {folds['Sharpe'].mean():.3f}")
    elif args.command == "real":
        if not args.tickers:
            raise SystemExit("`real` requires --tickers")
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
        px = load_prices(tickers, args.start, args.end)
        print(f"Loaded {px.shape[0]} days x {px.shape[1]} tickers from yfinance")
        w = cross_sectional_momentum_weights(px)
        res = run_backtest(px, w, bt_cfg)
        _print_metrics(f"Momentum L/S ({len(tickers)} real tickers)",
                       res.returns, res.equity_curve, res.turnover)


if __name__ == "__main__":
    main()
