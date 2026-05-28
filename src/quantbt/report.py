"""Generate evaluation plots for the strategies.

Writes to ./artifacts/:
  - equity_curves.png       : strategy vs equal-weight benchmark
  - drawdowns.png           : underwater plot
  - fold_metrics.png        : walk-forward Sharpe by fold

Run: python -m quantbt.report
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .data import generate_synthetic_prices  # noqa: E402
from .engine import BacktestConfig, run_backtest  # noqa: E402
from .metrics import compute_metrics, drawdown_series  # noqa: E402
from .momentum import cross_sectional_momentum_weights  # noqa: E402
from .walkforward import WalkForwardConfig, walk_forward  # noqa: E402


def main(out_dir: str | Path = "artifacts") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prices = generate_synthetic_prices()
    bt_cfg = BacktestConfig(cost_bps=5, slippage_bps=2)

    # --- Strategy: cross-sectional momentum ---
    mom_w = cross_sectional_momentum_weights(prices)
    mom_res = run_backtest(prices, mom_w, bt_cfg)
    mom_m = compute_metrics(mom_res.returns, mom_res.equity_curve, mom_res.turnover)

    # --- Benchmark: equal-weight long-only ---
    eq_w = pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
    eq_res = run_backtest(prices, eq_w, bt_cfg)
    eq_m = compute_metrics(eq_res.returns, eq_res.equity_curve, eq_res.turnover)

    # --- Equity curves ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    (mom_res.equity_curve / mom_res.equity_curve.iloc[0]).plot(ax=ax, label="Momentum L/S")
    (eq_res.equity_curve / eq_res.equity_curve.iloc[0]).plot(ax=ax, label="Equal-weight benchmark")
    ax.set_title("Equity curves (normalised to 1.0)")
    ax.set_ylabel("Equity (relative)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png", dpi=120)
    plt.close(fig)

    # --- Drawdowns ---
    fig, ax = plt.subplots(figsize=(8, 3.5))
    drawdown_series(mom_res.equity_curve).plot(ax=ax, label="Momentum L/S")
    drawdown_series(eq_res.equity_curve).plot(ax=ax, label="Equal-weight")
    ax.set_title("Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "drawdowns.png", dpi=120)
    plt.close(fig)

    # --- Walk-forward for the momentum strategy ---
    folds, _ = walk_forward(prices, cross_sectional_momentum_weights,
                            WalkForwardConfig(), bt_cfg)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(folds["fold"], folds["Sharpe"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Walk-forward OOS Sharpe by fold (Momentum L/S)")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Sharpe")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fold_metrics.png", dpi=120)
    plt.close(fig)

    # --- Headline metrics CSV ---
    summary = pd.DataFrame([{"Strategy": "Momentum L/S", **mom_m.as_row()},
                            {"Strategy": "Equal-weight", **eq_m.as_row()}])
    summary.to_csv(out / "summary_metrics.csv", index=False)
    folds.to_csv(out / "walkforward_folds.csv", index=False)

    print("Wrote:", *sorted(p.name for p in out.iterdir()), sep="\n  ")


if __name__ == "__main__":
    main()
