# quantbt — Systematic Trading Backtester

A vectorized backtesting framework with two implemented strategies — cross-sectional
momentum and statistical-arbitrage pairs trading — evaluated with walk-forward
out-of-sample analysis, transaction costs, and unit tests guarding the standard
pitfalls (look-ahead bias, dollar-neutrality, leakage).

> **Scope note.** This repository emphasises *methodology*: clean separation of
> signal from execution, leakage-safe evaluation, honest cost modelling, and
> reproducible results. It is not a profitable trading system, and the synthetic
> benchmark numbers below should not be read as evidence that the strategies make
> money — see "Honest results" below.

## What's in the box

- **Vectorized engine** (`engine.py`) — long/short capable, transaction-cost-aware,
  with an explicit one-day position lag that prevents look-ahead bias.
- **Cross-sectional momentum** (`momentum.py`) — Jegadeesh-Titman style, 12-month
  formation with a one-month skip to avoid short-term reversal contamination,
  monthly rebalance, dollar-neutral top/bottom decile long-short.
- **Pairs trading** (`pairs.py`) — Engle-Granger cointegration test on the
  in-sample window, hedge ratio from OLS, z-score entry/exit on the spread, with
  a stop-out threshold. Trades only on out-of-sample windows.
- **Walk-forward evaluation** (`walkforward.py`) — rolling train/test windows
  with all metrics computed on out-of-sample returns.
- **Performance metrics** (`metrics.py`) — Sharpe, Sortino, Calmar, max drawdown,
  CAGR, hit rate, win/loss, annualised turnover.

## Honest results (synthetic data)

Headline numbers from `python -m scripts.run report`, on a 5-year synthetic
panel of 25 assets with a 3-factor correlation structure, 5 bps cost + 2 bps
slippage:

| Strategy            | CAGR    | AnnVol | Sharpe | Sortino | MaxDD   | TurnoverAnn |
|---------------------|:-------:|:------:|:------:|:-------:|:-------:|:-----------:|
| Equal-weight (bench)| 7.6%    | 7.8%   | 0.98   | 1.72    | -8.8%   | 0.20        |
| Momentum L/S        | -0.6%   | 4.0%   | -0.14  | -0.20   | -12.2%  | 5.08        |

The momentum strategy *loses* slightly on synthetic data — and that's the
correct behaviour. The synthetic process has no real momentum factor, so the
strategy is trading on noise and paying the costs. On real equity data with a
genuine momentum factor (e.g. US large caps 2010-2020) the strategy historically
produces a modest positive Sharpe before costs, often eroded by trading costs.
Run `python -m scripts.run real --tickers AAPL,MSFT,...` to see for yourself.

This honesty is the point. Any backtest that produces a stellar Sharpe on
arbitrary data is almost certainly look-ahead-biased.

## Why this is set up the way it is

- **Look-ahead protection enforced by an explicit lag**, tested by
  `test_engine_no_look_ahead_bias` — an oracle weight that perfectly predicts
  same-day returns should *not* be profitable once shifted, and the test fails
  loudly if the lag is removed.
- **Dollar-neutral by construction**, tested by
  `test_momentum_is_dollar_neutral_on_rebalance_dates` — the long and short
  legs have equal numbers of names and equal weights, guarded so the universe
  doesn't accidentally net long or short.
- **Train/test segregation** — pairs are selected on the in-sample window, then
  traded only on out-of-sample dates. Walk-forward evaluation rolls this through
  the timeline so each fold has its own clean train/test split.
- **Transaction costs charged on turnover, not exposure** — a position held
  pays nothing; the bps are levied on `|Δw|` summed across names. Cost
  sensitivity is the first-order question for any factor strategy.

## Quickstart

```bash
git clone https://github.com/P3NX1L/<repo>.git
cd <repo>
pip install -e ".[data,dev]"      # statsmodels + yfinance + dev tools

# Synthetic-data demo (offline, fast)
python -m scripts.run report                # full plots + metrics CSV
python -m scripts.run momentum              # one-line metrics
python -m scripts.run walkforward           # rolling OOS evaluation

# Real-data run (requires network)
python -m scripts.run real --tickers AAPL,MSFT,GOOGL,AMZN,META,NVDA,JPM,BAC \
    --start 2018-01-01 --end 2024-12-31
```

Outputs land in `artifacts/`:

```
artifacts/
  equity_curves.png       strategy vs equal-weight benchmark
  drawdowns.png           underwater plot
  fold_metrics.png        walk-forward OOS Sharpe by fold
  summary_metrics.csv     headline metrics
  walkforward_folds.csv   per-fold metric table
```

### Docker

```bash
docker build -t quantbt .
docker run --rm -v $(pwd)/artifacts:/app/artifacts quantbt
```

## Project layout

```
src/quantbt/
  data.py          # yfinance loader + offline synthetic generator (factor model)
  engine.py        # vectorized backtester with look-ahead protection
  metrics.py       # Sharpe, Sortino, Calmar, drawdown, turnover
  momentum.py      # cross-sectional momentum L/S
  pairs.py         # cointegration-based pairs trading
  walkforward.py   # rolling OOS evaluation
  report.py        # plotting + metric tables
tests/             # look-ahead, dollar-neutrality, skip-period, drawdown
scripts/run.py     # CLI: report | momentum | walkforward | real
Dockerfile
.github/workflows/ci.yml   # lint + test on py3.10–3.12
```

## Testing

```bash
pytest --cov=quantbt
```

Key tests, in priority order:

1. `test_engine_no_look_ahead_bias` — the test every quant backtester needs.
   Oracle weights cannot make money once the engine shifts.
2. `test_momentum_is_dollar_neutral_on_rebalance_dates` — long and short legs
   net to zero on every rebalance date, guarding against drift in a small
   universe.
3. `test_momentum_skip_period_excludes_recent_return` — verifies the skip
   period actually does what it claims, ranking on long-term trend not
   short-term reversal.
4. `test_engine_costs_reduce_returns`, `test_engine_gross_leverage_normalisation`,
   `test_drawdown_is_non_positive`, `test_metrics_zero_volatility_returns_zero_sharpe`,
   `test_synthetic_data_shape_and_continuity`.

## Limitations & next steps

- **No alpha claims.** Synthetic data has no factor to extract; real-data
  results depend heavily on universe, period, and cost assumptions.
- **Static hedge ratio in pairs.** A production implementation would use a
  Kalman filter for time-varying β. The current implementation is sufficient
  to demonstrate the methodology.
- **Equity-only.** No futures, FX, or asset-class spreads. The engine is
  asset-class-agnostic if you provide the price panel.
- **No risk model.** Position sizing is naïve (equal-weight within legs).
  Adding factor-risk constraints (industry-neutral, beta-neutral) is the
  natural next step.

## License

MIT
