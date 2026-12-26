# Hourly Solana Trading Bot (Dec 26)

[![make.fun](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-bb48c7e2.svg)](https://make.fun)
[![rank](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-bb48c7e2/michealrunninghigh-glitch/hourly-solana-dec26/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/u-anhtan7d123-hourly-solana-trading-bb48c7e2/michealrunninghigh-glitch/hourly-solana-dec26/reward.svg)](https://make.fun)

Entry for the [make.fun](https://make.fun) Hourly Solana Trading Bot
Sprint (Dec 26). Deterministic, long-only, Python standard library only;
`main.py` speaks the `agent-fun/bars-replay/v1` protocol directly
(hello / batch / orders), with no vendored code and no network access.

## Strategy

The prize bar is an equal-weight buy-and-hold basket, so the bot starts
as that basket and earns its keep by leaving it well:

- **Starter basket:** on the first tradable bar, buy a 99% near-equal
  basket across all seven symbols (eight orders, past the 8-trade
  guardrail), so a rally from the open is never missed while indicators
  warm up.
- **Gross-exposure ladder** (99% / 60% / 30% / 10%): exposure steps down
  when a broad sell-off is confirmed by index drop plus weak breadth —
  but not on an ordinary pullback while the index sits well above its
  start (profit cushion), which is how bots donate rallies to
  buy-and-hold. It steps back up when the index recovers toward its
  start (false stop: fast rejoin), on momentum-plus-breadth thrusts, or
  after a bounded stay at a low rung with no fresh sell signal, so it
  cannot sit out a whole recovery.
- **Beta-regime rotation:** allocation stays near equal weight, rotated
  by the 24h trend regime toward low-beta names in a downtrend and
  high-beta names in an uptrend (realised beta shrunk to an asset-type
  prior, per-name cap 22%). Rotation happens only on regime changes.
- **Turnover control:** every round trip pays fee + slippage + pool
  impact, so trades happen only on exposure/regime changes with
  hysteresis and cooldowns; a deferred buy leg keeps its exact target
  weights so next-bar signals cannot undo a rotation. A
  volatility trim applies only when the trend is also down.

## Validation

Iterated against the kit's dev window with `grade-local` (three
committed rounds), plus anti-overfit stresses in a local simulator
calibrated to the grader: sign-mirrored (uptrend) window, first/second
halves and 72-bar sub-windows matching the final's length, 2x fees, and
correlated synthetic paths across up / down / flat / crash / chop /
rally regimes. Parameters were chosen on the cross-regime average
margin over buy-and-hold, not on the dev window alone; relative-
momentum tilts were swept and dropped for adding turnover without
margin. Two grader executions reproduce byte for byte.

MIT licensed. Paper trading only; no real funds.
