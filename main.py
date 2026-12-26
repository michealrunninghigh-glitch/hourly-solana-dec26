#!/usr/bin/env python3
"""Hourly Solana basket bot (agent-fun/bars-replay/v1), stdlib only, deterministic.

Idea: the prize bar is an equal-weight buy-and-hold basket, so the bot starts
as that basket (near fully invested, so a rally from the open is not missed)
and only earns its keep by *leaving* it well: gross exposure steps down when
a broad sell-off is confirmed by index drop + weak breadth (but not on an
ordinary pullback while the index sits well above its start), and steps back
up when the index recovers toward its start or momentum + breadth confirm.
Allocation stays near equal weight, rotated by trend regime toward low-beta
names in a downtrend and high-beta names in an uptrend.  Every round trip
pays fee + slippage + pool impact, so trades happen only on exposure or
regime changes (with hysteresis and cooldowns), never on signal wiggles.
"""
import json
import math
import sys

LEVELS = [0.10, 0.30, 0.60, 0.99]   # gross-exposure ladder, low -> high
START_LEVEL = 3
SLIP_CAP_BPS = 10_000                # execution certainty; modelled cost is fixed
# Prior betas vs the basket by asset type (large-cap / LST near 1, memecoins
# above, WETH below); blended with realised beta as history accumulates.
BETA_PRIOR = {"WETH": 0.75, "SOL": 1.0, "JITOSOL": 1.0, "WIF": 1.25,
              "POPCAT": 1.35, "FARTCOIN": 1.35, "RAY": 1.30}
BETA_TILT_DOWN = 0.5                 # beta rotation strength, downtrend
BETA_TILT_UP = 1.6                   # ... and uptrend (only top places pay,
                                     # so upside variance is worth buying)
REGIME_ENTER = 0.04                  # 24h return that declares a trend
STAY_BARS = 14                       # low-rung stay before stepping back up


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.max_weight = hello["caps"]["max_weight_bps"] / 10_000.0
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}   # float closes, per batch
        self.base = {}                                # first close per symbol
        self.index_hist = []                          # equal-weight index level
        self.level = START_LEVEL
        self.last_change = -10_000
        self.regime = 0              # -1 downtrend, 0 neutral, +1 uptrend
        self.last_alloc = -10_000
        self.pending_gross = None    # buy leg deferred behind a sell leg
        self.started = False
        self.peak_equity = None
        self.seq = -1

    # ---------- market state helpers ----------
    def _record(self, state):
        for s in self.symbols:
            bar = state["latest"].get(s)
            if bar is None:
                self.closes[s].append(self.closes[s][-1] if self.closes[s] else None)
            else:
                c = float(int(bar["c"]))
                self.closes[s].append(c)
                self.base.setdefault(s, c)
        vals = [self.closes[s][-1] / self.base[s]
                for s in self.symbols if self.closes[s][-1] and s in self.base]
        self.index_hist.append(sum(vals) / len(vals) if vals else 1.0)

    def _ret(self, bars):
        h = self.index_hist
        if len(h) <= bars or h[-1 - bars] <= 0:
            return None
        return h[-1] / h[-1 - bars] - 1.0

    def _breadth(self, bars):
        up = seen = 0
        for s in self.symbols:
            c = self.closes[s]
            if len(c) > bars and c[-1] and c[-1 - bars]:
                seen += 1
                if c[-1] > c[-1 - bars]:
                    up += 1
        return up, seen

    def _vol(self, bars=24):
        h = self.index_hist[-(bars + 1):]
        if len(h) < 8:
            return 0.0
        rs = [math.log(h[i] / h[i - 1]) for i in range(1, len(h)) if h[i] > 0 and h[i - 1] > 0]
        if len(rs) < 7:
            return 0.0
        m = sum(rs) / len(rs)
        return math.sqrt(sum((r - m) ** 2 for r in rs) / len(rs))

    def _beta(self, symbol):
        """Realised beta vs the index (last <=72 bars), shrunk to the prior."""
        prior = BETA_PRIOR.get(symbol, 1.0)
        c, h = self.closes[symbol], self.index_hist
        n = min(len(c), len(h), 73)
        if n < 21:
            return prior
        xs, ys = [], []
        for i in range(len(h) - n + 1, len(h)):
            if c[i] and c[i - 1] and h[i] > 0 and h[i - 1] > 0:
                xs.append(math.log(h[i] / h[i - 1]))
                ys.append(math.log(c[i] / c[i - 1]))
        if len(xs) < 20:
            return prior
        mx = sum(xs) / len(xs)
        var = sum((x - mx) ** 2 for x in xs)
        if var <= 0:
            return prior
        my = sum(ys) / len(ys)
        beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
        beta = max(0.3, min(2.0, beta))
        w = len(xs) / (len(xs) + 36.0)       # prior keeps real weight
        return w * beta + (1.0 - w) * prior

    def _update_regime(self):
        """Trend regime with wide hysteresis, from the 24h index return.

        24h only: a 12h fallback flips on the first noisy half-day and the
        rotation it triggers is undone before it can pay for itself.
        """
        r = self._ret(24)
        if r is None:
            return False
        old = self.regime
        if self.regime == 0:
            if r <= -REGIME_ENTER:
                self.regime = -1
            elif r >= REGIME_ENTER:
                self.regime = 1
        elif self.regime == -1:
            if r >= REGIME_ENTER:
                self.regime = 1
            elif r >= -0.01:
                self.regime = 0
        else:
            if r <= -REGIME_ENTER:
                self.regime = -1
            elif r <= 0.01:
                self.regime = 0
        return self.regime != old

    # ---------- target weights ----------
    def _weights(self, gross):
        """Near-equal weights, rotated by regime beta.

        Staying near fully invested matches buy-and-hold's gross; the edge
        is *which* names carry it: low-beta names in a downtrend (they fall
        less), high-beta names in an uptrend (they rise more).  Rotation
        happens only on regime/gross changes, so its cost stays small.
        """
        raw = {}
        tilt_k = BETA_TILT_UP if self.regime > 0 else BETA_TILT_DOWN
        for s in self.symbols:
            # No relative-momentum tilt: swept in simulation, it added
            # turnover without margin in either direction.
            raw[s] = math.exp(tilt_k * self.regime * (self._beta(s) - 1.0))
        total = sum(raw.values()) or 1.0
        cap = min(0.22, self.max_weight * 0.92)
        w = {s: gross * raw[s] / total for s in self.symbols}
        # water-fill the per-name cap back into the uncapped names
        for _ in range(len(self.symbols)):
            over = sum(max(0.0, w[s] - cap) for s in self.symbols)
            if over <= 1e-12:
                break
            room = [s for s in self.symbols if w[s] < cap]
            if not room:
                break
            for s in self.symbols:
                w[s] = min(w[s], cap)
            add = over / len(room)
            for s in room:
                w[s] += add
        return w

    # ---------- exposure state machine ----------
    def _desired_level(self, equity):
        r0 = self.index_hist[-1] - 1.0
        r6, r12, r24 = self._ret(6), self._ret(12), self._ret(24)
        up12, seen12 = self._breadth(12)
        weak = seen12 and up12 <= max(1, seen12 // 3)      # <= ~1/3 advancing
        strong = seen12 and up12 >= seen12 - max(1, seen12 // 3)
        dd = 0.0
        if self.peak_equity:
            dd = 1.0 - equity / self.peak_equity
        # Crash / decisive de-risk first: these may jump several rungs.
        # Thresholds are deliberately deep: shallow pullbacks inside an
        # uptrend must not shake the bot out of the basket, because the
        # round trip plus a slow re-entry costs more than the dip.
        # Profit cushion: with the index well above its start, an ordinary
        # pullback is not a sell signal -- cutting there and rebuying the
        # recovery is the classic way to donate a rally to buy-and-hold.
        # Only a genuine crash (or equity drawdown) overrides the cushion.
        cushion = r0 >= 0.03
        if dd >= 0.12 or (r0 <= -0.055) \
                or (r12 is not None and r12 <= -0.06 and not cushion):
            return 0
        if not cushion and ((r12 is not None and r12 <= -0.03)
                            or (r0 <= -0.02 and weak)
                            or (r6 is not None and r6 <= -0.025 and weak)):
            return min(self.level, 1)
        if not cushion and ((r12 is not None and r12 <= -0.015 and weak)
                            or (r24 is not None and r24 <= -0.035 and weak)):
            return min(self.level, 2)
        # Re-risk one rung on fresh momentum + breadth, but only once the
        # crash conditions above have actually cleared: re-entering while
        # r0 is still past the crash line just gets cut again next bar.
        # Also step back up after a long stay at a low rung with no fresh
        # sell signal, so the bot cannot sit out a whole recovery.
        if self.level < START_LEVEL:
            # The stop was false: index back near its start, rejoin fully
            # one rung at a time regardless of breadth.
            if r0 >= -0.005:
                return self.level + 1
            if r0 > -0.045 and strong:
                if r6 is not None and r6 >= 0.008:
                    return self.level + 1
                if r12 is not None and r12 >= 0.015:
                    return self.level + 1
            if r0 > -0.06 and self.seq - self.last_change >= STAY_BARS \
                    and not weak and (r12 is None or r12 > -0.02):
                return self.level + 1
        return self.level

    # ---------- order construction ----------
    def _held_value(self, state, symbol):
        pos = state["positions"].get(symbol)
        bar = state["latest"].get(symbol)
        if not pos or bar is None:
            return 0
        m = self.meta[symbol]
        return (pos["qty"] * int(bar["c"]) * 10 ** self.quote_scale
                // 10 ** (m["qty_scale"] + m["price_scale"]))

    def _orders_toward(self, state, gross, split_first=False, weights=None):
        equity, cash = state["equity"], state["cash"]
        if weights is None:
            weights = self._weights(gross)
        sells, buys = [], []
        for s in self.symbols:
            if state["latest"].get(s) is None:
                continue
            target = int(weights[s] * equity)
            held = self._held_value(state, s)
            pos = state["positions"].get(s)
            if held > target * 1.04 and pos and held > 0:
                frac = (held - target) / held
                qty = int(pos["qty"] * frac)
                if qty > 0 and held - target >= self.min_notional:
                    sells.append({"side": "sell", "symbol": s, "qty": qty,
                                  "max_slippage_bps": SLIP_CAP_BPS})
            elif target > held * 1.04 + self.min_notional:
                room = int(self.max_weight * equity) - held
                amt = min(target - held, room)
                if amt >= self.min_notional:
                    buys.append([s, amt])
        orders = list(sells)
        if sells:
            # Proceeds land next bar; remember the buy leg (with the exact
            # target weights, so next bar's signals cannot undo the trade)
            # so a pure allocation rotation still completes.
            if buys:
                self.pending_gross = (gross, dict(weights))
            return orders
        budget = int(cash * 0.995)
        total = sum(a for _, a in buys)
        if total > budget and total > 0:
            buys = [[s, int(a * budget / total)] for s, a in buys]
        for i, (s, amt) in enumerate(buys):
            if amt < self.min_notional:
                continue
            if split_first and i == 0 and amt >= 2 * self.min_notional:
                half = amt // 2
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": half,
                               "max_slippage_bps": SLIP_CAP_BPS})
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": amt - half,
                               "max_slippage_bps": SLIP_CAP_BPS})
            else:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": amt,
                               "max_slippage_bps": SLIP_CAP_BPS})
        cap = self.hello["caps"]["max_orders_per_bar"]
        return orders[:cap]

    def _gross_now(self, state):
        if state["equity"] <= 0:
            return 0.0
        held = sum(self._held_value(state, s) for s in self.symbols)
        return held / state["equity"]

    # ---------- per-batch decision ----------
    def on_batch(self, state, batch):
        self.seq = batch["seq"]
        self._record(state)
        equity = state["equity"]
        self.peak_equity = equity if self.peak_equity is None \
            else max(self.peak_equity, equity)
        if self.seq < self.warmup:
            return []
        if not self.started:
            if not any(state["latest"].get(s) for s in self.symbols):
                return []
            self.started = True
            self.last_change = self.seq
            self.last_alloc = self.seq
            return self._orders_toward(state, LEVELS[START_LEVEL], split_first=True)
        regime_changed = self._update_regime()
        want = self._desired_level(equity)
        # Volatility trim only when the trend is also down: trimming a
        # volatile rally just donates the upside to buy-and-hold.  The trim
        # applies to the target only, so exposure returns by itself when
        # volatility normalises.
        gross = LEVELS[want]
        vol = self._vol()
        r24 = self._ret(24)
        if vol > 0.009 and r24 is not None and r24 < 0:
            gross *= max(0.80, 1.0 - (vol - 0.009) * 14.0)
        cur = self._gross_now(state)
        if want < self.level:
            if self.seq - self.last_change < 4 and want > 0:
                return []
            self.level, self.last_change = want, self.seq
            return self._orders_toward(state, gross)
        if want > self.level:
            # False stop (index back at/above start): rejoin after 3 bars,
            # not 8 -- an 8-bar wait donates the whole recovery leg.
            cooldown = 3 if self.index_hist[-1] >= 0.995 else 8
            if self.seq - self.last_change < cooldown:
                return []
            self.level, self.last_change = want, self.seq
            return self._orders_toward(state, gross)
        # Same rung: complete a deferred buy leg first, then rotate the
        # allocation if the trend regime flipped, then fix large drift.
        if self.pending_gross is not None:
            (pending, weights), self.pending_gross = self.pending_gross, None
            return self._orders_toward(state, pending, weights=weights)
        if regime_changed and self.seq - self.last_alloc >= 16:
            self.last_alloc = self.seq
            return self._orders_toward(state, gross)
        if abs(cur - gross) > 0.09 and self.seq - self.last_change >= 6:
            self.last_change = self.seq
            return self._orders_toward(state, gross)
        return []


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
            state = {"cash": int(msg["capital"]["quote_units"]),
                     "equity": int(msg["capital"]["quote_units"]),
                     "positions": {}, "latest": {}}
            bot._state = state
        elif kind == "batch":
            state = bot._state
            for bar in msg["bars"]:
                state["latest"][bar["symbol"]] = bar
            acct = msg["account"]
            state["cash"] = int(acct["cash_quote_units"])
            state["equity"] = int(acct["equity_quote_units"])
            state["positions"] = {
                p["symbol"]: {"qty": int(p["qty"]),
                              "cost": int(p["cost_quote_units"])}
                for p in acct["positions"]}
            orders = bot.on_batch(state, msg)
            wire = []
            for i, o in enumerate(orders, 1):
                w = {"side": o["side"], "client_id": "o%d" % (msg["seq"] * 100 + i),
                     "symbol": o["symbol"]}
                if o["side"] == "buy":
                    w["notional_quote_units"] = str(int(o["notional_quote_units"]))
                else:
                    w["qty"] = str(int(o["qty"]))
                w["max_slippage_bps"] = int(o["max_slippage_bps"])
                wire.append(w)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": wire}, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
