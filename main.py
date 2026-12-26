#!/usr/bin/env python3
"""Hourly Solana basket bot (agent-fun/bars-replay/v1), stdlib only, deterministic.

Idea: the prize bar is an equal-weight buy-and-hold basket, so the bot starts
as that basket (near fully invested, so a rally from the open is not missed)
and only earns its keep by *leaving* it well: gross exposure steps down fast
when a broad sell-off is confirmed by index drop + weak breadth, and steps
back up slowly when recent momentum and breadth recover.  Every round trip
pays fee + slippage + pool impact, so trades happen only on exposure-level
changes (with hysteresis and cooldowns), never on small signal wiggles.
Allocation stays near equal weight with a clipped relative-momentum tilt,
applied only when exposure itself changes.
"""
import json
import math
import sys

LEVELS = [0.15, 0.35, 0.65, 0.99]   # gross-exposure ladder, low -> high
START_LEVEL = 3
SLIP_CAP_BPS = 10_000                # execution certainty; modelled cost is fixed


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

    # ---------- target weights ----------
    def _weights(self, gross):
        """Near-equal weights with a clipped 24h relative-momentum tilt."""
        raw = {}
        idx24 = self._ret(24)
        for s in self.symbols:
            c = self.closes[s]
            tilt = 1.0
            if idx24 is not None and len(c) > 24 and c[-1] and c[-25]:
                rel = (c[-1] / c[-25] - 1.0) - idx24
                tilt = 1.0 + max(-0.30, min(0.30, 2.0 * rel))
            raw[s] = tilt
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
        if r0 <= -0.07 or (r12 is not None and r12 <= -0.075) or dd >= 0.13:
            return 0
        if (r12 is not None and r12 <= -0.04) or (r0 <= -0.03 and weak) \
                or (r6 is not None and r6 <= -0.035 and weak):
            return min(self.level, 1)
        if (r12 is not None and r12 <= -0.025 and weak) \
                or (r24 is not None and r24 <= -0.045 and weak):
            return min(self.level, 2)
        # Re-risk faster than v1: fresh momentum + breadth steps up, and a
        # strong 12h thrust may skip a rung.  Missing a recovery is the
        # expensive error when the bar to beat is buy-and-hold.
        if self.level < START_LEVEL and strong:
            if r12 is not None and r12 >= 0.03:
                return min(START_LEVEL, self.level + 2)
            if r6 is not None and r6 >= 0.006:
                return self.level + 1
            if r12 is not None and r12 >= 0.012:
                return self.level + 1
            if r0 >= -0.01 and (r12 is None or r12 > -0.005):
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

    def _orders_toward(self, state, gross, split_first=False):
        equity, cash = state["equity"], state["cash"]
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
            return orders          # proceeds land next bar; buys follow then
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
            return self._orders_toward(state, LEVELS[START_LEVEL], split_first=True)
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
            if self.seq - self.last_change < 6:
                return []
            self.level, self.last_change = want, self.seq
            return self._orders_toward(state, gross)
        # same rung: only fix a large drift (e.g. after a vol trim lifts,
        # or a buy leg was rejected while sells filled)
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
