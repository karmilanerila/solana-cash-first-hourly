"""Cash-first dip and momentum bot for hourly Solana paper sprints.

The bot is deterministic: every decision uses only bars already seen,
so repeated grader runs over the same tape emit identical orders.

Two sleeves share one cash pool, and cash is the default position:

* Dip sleeve. An asset that is washed out on the hourly tape
  (RSI(14) <= 28 and a 24h log-price z-score <= -0.9) but not in
  freefall (3h return above -8%) is bought at 22% of equity, with at
  most four positions open. A dip position is sold when RSI recovers
  to 55, the gain reaches +3.0%, the loss reaches -3.5%, or twenty
  traded bars have passed.
* Momentum hedge. When breadth confirms an up-tape (at least five
  assets up over 24h and the median 24h return above +1.5%), the
  strongest 24h asset is bought at 18% if it is up more than 5%
  with RSI below 70. It is sold after sixteen bars, at +8%, at
  -4.5%, or when its 6h tape turns weaker than -3%.

A guardrail probe keeps the contest minimum reachable: between
traded bars 34 and 58, if fewer than eight orders have been sent, a
12% probe in the strongest 12h asset is opened and sold six bars
later. Bar counts exclude the warm-up prefix.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Dip sleeve thresholds.
DIP_RSI_MAX = 28.0
DIP_Z_MAX = -0.9
DIP_R3_MIN = -0.08
DIP_RSI_EXIT = 55.0
DIP_TAKE_PROFIT = 0.030
DIP_STOP_LOSS = -0.035
DIP_MAX_HOLD = 20
DIP_SIZE = 0.22
MAX_OPEN = 4

# Momentum hedge thresholds.
MOM_SIZE = 0.18
MOM_R24_MIN = 0.05
MOM_BREADTH_MIN = 5
MOM_MEDIAN_MIN = 0.015
MOM_RSI_MAX = 70.0
MOM_MAX_HOLD = 16
MOM_TAKE_PROFIT = 0.08
MOM_STOP_LOSS = -0.045
MOM_R6_EXIT = -0.03

# Guardrail probe window, in traded bars.
PROBE_FIRST_BAR = 34
PROBE_LAST_BAR = 58
PROBE_SIZE = 0.12
PROBE_HOLD = 6
MIN_ORDERS = 8

SLIPPAGE_BPS = 300
MIN_NOTIONAL = 1_000_000

closes = {}
open_entries = {}
orders_sent = 0


def rsi(closes_):
    """RSI(14) over the last fourteen steps; 50 while history is short."""
    if len(closes_) <= 14:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(len(closes_) - 14, len(closes_)):
        step = closes_[i] - closes_[i - 1]
        if step > 0:
            gains += step
        else:
            losses -= step
    if losses == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + gains / losses)


def zscore(closes_):
    """Z-score of the latest log close inside its 24h window."""
    window = [math.log(c) for c in closes_[-24:] if c > 0]
    if len(window) < 3:
        return 0.0
    spread = statistics.pstdev(window)
    if spread == 0:
        return 0.0
    return (window[-1] - statistics.fmean(window)) / spread


def ret(closes_, bars):
    """Trailing return over `bars` steps, 0 while history is short."""
    if len(closes_) <= bars or closes_[-1 - bars] <= 0:
        return 0.0
    return closes_[-1] / closes_[-1 - bars] - 1.0


def make_sell(symbol, qty):
    return {"side": "sell", "symbol": symbol, "qty": qty,
            "max_slippage_bps": SLIPPAGE_BPS}


def make_buy(symbol, notional):
    return {"side": "buy", "symbol": symbol,
            "notional_quote_units": notional,
            "max_slippage_bps": SLIPPAGE_BPS}


def should_exit(kind, held_bars, gain, closes_):
    if kind == "probe":
        return held_bars >= PROBE_HOLD
    if kind == "mom":
        return (held_bars >= MOM_MAX_HOLD
                or gain >= MOM_TAKE_PROFIT
                or gain <= MOM_STOP_LOSS
                or ret(closes_, 6) < MOM_R6_EXIT)
    return (rsi(closes_) >= DIP_RSI_EXIT
            or gain >= DIP_TAKE_PROFIT
            or gain <= DIP_STOP_LOSS
            or held_bars >= DIP_MAX_HOLD)


def on_batch(state, batch):
    global orders_sent
    for bar in batch["bars"]:
        closes.setdefault(bar["symbol"], []).append(float(bar["c"]))
    if state.warming_up or state.equity <= 0:
        return []

    traded = state.seq - state.warmup_bars
    for sym in list(open_entries):
        if sym not in state.positions:
            del open_entries[sym]

    orders = []
    exiting = set()
    for sym in sorted(state.positions):
        series = closes.get(sym, [])
        if not series:
            continue
        entry = open_entries.get(sym, {"bar": traded, "px": series[-1], "kind": "dip"})
        gain = series[-1] / entry["px"] - 1.0 if entry["px"] > 0 else 0.0
        if should_exit(entry["kind"], traded - entry["bar"], gain, series):
            orders.append(make_sell(sym, state.positions[sym].qty))
            exiting.add(sym)

    held = [s for s in state.positions if s not in exiting]
    slots = MAX_OPEN - len(held)
    cash = state.cash

    def try_buy(sym, size, kind):
        nonlocal cash, slots
        notional = min(int(state.equity * size), state.weight_room(sym),
                       int(cash * 0.99))
        if notional < MIN_NOTIONAL:
            return False
        orders.append(make_buy(sym, notional))
        open_entries[sym] = {"bar": traded, "px": closes[sym][-1], "kind": kind}
        cash -= notional
        slots -= 1
        return True

    # Dip sleeve: most washed-out candidates first.
    if slots > 0:
        washed = []
        for sym in sorted(state.symbols):
            if sym in held:
                continue
            series = closes.get(sym, [])
            if len(series) < 25:
                continue
            score = rsi(series)
            if (score <= DIP_RSI_MAX and zscore(series) <= DIP_Z_MAX
                    and ret(series, 3) > DIP_R3_MIN):
                washed.append((score, sym))
        for _, sym in sorted(washed):
            if slots <= 0:
                break
            try_buy(sym, DIP_SIZE, "dip")

    # Momentum hedge: only on a breadth-confirmed up-tape.
    if slots > 0:
        r24 = {s: ret(closes[s], 24) for s in sorted(state.symbols)
               if len(closes.get(s, [])) > 24}
        if len(r24) >= 5:
            breadth = sum(1 for v in r24.values() if v > 0)
            if breadth >= MOM_BREADTH_MIN and statistics.median(r24.values()) > MOM_MEDIAN_MIN:
                for sym in sorted(r24, key=lambda s: -r24[s]):
                    if sym in held or sym in open_entries:
                        continue
                    if r24[sym] > MOM_R24_MIN and rsi(closes[sym]) < MOM_RSI_MAX:
                        try_buy(sym, MOM_SIZE, "mom")
                        break

    # Guardrail probe for the minimum-order rule.
    if (PROBE_FIRST_BAR <= traded <= PROBE_LAST_BAR
            and orders_sent + len(orders) < MIN_ORDERS
            and slots > 0
            and not any(o["side"] == "buy" for o in orders)
            and not any(e["kind"] == "probe" for e in open_entries.values())):
        pool = [s for s in sorted(state.symbols)
                if s not in held and len(closes.get(s, [])) > 12]
        if pool:
            strongest = max(pool, key=lambda s: ret(closes[s], 12))
            try_buy(strongest, PROBE_SIZE, "probe")

    orders_sent += len(orders)
    return orders


if __name__ == "__main__":
    makefun_bars.run(on_batch)
