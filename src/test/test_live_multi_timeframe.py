"""
Coarser candles in a live kline feed, and the closed-candle cap on queries.

A kline LiveEngine polls ONE interval. Every coarser subscription is built by
folding those bars, so its candles must match an independent resample.
"""
import numpy as np
import pytest

from tradetropy import BacktestEngine
from tradetropy.connectors.mt5 import SeshMT5Sim
from tradetropy.core import KlineData, TickData
from tradetropy.live.engine import LiveEngine
from tradetropy.models.strategy import Strategy
from tradetropy.ta import ConfirmedPivotSeries, SmcOrderBlock
from tradetropy.ta.tool import FibRetracement

M1, M5 = 60_000, 300_000
T0 = 1_700_000_100_000 // M5 * M5
COLS = ("ts", "open", "high", "low", "close", "volume")


def _bars(n, seed=1, step=M1):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) + rng.random(n)
    low = np.minimum(open_, close) - rng.random(n)
    return np.column_stack([T0 + np.arange(n) * step, open_, high, low, close,
                            rng.integers(1, 50, n).astype(float)])


def _resample(bars, interval):
    out = []
    for start in np.unique(bars[:, 0] // interval * interval):
        g = bars[bars[:, 0] // interval * interval == start]
        out.append([start, g[0, 1], g[:, 2].max(), g[:, 3].min(), g[-1, 4], g[:, 5].sum()])
    return np.array(out)


def _snapshots(bar):
    """Three polls of one bar while it forms; the last one is its final image."""
    ts, o, h, l, c, v = bar
    yield np.array([ts, o, o, o, o, 0.0])
    yield np.array([ts, o, h, min(o, c), h, v / 2])
    yield np.array(bar)


def _strategy(*timeframes):
    class S(Strategy):
        def init(self):
            self.px = {tf: self.subscribe_ohlc("X", timeframe=tf, window_size=50)
                       for tf in timeframes}
            self.calls = []

        def on_data(self):
            self.calls.append(self.px["1m"].ts[-1])
    return S()


def _closed(proxy):
    return np.column_stack([getattr(proxy, c)[:] for c in COLS])[:-1]


def _forming(proxy):
    return np.array([getattr(proxy, c)[-1] for c in COLS])


@pytest.mark.parametrize("split", [20, 22, 24])
def test_coarser_candle_folds_every_feed_bar(split):
    bars = _bars(60)
    hist, live = bars[:split], bars[split:]
    s = _strategy("1m", "5m")
    engine = LiveEngine.by_klines(s)
    engine.prepare({("X", M1): hist, ("X", M5): _resample(hist, M5)})
    for i, bar in enumerate(live):
        for snap in _snapshots(bar):
            engine.on_kline("X", snap)
        seen = _resample(bars[:split + i + 1], M5)
        np.testing.assert_allclose(_forming(s.px["5m"]), seen[-1])
    np.testing.assert_allclose(_closed(s.px["5m"]), seen[:-1])
    np.testing.assert_allclose(_closed(s.px["1m"]), bars[:-1][-49:])


def test_warmup_inside_a_forming_bar_does_not_double_its_volume():
    bars = _bars(8)
    partial = bars[7].copy()
    partial[5] /= 2
    hist = np.vstack([bars[:7], partial])
    s = _strategy("1m", "5m")
    engine = LiveEngine.by_klines(s)
    engine.prepare({("X", M1): hist, ("X", M5): _resample(hist, M5)})
    engine.on_kline("X", bars[7])
    np.testing.assert_allclose(_forming(s.px["5m"]), _resample(bars, M5)[-1])


class _PolledSesh:
    """Minimal live venue: polls miss the end of each bar, and a whole bar."""

    def __init__(self, bars, start, skip=()):
        self.bars, self.start, self.skip = bars, start, skip
        self.requested, self._ultimo_ts, self.fail = set(), 0, False
        self.polls = [(i, last) for i in range(start, len(bars)) if i not in skip
                      for last in (False, True)]
        self.now = start

    def _fetch_last_kline(self, symbol, interval):
        self.requested.add(interval)
        if not self.polls:
            self.engine._stop_event.set()
            return self.bars[self.now]
        self.now, seen = self.polls.pop(0)
        ts, o, *_ = self.bars[self.now]
        # Never the true high/low/close: those print after the last poll.
        return np.array([ts, o, o, o, o, 1.0 + seen])

    def _fetch_klines_history(self, symbol, interval, limit=200):
        if self.fail:
            raise ConnectionError("down")
        return self.bars[:self.now + 1][-limit:]

    @property
    def ts(self):
        return self._ultimo_ts


def _poll(monkeypatch, sesh, *timeframes, start=10):
    monkeypatch.setattr("tradetropy.live._loop.time.sleep", lambda _s: None)
    s = _strategy(*timeframes)
    engine = LiveEngine.by_klines(s, sesh=sesh)
    sesh.engine = engine
    hist = sesh.bars[:start]
    engine.prepare({("X", M1): hist, ("X", M5): _resample(hist, M5)})
    engine._loop_kline(["X"])
    return s


@pytest.mark.parametrize("timeframes", [("1m", "5m"), ("5m", "1m")])
def test_polling_completes_closed_bars_in_any_subscription_order(monkeypatch, timeframes):
    bars = _bars(40)
    sesh = _PolledSesh(bars, 10, skip=(17, 18))
    s = _poll(monkeypatch, sesh, *timeframes)
    assert sesh.requested == {M1}
    np.testing.assert_allclose(_closed(s.px["1m"]), bars[:-1])
    np.testing.assert_allclose(_closed(s.px["5m"]), _resample(bars[:35], M5))
    # Completing a bar is silent: the strategy only runs on polled bars.
    assert not {bars[17, 0], bars[18, 0]} & set(s.calls)
    assert s.calls == sorted(s.calls)


def test_polling_survives_a_failing_history(monkeypatch):
    sesh = _PolledSesh(_bars(20), 10)
    sesh.fail = True
    with pytest.warns(UserWarning, match="could not complete closed candles"):
        s = _poll(monkeypatch, sesh, "1m", "5m")
    assert s.calls[-1] == sesh.bars[-1, 0]


def _query_strategy(as_of):
    class S(Strategy):
        def init(self):
            self.m5 = self.subscribe_ohlc("X", timeframe="5m", window_size=100)
            refs = [self.m5.high_ref, self.m5.low_ref, self.m5.ts_ref]
            self.piv = self.add_indicator(refs, ConfirmedPivotSeries(swing=2))
            self.obs = self.add_indicator(SmcOrderBlock.refs(self.m5), SmcOrderBlock())
            self.seen = []

        def on_data(self):
            ts = as_of(self.ts)
            pivots = self.piv.pivots_upto(ts)
            blocks = self.obs.blocks_upto(closed_ts=ts)
            self.seen.append((self.ts, self.piv.count_upto(ts), len(blocks),
                              max([p[0] for p in pivots] + [b.confirmed_ts for b in blocks],
                                  default=-np.inf)))
    return S()


def _run(strategy, bars, ticks=False):
    if ticks:
        rows = np.zeros((len(bars), 7))
        rows[:, 0] = bars[:, 0]
        rows[:, [1, 2, 6]] = bars[:, [4]]
        rows[:, 3] = 1
        engine = BacktestEngine.by_ticks(strategy, (TickData("X", rows, tick_size=0.01),),
                                         SeshMT5Sim("tick"))
    else:
        engine = BacktestEngine.by_klines(
            strategy, (KlineData("X", bars, M1, tick_size=0.01),), SeshMT5Sim("kline"))
    engine.run(verbose=False)
    return strategy.seen


@pytest.mark.parametrize("ticks", [False, True])
def test_query_cannot_see_a_candle_that_has_not_closed(ticks):
    bars = _bars(1500)
    span = 0 if ticks else M1
    seen = _run(_query_strategy(lambda ts: ts // M5 * M5), bars, ticks)
    assert seen[-1][1] and seen[-1][2]
    for ts, _n_piv, _n_obs, newest in seen:
        assert newest + M5 <= ts + span
    # An answer already given never depends on what comes next.
    cut = _run(_query_strategy(lambda ts: ts // M5 * M5), bars[:1003], ticks)
    by_ts = {row[0]: row for row in seen}
    both = [row for row in cut if row[0] in by_ts]
    assert len(both) > 500
    assert both == [by_ts[row[0]] for row in both]


def test_cap_leaves_causal_queries_alone():
    bars = _bars(1500)
    seen = _run(_query_strategy(lambda ts: ts // M5 * M5 - M5), bars)
    late = _run(_query_strategy(lambda ts: ts), bars)
    # On the row that completes the candle, that candle can be asked for.
    done = {ts: rest for ts, *rest in late if (ts + M1) % M5 == 0}
    causal = {ts: rest for ts, *rest in seen if ts % M5 == 0}
    for ts, rest in done.items():
        if ts + M1 in causal:
            assert rest == causal[ts + M1]


def test_order_block_queries_survive_the_forming_candle():
    """The per-tick partial recompute must not wipe the queried block list."""
    bars = _bars(900)

    class _Blocks(Strategy):
        def init(self):
            self.m1 = self.subscribe_ohlc("X", timeframe="1m", window_size=300)
            self.ob = self.add_indicator(
                SmcOrderBlock.refs(self.m1), SmcOrderBlock())
            self.counts = []

        def on_data(self):
            self.counts.append(len(self.ob.blocks_upto(self.m1.ts[-2])))

    strategy = _Blocks()
    engine = LiveEngine.by_klines(strategy)
    engine.prepare({("X", M1): bars[:400]})
    for bar in bars[400:430]:
        for image in _snapshots(bar):
            engine.on_kline("X", image)

    assert strategy.counts
    assert min(strategy.counts) > 0


def test_use_tool_works_on_a_kline_feed():
    """use_tool() is legal inside on_data() on klines, exactly as on ticks."""
    bars = _bars(60)

    class _Tool(Strategy):
        def init(self):
            self.m1 = self.subscribe_ohlc("X", timeframe="1m", window_size=50)
            self.results = []

        def on_data(self):
            self.results.append(self.use_tool(self.m1, FibRetracement()))

    strategy = _Tool()
    engine = LiveEngine.by_klines(strategy)
    engine.prepare({("X", M1): bars[:50]})
    engine.on_kline("X", bars[50])

    assert len(strategy.results) == 1 and strategy.results[0]
    assert strategy._in_on_data is False
