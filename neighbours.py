"""
Nearest-neighbour analysis for the Strategy Analyzer: "what did this strategy cost when the market looked like this?"

Used by app.py. engine.py and the built data are not changed (one small cache file, spot_1min.parquet, is written
next to each data set the first time spot realised volatility is needed).

Realised volatility of the spot (RV) comes from the 1-minute spot inside the option-chain files:
    rv_nd    : close-to-close RV over the last N trading days; the last return runs from yesterday's close to the
               spot at the priced minute, so it only uses what was known at that moment
    rv_intra : RV of the day's 1-minute spot returns from the open up to the priced minute, scaled to a full day
both annualised and in %, the same units as ATM IV and India VIX.

Moments: the strategy priced at many times of day (the whole day when the time filter is off, or one time of day
when it is on) on the day that is `dte` trading days before each expiry. Prices are cash flow: debit (you pay) negative, credit (you receive) positive.
Distance = weighted Euclidean distance of the
z-scored features (ATM IV, VIX, RV n-day, RV intraday, time of day).
"""
import numpy as np
import pandas as pd

from engine import Engine, hhmm, multi_expiry, resolve_legs

MARKET_OPEN, MARKET_CLOSE = 9 * 60 + 15, 15 * 60 + 30
MINUTES_PER_DAY = 375
TRADING_DAYS = 252

# feature label -> column in the candidate / price tables
FEATURES = {"ATM IV %": "atm_iv", "India VIX": "vix", "RV n-day %": "rv_nd", "RV intraday %": "rv_intra",
            "Time of day": "tod"}


def to_min(t):
    """'11:30' -> 690"""
    h, m = str(t).split(":")[:2]
    return int(h) * 60 + int(m)


# =============================================================================
# SPOT AND REALISED VOLATILITY
# =============================================================================
def load_spot_minutes(eng):
    """date, tod, spot for every minute in a data set (cached to spot_1min.parquet next to the data)."""
    cache = eng.dir / "spot_1min.parquet"
    files = list((eng.dir / "chain").glob("*.parquet"))
    newest = max((f.stat().st_mtime for f in files), default=0)
    if cache.exists() and cache.stat().st_mtime >= newest:
        try:
            df = pd.read_parquet(cache)
            df["date"] = pd.to_datetime(df["date"])
            return df
        except Exception:
            pass
    df = eng.con.execute("""
        SELECT date, tod, avg(spot) AS spot FROM chain
        WHERE spot IS NOT NULL AND spot > 0
        GROUP BY date, tod ORDER BY date, tod
    """).df()
    df["date"] = pd.to_datetime(df["date"])
    df["tod"] = df["tod"].astype(int)
    try:
        df.to_parquet(cache, index=False)
    except Exception:                       # read-only folder: just don't cache
        pass
    return df


class SpotVol:
    """Spot at any minute and realised volatility (annualised %, like IV) from 1-minute spot."""

    def __init__(self, minutes):
        m = minutes.dropna(subset=["spot"])
        m = m[m["spot"] > 0].sort_values(["date", "tod"])
        self.day = {}
        closes = {}
        for d, g in m.groupby("date", sort=True):
            tods = g["tod"].to_numpy(dtype=int)
            spots = g["spot"].to_numpy(dtype=float)
            r = np.diff(np.log(spots))
            cs = np.concatenate([[0.0], np.cumsum(r * r)])        # cumulative squared 1-min returns
            self.day[pd.Timestamp(d)] = (tods, spots, cs)
            closes[pd.Timestamp(d)] = spots[-1]
        self.closes = pd.Series(closes, dtype=float).sort_index()
        self.log_close = np.log(self.closes.to_numpy()) if len(self.closes) else np.array([])
        self.pos = {d: i for i, d in enumerate(self.closes.index)}

    @property
    def empty(self):
        return not self.day

    def _idx(self, date, tod):
        x = self.day.get(pd.Timestamp(date))
        if x is None:
            return None, -1
        i = int(np.searchsorted(x[0], int(tod), side="right")) - 1
        return x, i

    def spot_at(self, date, tod):
        x, i = self._idx(date, tod)
        return np.nan if x is None or i < 0 else float(x[1][i])

    def rv_intraday(self, date, tod, min_returns=15):
        """RV of today's 1-min returns from the open to `tod`, scaled to a full day and annualised (%)."""
        x, i = self._idx(date, tod)
        if x is None or i < min_returns:
            return np.nan
        return float(np.sqrt(x[2][i] * MINUTES_PER_DAY / i * TRADING_DAYS) * 100)

    def rv_trailing(self, date, tod, n_days):
        """Close-to-close RV of the last n_days returns, the last one = yesterday's close -> spot at `tod` (%)."""
        p = self.pos.get(pd.Timestamp(date))
        s = self.spot_at(date, tod)
        if p is None or p < 2 or np.isnan(s):
            return np.nan
        prev = self.log_close[max(0, p - int(n_days)):p]
        r = np.diff(np.append(prev, np.log(s)))
        if len(r) < 3:
            return np.nan
        return float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS) * 100)

    def settle(self, date):
        """Last spot of a day (used as the expiry settlement price)."""
        return float(self.closes.get(pd.Timestamp(date), np.nan))

    def add_rv(self, df, n_days):
        """Add rv_nd and rv_intra to a table with 'date' and 'tod' (minutes) or 'time' ('HH:MM')."""
        if df is None or df.empty:
            return df
        out = df.copy()
        tod = out["tod"] if "tod" in out else out["time"].map(to_min)
        keys = pd.DataFrame({"date": pd.to_datetime(out["date"]).to_numpy(), "tod": tod.astype(int).to_numpy()})
        u = keys.drop_duplicates().reset_index(drop=True)
        u["rv_nd"] = [self.rv_trailing(d, t, n_days) for d, t in zip(u["date"], u["tod"])]
        u["rv_intra"] = [self.rv_intraday(d, t) for d, t in zip(u["date"], u["tod"])]
        m = keys.merge(u, on=["date", "tod"], how="left")
        out["rv_nd"] = m["rv_nd"].to_numpy()
        out["rv_intra"] = m["rv_intra"].to_numpy()
        return out


# =============================================================================
# THE STRATEGY AT MANY TIMES OF DAY
# =============================================================================
def time_slots(t_from, t_to, every, also=None):
    """Minutes from t_from to t_to (inclusive) every `every` minutes, plus `also` if inside the window."""
    t_from, t_to = max(int(t_from), MARKET_OPEN), min(int(t_to), MARKET_CLOSE)
    slots = set(range(t_from, t_to + 1, max(int(every), 1)))
    slots.add(t_to)
    if also is not None and t_from <= int(also) <= t_to:
        slots.add(int(also))
    return sorted(slots)


def snapshot_slots(eng, dte, slots, start, end, near_week="all", tol=15, max_dist=None):
    """Chain rows of the near expiry at several times of day: for each slot, the last minute <= slot
    (and within `tol` minutes of it), on the day `dte` trading days before each expiry in [start, end].
    max_dist: keep only strikes within that many points of the spot (speed)."""
    start, end = eng._period(start, end)
    nw = str(near_week or "all")
    q = """
    WITH sel AS (
        SELECT date, expiry FROM days
        WHERE dte = ? AND expiry BETWEEN ? AND ?
          AND (? = 'all' OR (? = 'last' AND is_last_week) OR CAST(week_no AS VARCHAR) = ?)
    ), mins AS (
        SELECT DISTINCT c.date, c.expiry, c.tod
        FROM chain c JOIN sel s ON c.date = s.date AND c.expiry = s.expiry
        WHERE c.tod BETWEEN ? AND ?
    ), grid AS (
        SELECT unnest(?::INTEGER[]) AS slot
    ), pick AS (
        SELECT m.date, m.expiry, g.slot, max(m.tod) AS tod
        FROM mins m JOIN grid g ON m.tod <= g.slot AND m.tod > g.slot - ?
        GROUP BY m.date, m.expiry, g.slot
    )
    SELECT p.slot, c.date, c.expiry, c.tod, c.strike, c.ce, c.pe, c.spot, c.ce_iv, c.pe_iv
    FROM chain c JOIN pick p ON c.date = p.date AND c.expiry = p.expiry AND c.tod = p.tod
    WHERE ? IS NULL OR c.spot IS NULL OR abs(c.strike - c.spot) <= ?
    """
    slots = [int(x) for x in slots]
    md = None if max_dist is None else float(max_dist)
    df = eng.con.execute(q, [int(dte), start.to_pydatetime(), end.to_pydatetime(), nw, nw, nw,
                             min(slots) - int(tol), max(slots), slots, int(tol), md, md]).df()
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    return df


def price_moments(eng, spec, dte, slots, start, end, near_week="all", n_strikes=10, wing=50, step=None,
                  far_rule=None, far_eng=None, sv=None, rv_days=10, tol=15):
    """Every table cell (side x strike offset) of the strategy priced at every slot (time of day) of every expiry,
    on the day `dte` trading days before it. Adds ATM IV, VIX at that minute, spot RV, and - for single-expiry
    strategies - the value at expiry and the P&L of holding to expiry. One slot with a big tol = "the last
    minute <= that time", i.e. the classic single time of day."""
    step = step or eng.gap
    reach = max(abs(off) for sd in ("CE", "PE") for _, _, off, _ in resolve_legs(spec, sd, wing, step))
    max_dist = int(n_strikes) * step + reach + 2 * eng.gap
    snap = snapshot_slots(eng, dte, slots, start, end, near_week, tol, max_dist)
    if snap.empty:
        return pd.DataFrame()
    parts = []
    for slot, g in snap.groupby("slot"):
        g = g.drop(columns="slot").reset_index(drop=True)
        far = eng.snapshot_tags(g, spec, far_rule, far_eng) if multi_expiry(spec) else None
        p = Engine.strategy_prices(g, spec, n_strikes=int(n_strikes), wing=wing, gap=eng.gap, far_snap=far, step=step)
        if p.empty:
            continue
        p = eng.add_vix(p, int(slot))
        p["slot"] = int(slot)
        parts.append(p)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    # SIGN: the app shows cash flow - debit (you pay) NEGATIVE, credit (you receive) POSITIVE.
    # engine.strategy_prices gives sum(qty x price) = what you pay, so flip it once here.
    df["price"] = -df["price"]
    df["tod"] = df["time"].map(to_min)
    df = df.drop_duplicates(["expiry", "tod", "side", "offset"]).reset_index(drop=True)   # same minute in two slots
    if sv is not None and not sv.empty:
        df = sv.add_rv(df, rv_days)
        df = pd.concat([add_expiry_outcome(g, spec, sd, wing, step, sv) for sd, g in df.groupby("side")])
    else:
        df["rv_nd"] = df["rv_intra"] = np.nan
        df["settle_spot"] = df["expiry_value"] = df["pnl_expiry"] = np.nan
    return df.sort_values(["expiry", "tod", "side", "offset"]).reset_index(drop=True)


def add_expiry_outcome(df, spec, side, wing, step, sv):
    """settle_spot (last spot of the expiry day), expiry_value (payoff of the legs) and pnl_expiry
    (= expiry_value + price, in points, for holding the strategy to expiry; price is already signed as cash flow:
    debit negative, credit positive). Only for strategies whose legs
    are all on the near expiry - calendars are left empty."""
    out = df.copy()
    out["settle_spot"] = out["expiry"].map(sv.settle).astype(float)
    if multi_expiry(spec):
        out["expiry_value"] = out["pnl_expiry"] = np.nan
        return out
    val = pd.Series(0.0, index=out.index)
    for q, t, off, _ in resolve_legs(spec, side, wing, step):
        k = out["strike"] + off
        intr = (out["settle_spot"] - k).clip(lower=0) if t == "CE" else (k - out["settle_spot"]).clip(lower=0)
        val = val + q * intr
    out["expiry_value"] = val
    out["pnl_expiry"] = val + out["price"]
    return out


# =============================================================================
# NEAREST NEIGHBOURS
# =============================================================================
def find_neighbours(cands, target, weights, k, scale, one_per_expiry=True):
    """Rank candidates by weighted distance of z-scored features to `target`.
    weights: {column: weight > 0}; scale: {column: std used to z-score}.
    Returns (k nearest, full ranked table)."""
    feats = [f for f, w in weights.items() if w > 0]
    c = cands.dropna(subset=feats + ["price"]).copy()
    if c.empty or not feats:
        return c.iloc[0:0], c
    d2 = pd.Series(0.0, index=c.index)
    for f in feats:
        sd = scale.get(f)
        sd = sd if sd and np.isfinite(sd) and sd > 0 else 1.0
        d2 = d2 + weights[f] * ((c[f] - float(target[f])) / sd) ** 2
    c["distance"] = np.sqrt(d2 / sum(weights[f] for f in feats))
    c = c.sort_values(["distance", "date"], ascending=[True, False])
    if one_per_expiry:
        c = c.drop_duplicates("expiry", keep="first")
    c = c.reset_index(drop=True)
    c.insert(0, "rank", np.arange(1, len(c) + 1))
    return c.head(int(k)), c


def summary(nb, target_price=None):
    """Statistics of the neighbours' strategy prices (and where the target price sits among them)."""
    p = nb["price"].dropna()
    out = {"n": len(p), "mean": p.mean(), "median": p.median(), "std": p.std(), "min": p.min(), "max": p.max(),
           "q25": p.quantile(0.25), "q75": p.quantile(0.75), "debit_pct": (p < 0).mean() * 100 if len(p) else np.nan}
    w = 1.0 / (nb.loc[p.index, "distance"] + 0.1)                   # closer neighbours count more
    out["wmean"] = float((p * w).sum() / w.sum()) if len(p) else np.nan
    out["avg_dist"] = nb["distance"].mean()
    out["max_dist"] = nb["distance"].max()
    pnl = nb["pnl_expiry"].dropna() if "pnl_expiry" in nb else pd.Series(dtype=float)
    out["pnl_n"] = len(pnl)
    out["pnl_mean"] = pnl.mean() if len(pnl) else np.nan
    out["pnl_median"] = pnl.median() if len(pnl) else np.nan
    out["win_pct"] = (pnl > 0).mean() * 100 if len(pnl) else np.nan
    if target_price is not None and not pd.isna(target_price) and len(p):
        tp = float(target_price)
        out["pctile"] = ((p < tp).mean() + 0.5 * (p == tp).mean()) * 100
        out["z"] = (tp - p.mean()) / p.std() if p.std() > 0 else np.nan
        out["vs_median"] = tp - p.median()
    return out


def k_curve(ranked, k_max):
    """Mean / median / 25%-75% of the neighbour price for k = 1 .. k_max (how the answer changes with k)."""
    p = ranked["price"].head(int(k_max)).reset_index(drop=True)
    if p.empty:
        return pd.DataFrame()
    e = p.expanding()
    return pd.DataFrame({"k": np.arange(1, len(p) + 1), "mean": e.mean().to_numpy(), "median": e.median().to_numpy(),
                         "q25": e.quantile(0.25).to_numpy(), "q75": e.quantile(0.75).to_numpy(),
                         "distance": ranked["distance"].head(int(k_max)).to_numpy()})


__all__ = ["FEATURES", "MARKET_OPEN", "MARKET_CLOSE", "SpotVol", "load_spot_minutes", "time_slots", "price_moments",
           "find_neighbours", "summary", "k_curve", "to_min", "hhmm"]