"""
Step 2 - the Strategy Analyzer screen.

    streamlit run app.py

Pick a strategy, days to expiry and contract type; click any price in the table to see how that strategy has
priced across past expiries. Time-of-day filter OFF (default) = every moment of the priced day is used (sampled
every N minutes) and the data is selected by ATM IV / VIX / spot RV only; ON = one time of day, as before. Built-in strategies are in engine.py (STRATEGIES);
your own are built on screen ("Custom (build your own)") and saved in custom_strategies.json.

Market filter: keep only the expiries whose ATM IV / India VIX / spot realised volatility were inside a range.
Nearest neighbours (bottom of the page): find the past moments whose ATM IV, VIX and spot RV (optionally inside a
time-of-day window) were closest to today's - or to values you type in - and see what the strategy cost then.
Needs neighbours.py next to this file.
"""
import io
import json
import re
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import (STRATEGIES, TAG_LABELS, Engine, describe, find_datasets, is_two_sided, leg_tags,
                    multi_expiry, needs_far, offset_label, sides_of)
from neighbours import (FEATURES, MARKET_CLOSE, MARKET_OPEN, SpotVol, find_neighbours, k_curve, load_spot_minutes,
                        price_moments, summary, time_slots)

SIDE_COLOR = {"CE": "#1D4ED8", "PE": "#C2410C", "ALL": "#6D28D9"}

st.set_page_config(page_title="Strategy Analyzer", layout="wide")
st.markdown("""
<style>
div[data-testid="stButton"] button { font-variant-numeric: tabular-nums; min-height: 38px; }
.strike-cell { text-align: center; line-height: 1.15; padding-top: 4px; }
.strike-cell b { font-size: 15px; }
.strike-cell span { font-size: 12px; color: #4B5563; }
.atm-row b { background: #FEF3C7; padding: 1px 8px; border-radius: 6px; }
.col-head { text-align: center; font-weight: 700; font-size: 14px; padding: 6px 0; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def get_engine(folder):
    return Engine(folder)


@st.cache_resource(show_spinner=False)
def get_spotvol(folder):
    return SpotVol(load_spot_minutes(get_engine(folder)))


@st.cache_data(show_spinner=False)
def get_prices(folder, dte, slots, tol, spec_json, n_strikes, wing, start, end, near_week="all", far_rule=None,
               far_folder=None, step=None, rv_days=10):
    """Every table cell priced at every moment in `slots` (one slot = one time of day, as before)."""
    eng = get_engine(folder)
    far_eng = get_engine(far_folder) if far_folder else None     # far leg from another data set (e.g. monthly)
    return price_moments(eng, json.loads(spec_json), dte, list(slots), start, end, near_week, n_strikes, wing, step,
                         far_rule, far_eng, get_spotvol(folder), rv_days, tol)


@st.cache_data(show_spinner=False)
def get_intraday(folder, date, expiry, spec_json, side, strike, wing, atm, far_rule=None, far_folder=None, step=None):
    far_eng = get_engine(far_folder) if far_folder else None
    day = get_engine(folder).intraday(date, expiry, json.loads(spec_json), side, strike, wing, atm, far_rule, far_eng,
                                      step)
    if not day.empty:
        day["price"] = -day["price"]          # cash-flow sign: debit negative, credit positive (as everywhere)
    return day


# ---------------------------------------------------------------- custom strategies (saved to a file)
CUSTOM_FILE = Path(__file__).with_name("custom_strategies.json")
CUSTOM_LABEL = "Custom (build your own)"
STRIKE_CHOICES = [offset_label(k) for k in range(10, -11, -1)]
BUILDER_COLS = ["Action", "Lots", "Type", "Strike", "Expiry"]
# builder "Expiry" choices -> leg expiry tag (old saved strategies used "Near" / "Far")
EXPIRY_CHOICES = {"Near week": "near", "Next week": "w1", "Far week (+2)": "w2", "Week +3": "w3",
                  "Chosen far (below)": "far"}
EXPIRY_OLD = {"Near": "near", "Far": "far"}


def load_custom():
    try:
        return json.loads(CUSTOM_FILE.read_text()) if CUSTOM_FILE.exists() else {}
    except Exception:
        return {}


def save_custom(d):
    CUSTOM_FILE.write_text(json.dumps(d, indent=2))


def strike_steps(label):
    label = str(label).replace("−", "-").strip()
    return 0 if label == "ATM" else int(label[3:])


def rows_to_spec(df):
    """Builder table -> strategy spec (distances in points, quantity = ±lots)."""
    legs, about = [], []
    for r in df.dropna(subset=BUILDER_COLS).itertuples(index=False):
        lots = int(r.Lots)
        if lots <= 0:
            continue
        qty = lots if r.Action == "Buy" else -lots
        tag = EXPIRY_CHOICES.get(r.Expiry, EXPIRY_OLD.get(r.Expiry, "near"))
        legs.append([qty, r.Type, strike_steps(r.Strike), tag])
        about.append(f"{r.Action} {lots} {r.Type} {r.Strike} {TAG_LABELS[tag].lower()}")
    return {"legs": legs, "units": "steps", "about": ", ".join(about), "rows": df[BUILDER_COLS].dropna().to_dict("records")}


def default_rows():
    return pd.DataFrame([{"Action": "Buy", "Lots": 1, "Type": "CE", "Strike": "ATM", "Expiry": "Near week"},
                         {"Action": "Buy", "Lots": 1, "Type": "PE", "Strike": "ATM", "Expiry": "Near week"}])


def edit_in_builder(name):
    rows = load_custom().get(name, {}).get("rows")
    df = pd.DataFrame(rows, columns=BUILDER_COLS) if rows else default_rows()
    df["Expiry"] = df["Expiry"].replace({"Near": "Near week", "Far": "Chosen far (below)"})
    st.session_state.builder_df = df
    st.session_state.builder_last = st.session_state.builder_df
    st.session_state.builder_ver = st.session_state.get("builder_ver", 0) + 1
    st.session_state.save_name = name.replace("Saved: ", "")
    st.session_state.strategy = CUSTOM_LABEL


def delete_custom(name):
    d = load_custom()
    d.pop(name, None)
    save_custom(d)
    st.session_state.strategy = list(STRATEGIES)[0]


@st.cache_data(show_spinner=False)
def get_atm_iv(folder, contract, tod, start, end, rv_days=10):
    eng = get_engine(folder)
    d = eng.atm_iv_by_day(contract, tod, start, end)
    d = eng.add_vix(d, tod)
    if not d.empty:
        d["iv_minus_vix"] = d["atm_iv"] - d["vix"]
        d = get_spotvol(folder).add_rv(d, rv_days)
        d["iv_minus_rv"] = d["atm_iv"] - d["rv_nd"]
    return d


@st.cache_data(show_spinner=False)
def get_vix_day(folder, date):
    return get_engine(folder).vix_intraday(date)


# ---------------------------------------------------------------- data sets: underlying + contract
with st.sidebar:
    st.header("Settings")
data_root = str(Path(__file__).with_name("app_data"))      # where build_data.py writes the data sets

datasets = find_datasets(data_root)
if not datasets:
    st.error("No data found yet.")
    st.info("Build the data first:  python build_data.py   (it reads the folders listed in datasets.json) "
            "— then reload this page.")
    st.stop()

h1, h2, h3 = st.columns([2.2, 1, 1])
h1.title("Strategy Analyzer")
h1.caption("Option strategy prices from 1-minute option-chain history")
underlyings = sorted({d["underlying"] for d in datasets}, key=lambda u: (u != "NIFTY", u))
underlying = h2.selectbox("Underlying", underlyings, help="Indices you have built (datasets.json).")
ds_for_u = sorted([d for d in datasets if d["underlying"] == underlying],
                  key=lambda d: (d["contract"] != "Weekly", d["contract"]))
contract = h3.selectbox("Type of contract", [d["contract"] for d in ds_for_u],
                        help="Each type is its own data set (built from its own folder) - nothing is mixed.")
ds = next(d for d in ds_for_u if d["contract"] == contract)
data_dir = ds["path"]

try:
    eng = get_engine(data_dir)
except Exception as e:
    st.error(f"{e}")
    st.info("Build the data first:  python build_data.py  — then reload this page.")
    st.stop()
gap = int(eng.gap)
lot_size = int(ds.get("lot_size", 75))          # only for the ₹ values; set per index in datasets.json
if ds.get("legacy"):
    st.warning("This data was built by an older version (weekly and monthly in one set). Run the new "
               "build_data.py to build separate data sets, then delete the old chain folder in app_data.")

with st.sidebar:
    step = st.selectbox("Table strike step (points)", [gap, gap * 2, gap * 4], index=0, key=f"step_{underlying}",
                        help=f"Distance between the rows of the option-chain table (ATM+1, ATM+2 ...) and between "
                             f"the builder's strikes. {underlying} strikes are listed every {gap} points; choose "
                             f"{gap * 2} to step ATM+1 = ATM+{gap * 2} points.")
    wing = st.selectbox("Wing width (points)", [gap * i for i in (1, 2, 3, 4)], index=0, key=f"wing_{underlying}",
                        help=f"Distance between the legs of the built-in strategies (butterfly wings ...). "
                             f"{underlying} strike gap = {gap}.")
    n_strikes = st.slider("Strikes either side of ATM", 3, 10, 10)
    table_value = st.radio("Price shown in the table", ["Latest expiry", "Average of all expiries", "Median"],
                           help="The chart always shows every past expiry.")
    rv_days = st.selectbox("Realised vol window (trading days)", [5, 10, 20, 30], index=1,
                           help="Spot realised volatility (RV) = close-to-close volatility of the last N days, the "
                                "last return running from yesterday's close to the spot at your time. Annualised %, "
                                "like IV. 'RV intraday' = volatility of today's 1-minute spot moves up to your time.")

if eng.meta:
    st.sidebar.caption(f"{ds['label']}: {eng.meta.get('first_day')} → {eng.meta.get('last_day')} · "
                       f"{eng.meta.get('trading_days')} days · {eng.meta.get('expiries')} expiries")
if eng.has_vix:
    vd = eng.vix_daily.index
    st.sidebar.caption(f"India VIX: {vd.min():%d %b %Y} → {vd.max():%d %b %Y} · "
                       + ("1-minute data" if eng.has_vix_minute else "daily data (VIX = that day's close)"))
else:
    st.sidebar.caption("India VIX: no data — add files to the vix folder or run "
                       "`python build_data.py --vix-download`")

# ---------------------------------------------------------------- period filter
with st.sidebar:
    st.subheader("Period")
    first_e, last_e = eng.first_expiry.date(), eng.last_expiry.date()
    preset = st.selectbox("Expiries to include",
                          ["All data", "Last 3 months", "Last 6 months", "Last 12 months", "Custom range"],
                          help="Only expiries in this period are used in the table, chart and downloads.")
    if preset == "Custom range":
        rng = st.date_input("Expiries from / to", value=(first_e, last_e),
                            min_value=first_e, max_value=last_e, format="DD-MM-YYYY")
        if not isinstance(rng, (tuple, list)) or len(rng) != 2:
            st.info("Pick an end date too.")
            st.stop()
        p_start, p_end = rng
    elif preset == "All data":
        p_start, p_end = first_e, last_e
    else:
        months = int(preset.split()[1])
        p_start = max(first_e, (pd.Timestamp(last_e) - pd.DateOffset(months=months) + pd.Timedelta(days=1)).date())
        p_end = last_e
    st.caption(f"Using expiries {p_start:%d %b %Y} → {p_end:%d %b %Y}")

# ---------------------------------------------------------------- selections
WEEK_OPTS = {"All weeks": "all", "1st week": "1", "2nd week": "2", "3rd week": "3", "4th week": "4",
             "5th week": "5", "Last week of month": "last"}
c0, c1, c3, c4 = st.columns([1.4, 1, 1, 1.2])
custom = load_custom()
options = list(STRATEGIES) + [f"Saved: {n}" for n in custom] + [CUSTOM_LABEL]
if st.session_state.get("strategy") not in options:
    st.session_state.strategy = options[0]
strategy = c0.selectbox("Strategy", options, key="strategy",
                        help="Built-in strategies, your saved ones, or build your own legs.")
near_week_lbl = c4.selectbox("Near expiry: week of month", list(WEEK_OPTS),
                             help="Use only expiries that are the 1st / 2nd / ... / last expiry of their month.")
near_week = WEEK_OPTS[near_week_lbl]

# ---- the strategy's legs: built-in, saved, or built here
if strategy == CUSTOM_LABEL:
    with st.container(border=True):
        st.markdown(f"**Build your strategy** — one row per leg (strike steps of {step} points). "
                    "Strike is relative to the centre strike of each "
                    "table row (ATM row = ATM). **Expiry**: *Near week* = the expiry picked by Days to expiry; "
                    "*Next week* / *Far week (+2)* / *Week +3* = the 1st / 2nd / 3rd expiry after it in the same data; "
                    "*Chosen far* = the far expiry you set below (week of a month, or another data set). "
                    "Add rows with the + at the bottom of the table; delete by selecting a row and pressing Delete.")
        ed_key = f"builder_{st.session_state.get('builder_ver', 0)}"
        if "builder_df" not in st.session_state:
            st.session_state.builder_df = default_rows()
        elif ed_key not in st.session_state and "builder_last" in st.session_state:
            st.session_state.builder_df = st.session_state.builder_last      # coming back: keep your legs
        if "Expiry" in st.session_state.builder_df:
            st.session_state.builder_df["Expiry"] = st.session_state.builder_df["Expiry"].replace(
                {"Near": "Near week", "Far": "Chosen far (below)"})
        edited = st.data_editor(
            st.session_state.builder_df, num_rows="dynamic", width="stretch", hide_index=True, key=ed_key,
            column_config={
                "Action": st.column_config.SelectboxColumn("Buy / Sell", options=["Buy", "Sell"], required=True, default="Buy"),
                "Lots": st.column_config.NumberColumn("Lots", min_value=1, max_value=100, step=1, required=True, default=1),
                "Type": st.column_config.SelectboxColumn("CE / PE", options=["CE", "PE"], required=True, default="CE"),
                "Strike": st.column_config.SelectboxColumn("Strike", options=STRIKE_CHOICES, required=True, default="ATM"),
                "Expiry": st.column_config.SelectboxColumn("Expiry", options=list(EXPIRY_CHOICES), required=True,
                                                           default="Near week"),
            })
        st.session_state.builder_last = edited
        spec = rows_to_spec(edited)
        if not spec["legs"]:
            st.warning("Add at least one complete leg.")
            st.stop()
        s1, s2 = st.columns([3, 1])
        save_as = s1.text_input("Save as (name)", key="save_name", placeholder="e.g. My 1-3-2 ratio")
        if s2.button("Save strategy", width="stretch", disabled=not save_as.strip()):
            name = re.sub(r"\s+", " ", save_as.strip())
            custom[name] = spec
            save_custom(custom)
            st.success(f"Saved — it is now in the Strategy list as 'Saved: {name}'.")
    strategy_name = "Custom"
elif strategy.startswith("Saved: "):
    spec = custom[strategy[len("Saved: "):]]
    strategy_name = strategy[len("Saved: "):]
    with st.expander(f"Legs of '{strategy_name}'", expanded=False):
        st.dataframe(pd.DataFrame(spec.get("rows", [])), hide_index=True, width="stretch")
        e1, e2 = st.columns(2)
        e1.button("Edit in builder", on_click=edit_in_builder, args=(strategy[len("Saved: "):],), width="stretch")
        e2.button("Delete this strategy", on_click=delete_custom, args=(strategy[len("Saved: "):],), width="stretch")
else:
    spec = STRATEGIES[strategy]
    strategy_name = strategy
spec_json = json.dumps(spec, sort_keys=True, default=str)

# ---- calendar strategies: you choose the far leg's expiry
far_rule, far_text, far_folder = None, "", None
if needs_far(spec):
    other = [d for d in ds_for_u if d["id"] != ds["id"]]
    if other:
        src_opts = {f"Same data ({contract})": None, **{f"{d['label']} data": d["path"] for d in other}}
        far_src = st.selectbox("Far leg data", list(src_opts),
                               help="Where the far legs' prices come from. The data sets stay separate; "
                                    "this only combines them for this strategy.")
        far_folder = src_opts[far_src]
    f0, f1, f2 = st.columns([1.4, 1, 1])
    how = f0.radio("Far leg expiry", ["Week of a month", "Weeks after near expiry"], horizontal=True,
                   help="Which later expiry the far legs (next-month legs) use.")
    if how == "Week of a month":
        MONTHS = {"Same month": 0, "Next month": 1, "2 months ahead": 2, "3 months ahead": 3}
        m_lbl = f1.selectbox("Far leg month", list(MONTHS), index=1)
        w_lbl = f2.selectbox("Far leg week", [k for k in WEEK_OPTS if k != "All weeks"], index=5)
        far_rule = ("week_month", MONTHS[m_lbl], WEEK_OPTS[w_lbl])
        far_text = f"{w_lbl.replace(' of month', '')} expiry of {m_lbl.lower()}"
    else:
        n = f1.number_input("Weeks after near expiry", min_value=1, max_value=12, value=1, step=1)
        far_rule = ("weeks_after", int(n))
        far_text = f"expiry {int(n)} week{'s' if n != 1 else ''} after the near expiry"

dte_avail = eng.dte_options("All", p_start, p_end, near_week)
max_dte = int(dte_avail.index.max()) if len(dte_avail) else 0
dte = c1.number_input("Days to expiry", min_value=0, max_value=max(max_dte, 0),
                      value=min(2, max_dte), step=1, help="Trading days before expiry; 0 = expiry day.")
time_on = c3.toggle("Time-of-day filter", value=False, key="time_on",
                    help="OFF: use every moment of the priced day (09:15 → 15:30, sampled every N minutes) - prices "
                         "are selected only by the IV / VIX / spot RV filters. ON: use one time of day.")
if time_on:
    tod_t = c3.time_input("Time of day", value=time(11, 30), step=60, label_visibility="collapsed")
    tod = tod_t.hour * 60 + tod_t.minute
    slots, slot_tol = (tod,), 10_000                      # last minute <= that time (the original behaviour)
    time_txt, time_tag = f"{tod_t:%H:%M}", f"{tod_t:%H%M}"
else:
    every = c3.selectbox("Sample every (min)", [5, 10, 15, 30, 60], index=2, key="every",
                         label_visibility="collapsed", format_func=lambda m: f"whole day · every {m} min",
                         help="Moments used per day. Smaller = more data, slower first load (cached afterwards).")
    tod_t, tod = time(15, 30), MARKET_CLOSE                # reference only (ATM IV tab, typed targets)
    slots, slot_tol = tuple(time_slots(MARKET_OPEN, MARKET_CLOSE, every)), every
    time_txt, time_tag = f"whole day (every {every} min)", f"allday{every}m"
n_exp = int(dte_avail.get(dte, 0))
dte_text = "expiry day" if dte == 0 else f"{dte} day{'s' if dte != 1 else ''} to expiry"
st.caption(f"**{strategy_name}**: {spec.get('about', '')}{'' if spec.get('units') == 'points' else f' · wing {wing}'} · "
           f"{contract} expiries{'' if near_week == 'all' else ' (' + near_week_lbl.lower() + ')'} {p_start:%d %b %Y} → {p_end:%d %b %Y} · {dte_text} · {time_txt} · {n_exp} expiries have data · "
           f"negative price = net debit (you pay), positive = net credit (you receive)")

if time_on and not (time(9, 15) <= tod_t <= time(15, 30)):
    st.warning("Pick a time between 09:15 and 15:30.")
    st.stop()
if not len(dte_avail):
    st.warning(f"No {contract.lower()} expiries in {p_start:%d %b %Y} → {p_end:%d %b %Y}. "
               "Widen the period or choose the other contract type.")
    st.stop()

with st.spinner("Loading prices ..." if time_on else f"Pricing every {every} minutes of every priced day (first time only) ..."):
    prices = get_prices(data_dir, int(dte), slots, slot_tol, spec_json, n_strikes, wing, p_start, p_end,
                        near_week, far_rule, far_folder, step, rv_days)

if prices.empty:
    st.warning(f"No {contract.lower()} expiries have data at {dte_text} ({time_txt}). "
               f"Available days to expiry: {', '.join(map(str, dte_avail.index.tolist())) or 'none'}.")
    st.stop()

n_legs = len(spec["legs"])
strategy = strategy_name                      # display name from here on
if multi_expiry(spec):
    n_near = prices["expiry"].nunique()
    for tag in [t for t in leg_tags(spec) if t != "near"]:
        col = f"exp_{tag}"
        lbl = far_text if tag == "far" else TAG_LABELS[tag].lower()
        have = prices.dropna(subset=[col]) if col in prices else prices.iloc[0:0]
        if have.empty:
            last = prices.sort_values("date").iloc[-1]
            on_day = eng.expiries_on(last["date"])
            on_txt = ", ".join(f"{e:%d %b %Y}" for e in on_day) or "none"
            if tag != "far":
                n = int(tag[1:])
                after = [e for e in eng.expiries["expiry"] if e > last["expiry"]]
                want = f"{after[n - 1]:%d %b %Y}" if len(after) >= n else "a later expiry"
                why = (f"On {last['date']:%d %b %Y} (near expiry {last['expiry']:%d %b %Y}) your {ds['label']} data has "
                       f"only these expiries: **{on_txt}** - the {TAG_LABELS[tag].lower()} expiry ({want}) is not in "
                       f"that day's file. ")
            else:
                why = (f"On {last['date']:%d %b %Y} the far-leg data has no expiry matching **{far_text}**. ")
            st.warning(f"No prices for the **{TAG_LABELS[tag]}** legs. " + why +
                       "Calendar legs are priced from the SAME day's file, so each day's file must contain the "
                       "option chain of every expiry you use (e.g. this week AND next week). Run "
                       "`python build_data.py --inspect` to see which expiries your files hold."
                       + (" For a monthly far leg, set *Far leg data* to the Monthly data set." if tag == "far" else ""))
        else:
            st.caption(f"**{TAG_LABELS[tag]}** legs{' (' + lbl + ')' if tag == 'far' else ''}: e.g. near {have['expiry'].iloc[-1]:%d %b %Y} → "
                       f"{have[col].iloc[-1]:%d %b %Y} · {have['expiry'].nunique()} of {n_near} near expiries have data.")
sides = sides_of(spec)
two_sided = is_two_sided(spec)

# ---------------------------------------------------------------- market filter: ATM IV, VIX, spot RV (at your time)
IV_COLS = {"ATM IV (CE+PE average)": "atm_iv", "ATM CE IV": "atm_ce_iv", "ATM PE IV": "atm_pe_iv"}
RV_COLS = {f"RV {rv_days}-day (close-to-close)": "rv_nd", "RV intraday (1-min, since open)": "rv_intra"}
iv_filter, iv_lo, iv_hi, iv_col = "Off", None, None, None
prices_all = prices                               # unfiltered - the nearest-neighbour section starts from this
n_all = prices["expiry"].nunique()
filter_notes = []
WHEN = "at your time of day" if time_on else "at that moment"


def moments(df):
    """Number of priced moments (date + minute) - one per expiry when the time filter is on."""
    return len(df.drop_duplicates(["expiry", "tod"]))


def range_rows(df, col, label, unit, cols, key):
    """From / to inputs for one column (default = the data range); returns (filtered df, lo, hi) or None."""
    vals = df.drop_duplicates(["date", "expiry", "tod"])[col].dropna()
    if vals.empty:
        cols[3].warning(f"No {label} in the data for these expiries - this filter is not applied.")
        return None
    lo_def, hi_def = float(np.floor(vals.min())), float(np.ceil(vals.max()))
    k_lo, k_hi = f"{key}_lo_{col}", f"{key}_hi_{col}"
    st.session_state.setdefault(k_lo, lo_def)
    st.session_state.setdefault(k_hi, hi_def)
    lo = cols[1].number_input(f"{label} from{unit}", min_value=0.0, max_value=500.0, step=0.5, key=k_lo, format="%.1f")
    hi = cols[2].number_input(f"{label} to{unit}", min_value=0.0, max_value=500.0, step=0.5, key=k_hi, format="%.1f")
    before = moments(df)
    out = df[(df[col] >= lo) & (df[col] <= hi)]
    cols[3].markdown(f"<div style='padding-top:30px;font-size:14px'>{label} {lo:.1f} – {hi:.1f}: "
                     f"<b>{moments(out):,} of {before:,}</b> {'expiries' if time_on else 'moments'} kept "
                     f"<span style='color:#4B5563'>(data range {vals.min():.1f} – {vals.max():.1f})</span></div>",
                     unsafe_allow_html=True)
    return out, lo, hi


with st.container(border=True):
    st.markdown("**Market filter** — keep only the " + ("expiries whose IV / VIX / spot realised volatility, at your "
                "time of day on the priced day, were" if time_on else "moments (any time of the priced day) when ATM "
                "IV / VIX / spot realised volatility were") + " inside the ranges. The table, chart, statistics and "
                "downloads use what is kept. Filters combine (all must hold).")
    # ---- ATM IV
    v = st.columns([1.4, 1, 1, 2.2])
    iv_filter = v[0].selectbox("IV filter", ["Off"] + list(IV_COLS), key="iv_filter",
                               help=f"ATM IV {WHEN} on the priced day.")
    if iv_filter != "Off":
        iv_col = IV_COLS[iv_filter]
        r = range_rows(prices, iv_col, "IV", " (%)", v, "iv")
        if r is None:
            iv_filter = "Off"
        else:
            prices, iv_lo, iv_hi = r
            filter_notes.append(f"{iv_filter} {iv_lo:.1f}–{iv_hi:.1f}%")
    # ---- India VIX
    x = st.columns([1.4, 1, 1, 2.2])
    vix_filter = x[0].selectbox("VIX filter", ["Off", "India VIX"], key="vix_filter", disabled=not eng.has_vix,
                                help=f"{f'India VIX {WHEN} (1-minute data).' if eng.has_vix_minute else 'India VIX close of the priced day (daily data - the same value for every moment of the day).'}")
    vix_lo = vix_hi = None
    if vix_filter != "Off":
        r = range_rows(prices, "vix", "VIX", "", x, "vixf")
        if r is not None:
            prices, vix_lo, vix_hi = r
            filter_notes.append(f"VIX {vix_lo:.1f}–{vix_hi:.1f}")
        else:
            vix_filter = "Off"
    # ---- spot realised volatility
    y = st.columns([1.4, 1, 1, 2.2])
    rv_filter = y[0].selectbox("Spot RV filter", ["Off"] + list(RV_COLS), key="rv_filter",
                               help="Realised volatility of the spot (annualised %). Window set in the sidebar.")
    rv_lo = rv_hi = rv_col = None
    if rv_filter != "Off":
        rv_col = RV_COLS[rv_filter]
        r = range_rows(prices, rv_col, "RV", " (%)", y, "rvf")
        if r is not None:
            prices, rv_lo, rv_hi = r
            filter_notes.append(f"{rv_filter.split(' (')[0]} {rv_lo:.1f}–{rv_hi:.1f}%")
        else:
            rv_filter = "Off"
    if filter_notes:
        if time_on:
            st.markdown(f"**{prices['expiry'].nunique()} of {n_all}** expiries pass all filters at {time_txt}.")
        else:
            st.markdown(f"**{moments(prices):,} of {moments(prices_all):,}** moments pass all filters, from "
                        f"**{prices['expiry'].nunique()} of {n_all}** expiries ({time_txt}).")
        if prices.empty:
            st.warning("Nothing passes the market filter. Widen a range or switch a filter off.")
            st.stop()
    else:
        st.caption("All filters off - all " + ("expiries" if time_on else f"moments ({time_txt})") + " are used.")
iv_note = (" · " + " · ".join(filter_notes)) if filter_notes else ""

# ---------------------------------------------------------------- table values
latest_exp = prices["expiry"].max()
lt = prices[prices["expiry"] == latest_exp]
last_moment = lt[lt["tod"] == lt["tod"].max()]
if table_value == "Latest expiry":
    tbl = lt.groupby(["side", "offset"], as_index=False)["price"].mean()
    if time_on:
        table_note = (f"Prices for expiry {latest_exp:%d %b %Y} (priced {lt['date'].iloc[0]:%d %b} "
                      f"{lt['time'].iloc[0]}), ATM {lt['atm'].iloc[0]:,.0f}")
    else:
        table_note = (f"Average over the {lt['tod'].nunique()} moments of expiry {latest_exp:%d %b %Y} "
                      f"(priced {lt['date'].iloc[0]:%d %b}){iv_note}; strikes shown = last moment "
                      f"({last_moment['time'].iloc[0]}, ATM {last_moment['atm'].iloc[0]:,.0f})")
else:
    agg = "mean" if table_value.startswith("Average") else "median"
    tbl = prices.groupby(["side", "offset"], as_index=False)["price"].agg(agg)
    table_note = (f"{table_value.split(' of')[0]} across {prices['expiry'].nunique()} expiries"
                  + ("" if time_on else f" ({moments(prices):,} moments, {time_txt})") + iv_note)
val = {(r.side, r.offset): r.price for r in tbl.itertuples()}
strike_of = last_moment.drop_duplicates("offset").set_index("offset")["strike"].to_dict()

# selection (side, offset) - reset if it doesn't fit the current strategy / strike range
sel = st.session_state.get("sel", (sides[-1], 0))
if sel[0] not in sides or abs(sel[1]) > n_strikes:
    sel = (sides[-1], 0)
st.session_state.sel = sel
sel_side, sel_off = sel


def pick(side, k):
    st.session_state.sel = (side, k)


def fmt(v):
    return "–" if pd.isna(v) else f"{v:,.2f}"


def side_name(side):
    return "" if side == "ALL" else f" {side}"


left, right = st.columns([1, 1.75], gap="large")

# ---------------------------------------------------------------- left: chain table
with left:
    if two_sided:
        hc = st.columns(3)
        hc[0].markdown(f"<div class='col-head' style='color:{SIDE_COLOR['PE']}'>{strategy} PE</div>",
                       unsafe_allow_html=True)
        hc[1].markdown("<div class='col-head'>Strike</div>", unsafe_allow_html=True)
        hc[2].markdown(f"<div class='col-head' style='color:{SIDE_COLOR['CE']}'>{strategy} CE</div>",
                       unsafe_allow_html=True)
    else:
        hc = st.columns([1, 1.4])
        hc[0].markdown("<div class='col-head'>Strike</div>", unsafe_allow_html=True)
        hc[1].markdown(f"<div class='col-head' style='color:{SIDE_COLOR['ALL']}'>{strategy}</div>",
                       unsafe_allow_html=True)

    with st.container(height=640):
        for k in range(n_strikes, -n_strikes - 1, -1):
            strike_txt = f"{strike_of[k]:,.0f}" if k in strike_of else ""
            strike_html = (f"<div class='strike-cell {'atm-row' if k == 0 else ''}'><b>{offset_label(k)}</b>"
                           f"<br><span>{strike_txt}</span></div>")
            if two_sided:
                rc = st.columns(3)
                cells = [(rc[0], "PE"), (rc[2], "CE")]
                rc[1].markdown(strike_html, unsafe_allow_html=True)
            else:
                rc = st.columns([1, 1.4])
                cells = [(rc[1], "ALL")]
                rc[0].markdown(strike_html, unsafe_allow_html=True)
            for col, side in cells:
                col.button(fmt(val.get((side, k))), key=f"{side}{k}", on_click=pick, args=(side, k),
                           type="primary" if (sel_side, sel_off) == (side, k) else "secondary",
                           width="stretch", help=f"{strategy}{side_name(side)} {offset_label(k)}")
    st.caption(f"{table_note}. Click any price to see its history.")

# ---------------------------------------------------------------- right: history, ATM IV, statistics
IV_COLOR = "#059669"
VIX_COLOR = "#DB2777"
RV_COLOR = "#B45309"
VIX_NOTE = "VIX at your time of day (1-minute data)" if eng.has_vix_minute else "VIX = that day's close (daily data)"


def pct(v):
    return "–" if pd.isna(v) else f"{v:.2f}%"


def num_fmt(df):
    return df.style.format(lambda v: "–" if pd.isna(v) else (f"{v:,.0f}" if float(v).is_integer() and abs(v) > 999 else f"{v:,.2f}"))


with right:
    s = (prices[(prices["side"] == sel_side) & (prices["offset"] == sel_off)]
         .dropna(subset=["price"]).sort_values(["expiry", "tod"]).reset_index(drop=True))
    multi = not time_on                       # several moments per expiry
    color = SIDE_COLOR[sel_side]
    st.subheader(f"{strategy}{side_name(sel_side)} · {offset_label(sel_off)}")
    if not s.empty:
        st.caption(f"{s['formula'].iloc[-1]} (latest) · {dte_text} · {time_txt}{iv_note} · {contract} expiries · "
                   f"{len(s):,} {'moments from ' + str(s['expiry'].nunique()) + ' expiries' if multi else 'points'} · "
                   "strikes from the ATM at that moment")
    if not eng.has_iv:
        st.info("IV is not in the built data. Run build_data.py again (delete app_data first) to add ATM IV.")

    tab_hist, tab_iv, tab_stats = st.tabs(["Price history", "ATM IV by day", "Statistics (describe)"])

    # ============================== tab 1: price history
    with tab_hist:
        if s.empty:
            st.info("No prices for this strategy at the selected days to expiry / time / filters "
                    "(a leg's strike may be missing from the data).")
        else:
            m = st.columns(4)
            m[0].metric("Latest", f"{s['price'].iloc[-1]:,.2f}", help=f"{s['date'].iloc[-1]:%d %b %Y} {s['time'].iloc[-1]}")
            m[1].metric("Average", f"{s['price'].mean():,.2f}")
            m[2].metric("Lowest", f"{s['price'].min():,.2f}")
            m[3].metric("Highest", f"{s['price'].max():,.2f}")
            m2 = st.columns(4)
            m2[0].metric("ATM IV (latest)", pct(s["atm_iv"].iloc[-1]))
            m2[1].metric("VIX (latest)", "–" if pd.isna(s["vix"].iloc[-1]) else f"{s['vix'].iloc[-1]:.2f}", help=VIX_NOTE)
            m2[2].metric(f"Latest ₹ (lot {lot_size})", f"₹{s['price'].iloc[-1] * lot_size:,.0f}")
            m2[3].metric("Average ₹", f"₹{s['price'].mean() * lot_size:,.0f}")

            st.caption(f"₹ at lot size {lot_size}: lowest ₹{s['price'].min() * lot_size:,.0f} · "
                       f"highest ₹{s['price'].max() * lot_size:,.0f}  (negative = you pay, positive = you receive)")
            t1, t2, t3 = st.columns(3)
            show_iv = t1.toggle("Show ATM IV on the chart", value=eng.has_iv, disabled=not eng.has_iv)
            show_vix = t2.toggle("Show India VIX on the chart", value=eng.has_vix, disabled=not eng.has_vix)
            show_rv = t3.toggle(f"Show spot RV {rv_days}d on the chart", value=False,
                                disabled=not s["rv_nd"].notna().any())
            legs_txt = s.apply(lambda r: "<br>".join(f"{r[f'leg{i}']} @ {r[f'leg{i}_price']:,.2f}"
                                                     for i in range(1, n_legs + 1)), axis=1)
            iv_txt = s.apply(lambda r: "–" if pd.isna(r["atm_iv"]) else
                             f"{r['atm_iv']:.2f}% (CE {r['atm_ce_iv']:.2f} / PE {r['atm_pe_iv']:.2f})", axis=1)
            vix_txt = s.apply(lambda r: "–" if pd.isna(r["vix"]) else
                              f"{r['vix']:.2f} (day O {r['vix_open']:.2f} H {r['vix_high']:.2f} L {r['vix_low']:.2f} C {r['vix_close']:.2f})",
                              axis=1)
            rv_txt = s.apply(lambda r: f"{'–' if pd.isna(r['rv_nd']) else format(r['rv_nd'], '.2f') + '%'} "
                                       f"(intraday {'–' if pd.isna(r['rv_intra']) else format(r['rv_intra'], '.2f') + '%'})",
                             axis=1)
            custom = list(zip(s["date"].dt.strftime("%d %b %Y"), s["time"], s["spot"], legs_txt, iv_txt, vix_txt,
                              rv_txt))
            hover = ("<b>Expiry %{x|%d %b %Y}</b><br>Priced %{customdata[0]} %{customdata[1]}"
                     "<br>Spot %{customdata[2]:,.2f}<br>ATM IV %{customdata[4]}<br>VIX %{customdata[5]}"
                     f"<br>Spot RV {rv_days}d %{{customdata[6]}}"
                     "<br>%{customdata[3]}"
                     f"<br><b>{strategy} %{{y:.2f}}</b><extra></extra>")
            # one line point per expiry: the price itself (time filter on) or the average of its moments (off)
            pe = (s.groupby("expiry", as_index=False)
                   .agg(price=("price", "mean"), lo=("price", "min"), hi=("price", "max"), n=("price", "size"),
                        atm_iv=("atm_iv", "mean"), vix=("vix", "mean"), rv_nd=("rv_nd", "mean")))
            fig = go.Figure()
            if multi:
                fig.add_trace(go.Scatter(
                    x=s["expiry"], y=s["price"], mode="markers", name="each moment",
                    marker=dict(size=5, color=color, opacity=0.25), customdata=custom, hovertemplate=hover))
                fig.add_trace(go.Scatter(
                    x=pe["expiry"], y=pe["price"], mode="lines+markers", name=f"{strategy} (average per expiry)",
                    line=dict(color=color, width=2.5), marker=dict(size=8, color="white", line=dict(color=color, width=2)),
                    customdata=pe[["n", "lo", "hi"]].values,
                    hovertemplate=("<b>Expiry %{x|%d %b %Y}</b><br>average of %{customdata[0]} moments: %{y:.2f}"
                                   "<br>low %{customdata[1]:.2f} · high %{customdata[2]:.2f}<extra></extra>")))
            else:
                fig.add_trace(go.Scatter(
                    x=s["expiry"], y=s["price"], mode="lines+markers", name=strategy,
                    line=dict(color=color, width=2.5), marker=dict(size=8, color="white", line=dict(color=color, width=2)),
                    customdata=custom, hovertemplate=hover))
            if show_iv and pe["atm_iv"].notna().any():
                fig.add_trace(go.Scatter(x=pe["expiry"], y=pe["atm_iv"], mode="lines+markers",
                                         name="ATM IV (%)" + (" avg" if multi else ""),
                                         yaxis="y2", line=dict(color=IV_COLOR, width=1.5, dash="dot"),
                                         marker=dict(size=5, color=IV_COLOR), hoverinfo="skip"))
            if show_vix and pe["vix"].notna().any():
                fig.add_trace(go.Scatter(x=pe["expiry"], y=pe["vix"], mode="lines+markers",
                                         name="India VIX" + (" avg" if multi else ""),
                                         yaxis="y2", line=dict(color=VIX_COLOR, width=1.5, dash="dash"),
                                         marker=dict(size=5, color=VIX_COLOR), hoverinfo="skip"))
            if show_rv and pe["rv_nd"].notna().any():
                fig.add_trace(go.Scatter(x=pe["expiry"], y=pe["rv_nd"], mode="lines+markers",
                                         name=f"Spot RV {rv_days}d (%)" + (" avg" if multi else ""),
                                         yaxis="y2", line=dict(color=RV_COLOR, width=1.5, dash="dashdot"),
                                         marker=dict(size=5, color=RV_COLOR), hoverinfo="skip"))
            if iv_filter != "Off" and show_iv:
                fig.add_hrect(y0=iv_lo, y1=iv_hi, yref="y2", fillcolor=IV_COLOR, opacity=0.07, line_width=0)
            fig.add_hline(y=s["price"].mean(), line=dict(color="#9CA3AF", dash="dot", width=1),
                          annotation_text="average", annotation_position="top left")
            if (s["price"] < 0).any():
                fig.add_hline(y=0, line=dict(color="#111827", width=1))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                              hoverlabel=dict(bgcolor="#111827", font_color="white"),
                              legend=dict(orientation="h", y=1.08, x=0),
                              xaxis=dict(title="Expiry (months)", tickformat="%b %Y", showgrid=False),
                              yaxis=dict(title="Strategy price (pts)", gridcolor="#E5E7EB"),
                              yaxis2=dict(title="ATM IV % / VIX / RV %", overlaying="y", side="right", showgrid=False))
            st.plotly_chart(fig, width="stretch")

            # ---- one expiry in detail: the strategy and ATM IV through that day
            with st.expander("See one expiry through the day (price, ATM IV, statistics)"):
                one = s.drop_duplicates("expiry", keep="last") if multi else s       # strikes of the last moment
                opts = {f"{r.expiry:%d %b %Y} (priced {r.date:%d %b}"
                        + (f", strikes as at {r.time})" if multi else ")"): r for r in one.itertuples()}
                choice = st.selectbox("Expiry", list(opts)[::-1])
                r = opts[choice]
                day = get_intraday(data_dir, r.date, r.expiry, spec_json, sel_side, float(r.strike), wing, float(r.atm),
                                   far_rule, far_folder, step)
                if day.empty:
                    st.info("No minute data for these strikes on that day.")
                else:
                    f2 = go.Figure(go.Scatter(x=day["time"], y=day["price"], mode="lines", name=strategy,
                                              line=dict(color=color, width=2), customdata=day[["spot"]].values,
                                              hovertemplate="%{x}  price %{y:.2f}  spot %{customdata[0]:,.2f}<extra></extra>"))
                    if "atm_iv" in day and day["atm_iv"].notna().any():
                        f2.add_trace(go.Scatter(x=day["time"], y=day["atm_iv"], mode="lines", yaxis="y2",
                                                name=f"ATM IV % ({r.atm:,.0f})", line=dict(color=IV_COLOR, width=1.5, dash="dot"),
                                                hovertemplate="%{x}  ATM IV %{y:.2f}%<extra></extra>"))
                    vday = get_vix_day(data_dir, r.date)
                    if not vday.empty:
                        day = day.merge(vday, on="time", how="left")
                        day["vix"] = day["vix"].ffill()
                        f2.add_trace(go.Scatter(x=day["time"], y=day["vix"], mode="lines", yaxis="y2", name="India VIX",
                                                line=dict(color=VIX_COLOR, width=1.5, dash="dash"),
                                                hovertemplate="%{x}  VIX %{y:.2f}<extra></extra>"))
                    f2.add_vline(x=r.time, line=dict(color="#9CA3AF", dash="dot"))
                    f2.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                                     legend=dict(orientation="h", y=1.12, x=0),
                                     title=dict(text=f"{r.date:%d %b %Y} · {r.formula} (strikes fixed)", font=dict(size=13)),
                                     xaxis=dict(nticks=10, showgrid=False), yaxis=dict(gridcolor="#E5E7EB"),
                                     yaxis2=dict(title="ATM IV % / VIX", overlaying="y", side="right",
                                                 showgrid=False))
                    st.plotly_chart(f2, width="stretch")
                    d1, d2, d3 = st.columns(3)
                    d1.metric("At open", f"{day['price'].iloc[0]:,.2f}", help=f"{day['time'].iloc[0]}")
                    d2.metric(f"At {r.time}", f"{r.price:,.2f}")
                    d3.metric("At close", f"{day['price'].iloc[-1]:,.2f}", help=f"{day['time'].iloc[-1]}")
                    e1, e2, e3, e4 = st.columns(4)
                    if "atm_iv" in day and day["atm_iv"].notna().any():
                        e1.metric("ATM IV open", f"{day['atm_iv'].dropna().iloc[0]:.2f}%")
                        e2.metric("ATM IV close", f"{day['atm_iv'].dropna().iloc[-1]:.2f}%")
                    if pd.notna(r.vix_close):
                        e3.metric("VIX open", f"{r.vix_open:.2f}")
                        e4.metric("VIX close", f"{r.vix_close:.2f}", help=f"High {r.vix_high:.2f} · Low {r.vix_low:.2f}")
                    st.markdown("**That day, minute by minute (describe)**")
                    st.dataframe(num_fmt(describe(day, {"Strategy price": "price", "ATM IV %": "atm_iv",
                                                        "ATM CE IV %": "atm_ce_iv", "ATM PE IV %": "atm_pe_iv",
                                                        "India VIX": "vix", "Spot": "spot"})), width="stretch")

            # ---- downloads
            leg_cols = [c for i in range(1, n_legs + 1) for c in (f"leg{i}", f"leg{i}_price")]
            exp_cols = [c for c in s.columns if c.startswith("exp_")]
            table = s[["expiry"] + exp_cols + [ "date", "time", "spot", "atm", "atm_ce_iv", "atm_pe_iv", "atm_iv", "vix",
                       "vix_open", "vix_high", "vix_low", "vix_close", "rv_nd", "rv_intra", "strike"]
                      + leg_cols + ["price"]].copy()
            table.columns = (["Expiry"] + [f"{TAG_LABELS[c[4:]]} expiry" for c in exp_cols] + [ "Priced on", "Time", "Spot", "ATM", "ATM CE IV %", "ATM PE IV %", "ATM IV %",
                              "VIX", "VIX open", "VIX high", "VIX low", "VIX close", f"Spot RV {rv_days}d %",
                              "Spot RV intraday %", "Centre strike"]
                             + [h for i in range(1, n_legs + 1) for h in (f"Leg {i}", f"Leg {i} price")]
                             + [strategy])
            table[f"₹ value (lot {lot_size})"] = table[strategy] * lot_size
            tag = f"{strategy.replace(' ', '_')}{side_name(sel_side).strip()}_{offset_label(sel_off)}_dte{dte}_{time_tag}"
            b1, b2 = st.columns(2)
            b1.download_button("Download this history (CSV)", table.to_csv(index=False).encode(),
                               file_name=f"{tag}.csv", width="stretch")
            xl = io.BytesIO()
            with pd.ExcelWriter(xl, engine="openpyxl") as w:
                table.to_excel(w, sheet_name="This strategy", index=False)
                describe(s, {strategy: "price", "ATM IV %": "atm_iv", "India VIX": "vix", f"Spot RV {rv_days}d %": "rv_nd",
                             "Spot RV intraday %": "rv_intra", "Spot": "spot"}).to_excel(w, sheet_name="Statistics")
                allv = prices.pivot_table(index="expiry", columns=["side", "offset"], values="price")
                allv.columns = [f"{'' if sd == 'ALL' else sd + ' '}{offset_label(o)}" for sd, o in allv.columns]
                allv.to_excel(w, sheet_name="All strikes")
            b2.download_button("Download all (Excel)", xl.getvalue(),
                               file_name=f"{strategy.replace(' ', '_')}_dte{dte}_{time_tag}_{underlying.lower()}_{contract.lower()}.xlsx",
                               width="stretch")

    # ============================== tab 2: ATM IV by day
    with tab_iv:
        if not eng.has_iv:
            st.info("Rebuild the data to see ATM IV.")
        else:
            if time_on:
                iv_t = tod_t
            else:
                iv_t = st.time_input("ATM IV by day at", value=time(11, 30), step=300, key="iv_tab_time",
                                     help="This tab shows one value per trading day, so it needs a time of day.")
            iv_tod = iv_t.hour * 60 + iv_t.minute
            ivd = get_atm_iv(data_dir, "All", iv_tod, p_start, p_end, rv_days)
            if ivd.empty or ivd["atm_iv"].notna().sum() == 0:
                st.info("No ATM IV in this period.")
            else:
                st.caption(f"ATM IV on every trading day at {iv_t:%H:%M}, nearest {contract.lower()} expiry. "
                           "ATM = spot rounded to 50 at that minute; ATM IV = average of CE and PE IV at that strike.")
                iv_ok = ivd.dropna(subset=["atm_iv"])
                m = st.columns(4)
                m[0].metric("Latest", f"{iv_ok['atm_iv'].iloc[-1]:.2f}%", help=f"{iv_ok['date'].iloc[-1]:%d %b %Y}")
                m[1].metric("Average", f"{iv_ok['atm_iv'].mean():.2f}%")
                m[2].metric("Lowest", f"{iv_ok['atm_iv'].min():.2f}%", help=f"{iv_ok.loc[iv_ok['atm_iv'].idxmin(), 'date']:%d %b %Y}")
                m[3].metric("Highest", f"{iv_ok['atm_iv'].max():.2f}%", help=f"{iv_ok.loc[iv_ok['atm_iv'].idxmax(), 'date']:%d %b %Y}")
                if ivd["vix"].notna().any():
                    v_ok = ivd.dropna(subset=["vix"])
                    v = st.columns(4)
                    v[0].metric("VIX latest", f"{v_ok['vix'].iloc[-1]:.2f}", help=f"{v_ok['date'].iloc[-1]:%d %b %Y} · {VIX_NOTE}")
                    v[1].metric("VIX average", f"{v_ok['vix'].mean():.2f}")
                    sp = ivd["iv_minus_vix"].dropna()
                    v[2].metric("ATM IV − VIX (latest)", "–" if sp.empty else f"{sp.iloc[-1]:+.2f}",
                                help="Positive = ATM IV above VIX (weekly ATM options priced richer than VIX)")
                    v[3].metric("ATM IV − VIX (average)", "–" if sp.empty else f"{sp.mean():+.2f}")
                f3 = go.Figure()
                f3.add_trace(go.Scatter(x=ivd["date"], y=ivd["atm_iv"], mode="lines+markers", name="ATM IV",
                                        line=dict(color=IV_COLOR, width=2.5), marker=dict(size=5),
                                        customdata=list(zip(ivd["expiry"].dt.strftime("%d %b %Y"), ivd["dte"],
                                                            ivd["spot"], ivd["atm"], ivd["ce_iv"], ivd["pe_iv"],
                                                            ivd["vix"].map(lambda x: "–" if pd.isna(x) else f"{x:.2f}"))),
                                        hovertemplate=("<b>%{x|%d %b %Y}</b><br>ATM IV %{y:.2f}%"
                                                       "<br>CE %{customdata[4]:.2f}% · PE %{customdata[5]:.2f}%"
                                                       "<br>India VIX %{customdata[6]}"
                                                       "<br>ATM %{customdata[3]:,.0f} · spot %{customdata[2]:,.2f}"
                                                       "<br>Expiry %{customdata[0]} · %{customdata[1]} days to expiry"
                                                       "<extra></extra>")))
                f3.add_trace(go.Scatter(x=ivd["date"], y=ivd["ce_iv"], mode="lines", name="CE IV",
                                        line=dict(color=SIDE_COLOR["CE"], width=1, dash="dot"), hoverinfo="skip"))
                f3.add_trace(go.Scatter(x=ivd["date"], y=ivd["pe_iv"], mode="lines", name="PE IV",
                                        line=dict(color=SIDE_COLOR["PE"], width=1, dash="dot"), hoverinfo="skip"))
                if ivd["vix"].notna().any():
                    f3.add_trace(go.Scatter(x=ivd["date"], y=ivd["vix"], mode="lines+markers", name="India VIX",
                                            line=dict(color=VIX_COLOR, width=2, dash="dash"), marker=dict(size=4),
                                            hovertemplate="%{x|%d %b %Y}  VIX %{y:.2f}<extra></extra>"))
                if ivd["rv_nd"].notna().any():
                    f3.add_trace(go.Scatter(x=ivd["date"], y=ivd["rv_nd"], mode="lines", name=f"Spot RV {rv_days}d",
                                            line=dict(color=RV_COLOR, width=1.5, dash="dashdot"),
                                            hovertemplate="%{x|%d %b %Y}  RV %{y:.2f}%<extra></extra>"))
                if iv_filter != "Off":
                    f3.add_hrect(y0=iv_lo, y1=iv_hi, fillcolor=IV_COLOR, opacity=0.08, line_width=0,
                                 annotation_text=f"IV filter {iv_lo:.1f}–{iv_hi:.1f}%", annotation_position="top left")
                    in_band = ivd[iv_col.replace("atm_", "") if iv_col != "atm_iv" else "atm_iv"].between(iv_lo, iv_hi)
                    st.caption(f"{int(in_band.sum())} of {int(ivd['atm_iv'].notna().sum())} trading days had "
                               f"{iv_filter} inside {iv_lo:.1f}–{iv_hi:.1f}% at {iv_t:%H:%M} (shaded band).")
                f3.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                                 hoverlabel=dict(bgcolor="#111827", font_color="white"),
                                 legend=dict(orientation="h", y=1.08, x=0),
                                 xaxis=dict(title="Trading day", showgrid=False),
                                 yaxis=dict(title="IV (%) / VIX", gridcolor="#E5E7EB"))
                st.plotly_chart(f3, width="stretch")

                pick_day = st.date_input("Look up one day", value=iv_ok["date"].iloc[-1].date(),
                                         min_value=ivd["date"].min().date(), max_value=ivd["date"].max().date(),
                                         format="DD-MM-YYYY")
                one = ivd[ivd["date"] == pd.Timestamp(pick_day)]
                if one.empty:
                    st.info("No data on that day (holiday or missing file).")
                else:
                    o = one.iloc[0]
                    st.success(f"**{o.date:%d %b %Y} at {o.time}**: ATM {o.atm:,.0f} · ATM IV **{o.atm_iv:.2f}%** "
                               f"(CE {o.ce_iv:.2f}% / PE {o.pe_iv:.2f}%) · spot {o.spot:,.2f} · "
                               f"expiry {o.expiry:%d %b %Y} ({'expiry day' if o.dte == 0 else f'{o.dte} day' + ('s' if o.dte != 1 else '') + ' to expiry'})")
                    if pd.notna(o.vix_close):
                        st.info(f"**India VIX on {o.date:%d %b %Y}**: open {o.vix_open:.2f} · high {o.vix_high:.2f} · "
                                f"low {o.vix_low:.2f} · close {o.vix_close:.2f}"
                                + (f" · at {o.time}: {o.vix_at:.2f}" if pd.notna(o.vix_at) else "")
                                + (f" · ATM IV − VIX: {o.iv_minus_vix:+.2f}" if pd.notna(o.iv_minus_vix) else ""))
                    elif eng.has_vix:
                        st.info("No India VIX for that day in your VIX files.")

                st.markdown("**ATM IV statistics for the period (describe)**")
                st.dataframe(num_fmt(describe(ivd, {"ATM IV %": "atm_iv", "ATM CE IV %": "ce_iv",
                                                    "ATM PE IV %": "pe_iv", "India VIX": "vix",
                                                    "ATM IV − VIX": "iv_minus_vix", f"Spot RV {rv_days}d %": "rv_nd",
                                                    "ATM IV − RV": "iv_minus_rv", "Spot": "spot"})), width="stretch")
                with st.expander("By month"):
                    bm = (ivd.assign(Month=ivd["date"].dt.strftime("%Y-%m")).groupby("Month")
                          .agg(Days=("atm_iv", "count"), **{"ATM IV mean": ("atm_iv", "mean"),
                               "ATM IV min": ("atm_iv", "min"), "ATM IV max": ("atm_iv", "max"),
                               "VIX mean": ("vix", "mean"), "VIX min": ("vix", "min"), "VIX max": ("vix", "max"),
                               "ATM IV − VIX mean": ("iv_minus_vix", "mean"), "RV mean": ("rv_nd", "mean"),
                               "ATM IV − RV mean": ("iv_minus_rv", "mean")}))
                    st.dataframe(num_fmt(bm), width="stretch")
                with st.expander("Every day (table)"):
                    tv = ivd[["date", "expiry", "dte", "time", "spot", "atm", "ce_iv", "pe_iv", "atm_iv",
                              "vix", "vix_open", "vix_high", "vix_low", "vix_close", "iv_minus_vix", "rv_nd",
                              "rv_intra", "iv_minus_rv"]].copy()
                    tv.columns = ["Date", "Expiry", "Days to expiry", "Time", "Spot", "ATM", "CE IV %", "PE IV %", "ATM IV %",
                                  "VIX", "VIX open", "VIX high", "VIX low", "VIX close", "ATM IV − VIX",
                                  f"Spot RV {rv_days}d %", "Spot RV intraday %", "ATM IV − RV"]
                    st.dataframe(tv.sort_values("Date", ascending=False), width="stretch", hide_index=True)
                    st.download_button("Download ATM IV by day (CSV)", tv.to_csv(index=False).encode(),
                                       file_name=f"atm_iv_{underlying.lower()}_{contract.lower()}_{iv_t:%H%M}.csv")

    # ============================== tab 3: statistics of the selected strategy
    with tab_stats:
        if s.empty:
            st.info("No data for this selection.")
        else:
            st.caption(f"pandas describe() over {len(s):,} "
                       + (f"moments from {s['expiry'].nunique()} expiries" if multi else "expiries")
                       + f": {strategy}{side_name(sel_side)} {offset_label(sel_off)} · {dte_text} · {time_txt}{iv_note} · "
                       f"{p_start:%d %b %Y} → {p_end:%d %b %Y}")
            cols = {f"{strategy} price": "price", "ATM IV %": "atm_iv", "India VIX": "vix",
                    f"Spot RV {rv_days}d %": "rv_nd", "Spot RV intraday %": "rv_intra", "Spot": "spot"}
            cols.update({f"Leg {i} price ({s[f'leg{i}'].iloc[-1].split(' ', 1)[0]} {s[f'leg{i}'].iloc[-1].split()[1]})":
                         f"leg{i}_price" for i in range(1, n_legs + 1)})
            st.dataframe(num_fmt(describe(s, cols)), width="stretch")

            k = st.columns(5)
            unit = "moments" if multi else "expiries"
            k[0].metric(f"Debit {unit}", f"{(s['price'] < 0).mean() * 100:.0f}%", help="Negative price = you pay.")
            k[1].metric(f"Credit {unit}", f"{(s['price'] > 0).mean() * 100:.0f}%", help="Positive price = you receive.")
            corr = s[["price", "atm_iv"]].corr().iloc[0, 1] if s["atm_iv"].notna().sum() > 2 else float("nan")
            k[2].metric("Corr. with ATM IV", "–" if pd.isna(corr) else f"{corr:+.2f}",
                        help="+1 = moves with IV, −1 = moves against IV, 0 = no relation")
            cv = s[["price", "vix"]].corr().iloc[0, 1] if s["vix"].notna().sum() > 2 else float("nan")
            k[3].metric("Corr. with VIX", "–" if pd.isna(cv) else f"{cv:+.2f}", help=VIX_NOTE)
            k[4].metric("Change", f"{s['price'].iloc[-1] - s['price'].iloc[0]:+,.2f}")

            st.markdown("**By month of expiry**")
            bm = (s.assign(Month=s["expiry"].dt.strftime("%Y-%m")).groupby("Month")
                  .agg(Expiries=("expiry", "nunique"), Moments=("price", "count"), Mean=("price", "mean"), Median=("price", "median"),
                       Min=("price", "min"), Max=("price", "max"),
                       **{"Mean ATM IV %": ("atm_iv", "mean"), "Mean VIX": ("vix", "mean"),
                          f"Mean RV {rv_days}d %": ("rv_nd", "mean")}))
            st.dataframe(num_fmt(bm), width="stretch")

# ================================================================ nearest neighbours: similar market conditions
NN_COLOR = "#DC2626"


def fmt_val(col, v):
    if v is None or pd.isna(v):
        return "–"
    return f"{int(v) // 60:02d}:{int(v) % 60:02d}" if col == "tod" else f"{v:.2f}"


def nearest_neighbour_section():
    st.divider()
    st.header("Nearest neighbours — similar market conditions")
    st.caption(f"**{strategy}{side_name(sel_side)} · {offset_label(sel_off)}** (the cell selected in the table) · "
               f"{dte_text} · {time_txt} · {contract} expiries {p_start:%d %b %Y} → {p_end:%d %b %Y}. Finds the past "
               "moments whose ATM IV / India VIX / spot realised volatility were closest to the target and shows what "
               "this strategy cost then. Uses the same moments as the table (time-of-day filter at the top); the "
               "market filter is not applied here - use the ranges below.")

    # ---- target, k, options
    c = st.columns([1.6, 1, 1.1, 1.1])
    src_opts = ["Latest moment in the data", "A past moment", "Type the values"]
    src = c[0].radio("Target (the conditions to match)", src_opts, key="nn_src",
                     help="Latest = the newest priced moment in the period (today, if your data is up to date). "
                          "Past = test how the method would have looked then. "
                          "Type = enter today's live IV / VIX / RV yourself.")
    k = c[1].number_input("Neighbours (k)", min_value=1, max_value=1000, value=20, step=1, key="nn_k",
                          help="How many nearest moments to use. Use − / + to change it.")
    one_per_exp = c[2].checkbox("One moment per expiry", value=True, key="nn_one",
                                help="With the time filter off there are many moments per day; keep only the closest "
                                     "one of each expiry so one day does not fill the list.")
    no_look = c[2].checkbox("Only expiries before the target", value=True, key="nn_past",
                            help="Use only history that was known on the target day (no look-ahead).")
    excl_self = c[3].checkbox("Exclude the target's own expiry", value=True, key="nn_self")

    cands = (prices_all[(prices_all["side"] == sel_side) & (prices_all["offset"] == sel_off)]
             .sort_values(["expiry", "tod"]).reset_index(drop=True))
    if cands.empty or cands["price"].notna().sum() == 0:
        st.info("No prices for this cell.")
        return
    if src == "A past moment":
        exps = sorted(cands["expiry"].unique())[::-1]
        pick_e = c[3].selectbox("Expiry", exps, format_func=lambda e: f"{pd.Timestamp(e):%d %b %Y}", key="nn_pick")
        on_e = cands[cands["expiry"] == pick_e]
        if len(on_e) > 1:
            pick_t = c[3].selectbox("Time", list(on_e["time"]), index=len(on_e) - 1, key=f"nn_pick_t_{pick_e}")
            trow = on_e[on_e["time"] == pick_t].iloc[0]
        else:
            trow = on_e.iloc[0]
    else:
        trow = cands.iloc[-1]
    manual = src == "Type the values"
    src_id = "manual" if manual else f"{trow['expiry']:%Y%m%d}_{trow['tod']}"
    t_target = int(trow["tod"])

    # ---- features: match on / weight / target / range
    labels = {"atm_iv": "ATM IV %", "vix": "India VIX", "rv_nd": f"Spot RV {rv_days}d %",
              "rv_intra": "Spot RV intraday %", "tod": "Time of day"}
    default_on = {"atm_iv": True, "vix": True, "rv_nd": True, "rv_intra": False, "tod": False}
    scale = {col: float(cands[col].std()) for col in FEATURES.values()}
    hdr = st.columns([1.4, 0.8, 0.9, 1.1, 0.9, 1, 1, 1.6])
    for h, txt in zip(hdr, ["Feature", "Match on", "Weight", "Target", "Limit range", "From", "To", "In the data"]):
        h.markdown(f"<div style='font-weight:700;font-size:13px'>{txt}</div>", unsafe_allow_html=True)
    weights, target, ranges = {}, {}, {}
    for col, lbl in labels.items():
        vals = cands[col].dropna()
        have = not vals.empty and (col != "tod" or vals.nunique() > 1)      # one time of day -> nothing to match
        r = st.columns([1.4, 0.8, 0.9, 1.1, 0.9, 1, 1, 1.6], vertical_alignment="center")
        r[0].markdown(f"**{lbl}**")
        use = r[1].checkbox("use", value=default_on[col] and have, key=f"nn_use_{col}", disabled=not have,
                            label_visibility="collapsed")
        w = r[2].number_input("w", min_value=0.0, max_value=5.0, value=1.0, step=0.5, key=f"nn_w_{col}",
                              disabled=not use, label_visibility="collapsed")
        # target value
        if col == "tod" and manual and have:
            tt = r[3].time_input("t", value=time(11, 30), step=300, key="nn_tv_tod", label_visibility="collapsed")
            tv = float(tt.hour * 60 + tt.minute)
        elif col == "tod":
            tv = float(t_target)
            r[3].markdown(fmt_val(col, tv))
        elif manual:
            base = cands.iloc[-1][col] if col in cands else np.nan
            base = float(base) if pd.notna(base) else (float(vals.median()) if have else 0.0)
            tv = r[3].number_input("t", min_value=0.0, max_value=500.0, value=round(base, 2), step=0.1,
                                   format="%.2f", key=f"nn_tv_{col}", label_visibility="collapsed", disabled=not have)
        else:
            tv = trow[col] if col in trow else np.nan
            r[3].markdown(fmt_val(col, tv))
        target[col] = tv
        if use and w > 0:
            if pd.isna(tv):
                r[7].warning("No target value - not used")
            else:
                weights[col] = float(w)
        # range filter (time of day uses the time window instead)
        if col == "tod":
            r[4].caption("time filter at the top")
        elif have:
            lim = r[4].checkbox("lim", value=False, key=f"nn_lim_{col}", label_visibility="collapsed")
            sd = scale[col] if np.isfinite(scale[col]) else 1.0
            centre = float(tv) if pd.notna(tv) else float(vals.median())
            lo = r[5].number_input("from", value=float(np.floor((centre - sd) * 2) / 2), step=0.5, format="%.1f",
                                   key=f"nn_lo_{col}_{src_id}", disabled=not lim, label_visibility="collapsed")
            hi = r[6].number_input("to", value=float(np.ceil((centre + sd) * 2) / 2), step=0.5, format="%.1f",
                                   key=f"nn_hi_{col}_{src_id}", disabled=not lim, label_visibility="collapsed")
            if lim:
                ranges[col] = (lo, hi)
        if have:
            r[7].caption(f"{fmt_val(col, vals.min())} – {fmt_val(col, vals.max())} · median {fmt_val(col, vals.median())}")
        else:
            r[7].caption("not in the data")

    target_price = trow["price"] if not manual else None
    if manual:
        pc = st.columns([1.4, 1.2, 4])
        target_price = pc[0].number_input("Strategy price now (optional)", value=None, step=0.05, format="%.2f",
                                          key="nn_tprice", placeholder="live quote",
                                          help="Type the live net price to see where it sits among the neighbours. Same sign as the table: "
                                               "debit (you pay) NEGATIVE, e.g. -3.10; credit (you receive) positive.")
    if not weights:
        st.warning("Tick at least one feature to match on (with weight above 0).")
        return

    # ---- candidates after the filters, then the nearest k
    pool = cands.copy()
    for col, (lo, hi) in ranges.items():
        pool = pool[pool[col].between(lo, hi)]
    if not manual and excl_self:
        pool = pool[pool["expiry"] != trow["expiry"]]
    if not manual and no_look:
        pool = pool[pool["date"] < trow["date"]]
    nb, ranked = find_neighbours(pool, target, weights, k, scale, one_per_expiry=one_per_exp)
    if nb.empty:
        st.warning("No candidates left - widen the ranges / time window or untick a feature that has no data.")
        return
    stats = summary(nb, target_price)
    t_txt = " · ".join(f"{labels[c_]} {fmt_val(c_, target[c_])}" for c_ in weights)
    st.markdown(f"**Target:** {t_txt}"
                + ("" if manual else f" — {trow['expiry']:%d %b %Y} expiry, priced {trow['date']:%d %b %Y} {trow['time']}")
                + f" · **{len(nb)}** nearest of {ranked['expiry'].nunique()} expiries / {len(pool)} candidate moments")
    if len(nb) < k:
        st.caption(f"Only {len(nb)} candidates passed the filters (you asked for {k}).")

    # ---- the numbers
    m = st.columns(6)
    m[0].metric("Target price", "–" if target_price is None or pd.isna(target_price) else f"{target_price:,.2f}",
                help="Strategy price at the target moment (or the live quote you typed).")
    m[1].metric("Neighbour median", f"{stats['median']:,.2f}")
    m[2].metric("Neighbour mean", f"{stats['mean']:,.2f}")
    m[3].metric("Weighted mean", f"{stats['wmean']:,.2f}", help="Closer neighbours count more (weight 1 / (distance + 0.1)).")
    m[4].metric("Std dev", "–" if pd.isna(stats["std"]) else f"{stats['std']:,.2f}")
    m[5].metric("25% – 75%", f"{stats['q25']:,.2f} – {stats['q75']:,.2f}")
    m = st.columns(6)
    if "pctile" in stats:
        m[0].metric("Target percentile", f"{stats['pctile']:.0f}%",
                    help="Share of neighbours priced below the target. Prices are cash flow (debit negative), so HIGH = "
                         "better for you than similar days (you pay less / receive more); LOW = worse.")
        m[1].metric("Target − median", f"{stats['vs_median']:+,.2f}",
                    help=f"₹{stats['vs_median'] * lot_size:+,.0f} per lot of {lot_size}")
        m[2].metric("z-score", "–" if pd.isna(stats["z"]) else f"{stats['z']:+.2f}")
    else:
        m[0].metric("Target percentile", "–", help="Type a live price to compare.")
    m[3].metric("Avg distance", f"{stats['avg_dist']:.2f}", help="In standard deviations of the features. "
                "Below ~0.5 = very similar conditions; above ~1.5 = the neighbours are not that close.")
    m[4].metric("Farthest used", f"{stats['max_dist']:.2f}")
    m[5].metric("Range", f"{stats['min']:,.2f} → {stats['max']:,.2f}")

    # ---- charts
    feats = list(weights)
    g1, g2 = st.columns(2)
    with g1:
        ax = st.columns(2)
        plot_opts = [c_ for c_ in labels if cands[c_].notna().any()]
        x_col = ax[0].selectbox("X axis", plot_opts, index=plot_opts.index(feats[0]), format_func=labels.get, key="nn_x")
        y_def = feats[1] if len(feats) > 1 else ("vix" if "vix" in plot_opts and x_col != "vix" else plot_opts[0])
        y_col = ax[1].selectbox("Y axis", plot_opts, index=plot_opts.index(y_def), format_func=labels.get, key="nn_y")
        f = go.Figure()
        f.add_trace(go.Scatter(x=cands[x_col], y=cands[y_col], mode="markers", name="all moments",
                               marker=dict(size=5, color="#D1D5DB"), hoverinfo="skip"))
        f.add_trace(go.Scatter(x=pool[x_col], y=pool[y_col], mode="markers", name="after filters",
                               marker=dict(size=6, color="#9CA3AF"), hoverinfo="skip"))
        f.add_trace(go.Scatter(
            x=nb[x_col], y=nb[y_col], mode="markers", name=f"{len(nb)} nearest",
            marker=dict(size=11, color=nb["price"], colorscale="Viridis", showscale=True,
                        colorbar=dict(title="price", thickness=12), line=dict(color="white", width=1)),
            customdata=list(zip(nb["rank"], nb["expiry"].dt.strftime("%d %b %Y"), nb["time"], nb["distance"])),
            hovertemplate=("#%{customdata[0]} · expiry %{customdata[1]} %{customdata[2]}<br>"
                           "price %{marker.color:.2f} · distance %{customdata[3]:.2f}<extra></extra>")))
        if pd.notna(target.get(x_col)) and pd.notna(target.get(y_col)):
            f.add_trace(go.Scatter(x=[target[x_col]], y=[target[y_col]], mode="markers", name="target",
                                   marker=dict(size=20, symbol="star", color=NN_COLOR, line=dict(color="black", width=1))))
        f.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                        legend=dict(orientation="h", y=1.1, x=0),
                        xaxis=dict(title=labels[x_col], gridcolor="#F3F4F6"),
                        yaxis=dict(title=labels[y_col], gridcolor="#F3F4F6"))
        st.plotly_chart(f, width="stretch")
    with g2:
        h = go.Figure(go.Histogram(x=nb["price"], nbinsx=min(30, max(5, len(nb) // 2)), marker_color=SIDE_COLOR[sel_side],
                                   opacity=0.8, name="neighbour prices"))
        h.add_vline(x=stats["median"], line=dict(color="#111827", dash="dot"), annotation_text="median",
                    annotation_position="top")
        if target_price is not None and pd.notna(target_price):
            h.add_vline(x=float(target_price), line=dict(color=NN_COLOR, width=3), annotation_text="target",
                        annotation_position="top right")
        h.update_layout(height=470, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", bargap=0.05,
                        xaxis=dict(title=f"{strategy} price (pts) of the {len(nb)} nearest"), yaxis=dict(title="count"),
                        showlegend=False)
        st.plotly_chart(h, width="stretch")

    # ---- how the answer changes with k
    kc = k_curve(ranked, min(len(ranked), max(int(k) * 3, 50)))
    with st.expander("How the neighbour price changes with k", expanded=False):
        fk = go.Figure()
        fk.add_trace(go.Scatter(x=kc["k"], y=kc["q75"], mode="lines", line=dict(width=0), showlegend=False,
                                hoverinfo="skip"))
        fk.add_trace(go.Scatter(x=kc["k"], y=kc["q25"], mode="lines", line=dict(width=0), fill="tonexty",
                                fillcolor="rgba(29,78,216,0.12)", name="25% – 75%", hoverinfo="skip"))
        fk.add_trace(go.Scatter(x=kc["k"], y=kc["median"], mode="lines", name="median", line=dict(color="#1D4ED8", width=2)))
        fk.add_trace(go.Scatter(x=kc["k"], y=kc["mean"], mode="lines", name="mean", line=dict(color="#6B7280", dash="dot")))
        fk.add_trace(go.Scatter(x=kc["k"], y=kc["distance"], mode="lines", name="distance of k-th", yaxis="y2",
                                line=dict(color="#F59E0B", width=1.5)))
        fk.add_vline(x=int(k), line=dict(color=NN_COLOR, dash="dash"), annotation_text=f"k = {int(k)}")
        if target_price is not None and pd.notna(target_price):
            fk.add_hline(y=float(target_price), line=dict(color=NN_COLOR, width=1), annotation_text="target")
        fk.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                         legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified",
                         xaxis=dict(title="k (number of neighbours)"), yaxis=dict(title="price", gridcolor="#E5E7EB"),
                         yaxis2=dict(title="distance", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fk, width="stretch")
        st.caption("If the median moves a lot as k grows, the far neighbours are in a different regime - keep k "
                   "where the line is flat and the distance is still small.")

    # ---- statistics and the list
    st.markdown("**Statistics of the nearest neighbours (describe)**")
    dcols = {f"{strategy} price": "price", "Distance": "distance"}
    dcols.update({labels[c_]: c_ for c_ in labels if c_ != "tod"})
    dcols.update({"Spot": "spot", "P&L to expiry": "pnl_expiry"})
    dcols.update({f"Leg {i} price": f"leg{i}_price" for i in range(1, n_legs + 1)})
    st.dataframe(num_fmt(describe(nb, dcols)), width="stretch")

    show = ["rank", "distance", "expiry", "date", "time", "spot", "strike", "atm_iv", "vix", "rv_nd", "rv_intra",
            "price", "settle_spot", "expiry_value", "pnl_expiry", "formula"]
    show = [c_ for c_ in show if c_ in nb]
    tbl = nb[show].copy()
    tbl[f"₹ (lot {lot_size})"] = tbl["price"] * lot_size
    tbl = tbl.rename(columns={"rank": "#", "distance": "Distance", "expiry": "Expiry", "date": "Priced on",
                              "time": "Time", "spot": "Spot", "strike": "Centre strike", "atm_iv": "ATM IV %",
                              "vix": "VIX", "rv_nd": f"RV {rv_days}d %", "rv_intra": "RV intraday %",
                              "price": strategy, "settle_spot": "Spot at expiry", "expiry_value": "Value at expiry",
                              "pnl_expiry": "P&L to expiry", "formula": "Legs"})
    num = tbl.select_dtypes("number").columns.drop(["#", "Distance"], errors="ignore")
    tbl[num] = tbl[num].round(2)
    tbl["Distance"] = tbl["Distance"].round(3)
    st.markdown(f"**The {len(nb)} nearest moments**")
    st.dataframe(tbl, width="stretch", hide_index=True,
                 column_config={"Expiry": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "Priced on": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "Distance": st.column_config.NumberColumn(format="%.3f")})
    tag = (f"{strategy.replace(' ', '_')}{side_name(sel_side).strip()}_{offset_label(sel_off)}_dte{dte}"
           f"_nn{int(k)}_{underlying.lower()}")
    st.download_button("Download the neighbours (CSV)", tbl.to_csv(index=False).encode(), file_name=f"{tag}.csv")


nearest_neighbour_section()