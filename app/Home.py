"""Fleet Overview: the control-room view of every pump, and the entry point of the dashboard.

A reliability engineer starts a shift here with three questions: which pumps need attention,
how bad is it (risk, remaining life, likely failure mode), and how did we get here (the last 30
days). Every panel can be *replayed* at any past hour, and replay uses only data up to that hour.
That is how you check that the system would have warned you in time, rather than taking the
held-out metrics on trust.

Run with ``streamlit run app/Home.py`` (or ``run.bat``).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))  # app/ folder
import common as C

C.page_setup("Fleet Overview", ":material/grid_view:")
C.require_artifacts()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.errors import StreamlitPageNotFoundError  # noqa: E402

ASSET_PAGE = "pages/1_Asset_Detail.py"
ELEVATED = ("Critical", "Alert", "Watch")
HEATMAP_DAYS = 30
ALERT_LOOKBACK_H = 30 * 24

METRICS = C.load_metrics()
RUN_ID = str(METRICS.get("generated_at", ""))  # changes on every pipeline run, so caches refresh
THRESHOLD = float(METRICS.get("thresholds", {}).get("hybrid", 0.5))
START = C.hour_to_timestamp(0)


# --------------------------------------------------------------------------------------------
# data (cached per as-of hour, so replaying back and forth is instant)
# --------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def latest_hour(run_id: str) -> int:
    return int(C.load_predictions(["hour"])["hour"].max())


@st.cache_data(show_spinner=False, max_entries=64)
def snapshot(hour: int, run_id: str) -> pd.DataFrame:
    """One row per pump at ``hour``, riskiest first (see ``common.fleet_snapshot``)."""
    return C.fleet_snapshot(hour)


@st.cache_data(show_spinner=False, max_entries=32)
def risk_window(hour: int, days: int, run_id: str) -> pd.DataFrame:
    """Hourly risk and status of every pump in the ``days`` before ``hour`` (inclusive)."""
    p = C.load_predictions(["asset_id", "hour", "timestamp", "running", "risk", "status"])
    w = p[(p["hour"] > hour - days * 24) & (p["hour"] <= hour)]
    return w.reset_index(drop=True)


def fleet_trend(window: pd.DataFrame, hour: int, days: int) -> pd.DataFrame:
    """Daily samples (at the as-of hour of day) of fleet-level KPIs, for the metric sparklines."""
    w = window.assign(
        crit=window["status"].eq("Critical"),
        alert=window["status"].eq("Alert"),
        watch=window["status"].eq("Watch"),
        run=window["running"].eq(1),
    )
    hourly = w.groupby("hour").agg(running=("run", "sum"), critical=("crit", "sum"), alert=("alert", "sum"),
                                   watch=("watch", "sum"), expected=("risk", "sum"))
    sample = [h for h in range(hour - days * 24, hour + 1, 24) if h in hourly.index]
    return hourly.loc[sample]


# --------------------------------------------------------------------------------------------
# as-of control (shared with the Asset Detail page through st.session_state["as_of_hour"])
# --------------------------------------------------------------------------------------------
def _hour_of(date, hour_of_day: int) -> int:
    return int((pd.Timestamp(date) + pd.Timedelta(hours=int(hour_of_day)) - START) / pd.Timedelta(hours=1))


def _sync_widgets(hour: int) -> None:
    ts = C.hour_to_timestamp(hour)
    st.session_state["home_asof_date"] = ts.date()
    st.session_state["home_asof_hod"] = ts.hour


def _set_as_of(hour: int, last: int) -> None:
    hour = int(np.clip(hour, 0, last))
    st.session_state["as_of_hour"] = hour
    _sync_widgets(hour)


def current_as_of(last: int) -> int:
    """The as-of hour index (0..last), with the date and hour widgets brought in line with it."""
    hour = int(np.clip(st.session_state.get("as_of_hour", last), 0, last))
    st.session_state["as_of_hour"] = hour
    if (st.session_state.get("home_asof_date") is None
            or _hour_of(st.session_state["home_asof_date"], st.session_state.get("home_asof_hod", 0)) != hour):
        _sync_widgets(hour)  # first visit, or the hour was changed on another page
    return hour


def as_of_picker(last: int, hour: int) -> None:
    """Replay controls behind one button: most visits look at the live fleet and never need them."""
    def on_pick() -> None:
        _set_as_of(_hour_of(st.session_state["home_asof_date"], st.session_state["home_asof_hod"]), last)

    label = f"{'Live' if hour >= last else 'Replay'}: {C.hour_to_timestamp(hour):%d %b, %H:%M}"
    with st.popover(label, icon=":material/history:", width="stretch", key="swap-asof"):
        st.caption("Replay the fleet at any past hour. Every panel uses only the data known at that time.")
        c_date, c_hod = st.columns([3, 2])
        c_date.date_input("Date", key="home_asof_date", min_value=START.date(),
                          max_value=C.hour_to_timestamp(last).date(), format="YYYY-MM-DD", on_change=on_pick)
        c_hod.selectbox("Hour", list(range(24)), key="home_asof_hod", format_func=lambda h: f"{h:02d}:00",
                        on_change=on_pick)
        c_back, c_fwd = st.columns(2)
        c_back.button("Back 1 day", on_click=_set_as_of, args=(hour - 24, last), disabled=hour == 0, width="stretch")
        c_fwd.button("Forward 1 day", on_click=_set_as_of, args=(hour + 24, last), disabled=hour >= last, width="stretch")
        st.button("Return to live", on_click=_set_as_of, args=(last, last), disabled=hour >= last, width="stretch",
                  icon=":material/update:")


# --------------------------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------------------------
def fmt_ts(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%a %d %b %Y, %H:%M")


def short_hours(h: float) -> str:
    """Compact duration for table cells: 27 h, 3.6 d, > 30 d."""
    if not np.isfinite(h):
        return "-"
    if h >= 720:
        return "> 30 d"
    return f"{h / 24:.1f} d" if h >= 48 else f"{h:.0f} h"


def rul_text(row: pd.Series) -> str:
    """RUL P50 (P10-P90). The RUL model is conditional on a developing failure, so it only means
    something once the pump is at least on Watch."""
    if row["status"] == "Offline":
        return "-"
    if row["status"] not in ELEVATED or not np.isfinite(row["rul_p50"]) or row["rul_p50"] >= 720:
        return "> 30 d"
    return f"{short_hours(row['rul_p50'])}  ({short_hours(row['rul_p10'])} – {short_hours(row['rul_p90'])})"


def mode_text(row: pd.Series) -> str:
    if row["status"] not in ELEVATED:
        return "-"
    mode = row.get("pred_mode", "none")
    prob = row.get(f"prob_{mode}", np.nan)
    if mode not in C.FAILURE_MODES or not np.isfinite(prob):
        return "-"
    return f"{C.MODE_SHORT[mode]} ({prob:.0%})"


def mode_name(row: pd.Series) -> str:
    """What is developing, in words; a Watch raised by MSPC alone may have no clear mode yet."""
    mode = row.get("pred_mode", "none")
    return C.MODE_LABELS[mode] if mode in C.FAILURE_MODES else "Unusual behaviour, no clear mode yet"


def number_word(n: int) -> str:
    words = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")
    return words[n] if n < len(words) else str(n)


def hero_text(first: pd.Series, live: bool, ts: pd.Timestamp, days_back: float) -> str:
    """One sentence on the pump to look at first, one on how current the picture is (HTML)."""
    if first["status"] in ELEVATED:
        mode = first.get("pred_mode", "none")
        cause = f"{C.MODE_SHORT[mode].lower()} is the likely cause" if mode in C.FAILURE_MODES else "the cause is not clear yet"
        life = f" and about {C.fmt_hours(first['rul_p50'])} of life left" if first["rul_p50"] < 720 else ""
        text = (f"Start with <b>{C.ui.esc(first['asset_id'])}</b>: {cause}, with a {C.fmt_pct(first['risk'])} risk of "
                f"failure within 7 days{life}.")
    else:
        text = f"The highest 7-day failure risk in the fleet is {C.fmt_pct(first['risk'])}, on <b>{C.ui.esc(first['asset_id'])}</b>."
    return text + (f" Latest historian hour: {fmt_ts(ts)}." if live else
                   f" This is the fleet as it looked on {fmt_ts(ts)}, {days_back:.1f} days before the latest data.")


def wall_rows(snap: pd.DataFrame) -> list[tuple[str, list[dict]]]:
    """Pumps grouped by process unit, in tag order, for the fleet wall."""
    units = snap["unit"] if "unit" in snap else pd.Series("Fleet", index=snap.index)
    rows = []
    for unit, g in snap.assign(_unit=units.fillna("Other")).groupby("_unit", sort=True):
        pumps = []
        for _, r in g.sort_values("asset_id").iterrows():
            state = r["status"] + (f", {r['risk']:.0%} risk" if np.isfinite(r["risk"]) else "")
            pumps.append({"id": r["asset_id"], "status": r["status"], "risk": float(r["risk"]),
                          "tip": f"{r['asset_id']} {r.get('service', '')}: {state}"})
        rows.append((str(unit).split(" ", 1)[-1], pumps))
    return rows


def fleet_table(snap: pd.DataFrame) -> pd.DataFrame:
    """The control-room table, ordered by what decides the next action. The process unit is in the
    asset tag (P-5xx = U-500) and the MSPC statistic is on the asset page. The free-text drivers come
    last, so that is the only column that can be cut short (the full text shows on hover)."""
    running = snap["running"].eq(1)
    return pd.DataFrame({
        "Asset": snap["asset_id"],
        "Status": [[s] for s in snap["status"]],
        "Risk (7 d)": (100 * snap["risk"]).where(running).round(1),
        "RUL P50 (P10 – P90)": snap.apply(rul_text, axis=1) if len(snap) else pd.Series(dtype=str),
        "Likely failure mode": snap.apply(mode_text, axis=1) if len(snap) else pd.Series(dtype=str),
        "Service": snap.get("service", pd.Series("", index=snap.index)),
        "Crit.": snap.get("criticality", pd.Series("", index=snap.index)),
        "Split": np.where(snap["split"].eq("test"), "Held-out", "Training"),
        "Top drivers": [C.drivers_text(r, n=2) if r["running"] == 1 else "-" for _, r in snap.iterrows()],
    })


def risk_colorscale(threshold: float) -> list[list]:
    """Heatmap colours that line up with the status bands: neutral below Watch, so quiet pumps
    recede, then the Watch / Alert status colours, deepening to red as the risk climbs."""
    watch = threshold / 2
    eps = 1e-4
    sc = C.STATUS_COLORS
    return [
        [0.0, C.T.SURFACE_2], [watch - eps, C.T.STATUS_COLORS["Offline"]],
        [watch, sc["Watch"]], [threshold - eps, sc["Watch"]],
        [threshold, sc["Alert"]], [min(threshold + 0.35, 0.95), sc["Critical"]], [1.0, sc["Critical"]],
    ]


# --------------------------------------------------------------------------------------------
# page: data
# --------------------------------------------------------------------------------------------
with C.ui.loading("Reading the latest fleet predictions", "hero", "kpis", "cards", key="home"):
    LAST = latest_hour(RUN_ID)
    as_of = current_as_of(LAST)
    as_of_ts = C.hour_to_timestamp(as_of)
    live = as_of >= LAST
    snap = snapshot(as_of, RUN_ID)
    window = risk_window(as_of, HEATMAP_DAYS, RUN_ID)
    trend = fleet_trend(window, as_of, HEATMAP_DAYS)
    prev = snapshot(as_of - 24, RUN_ID) if as_of >= 24 else None

if snap.empty:
    C.ui.title("No predictions for this hour")
    st.warning("The historian has no scored data here. Pick another date, or go back to the latest hour.")
    as_of_picker(LAST, as_of)
    st.stop()

running = snap["running"].eq(1)
counts = snap["status"].value_counts()
urgent = snap[snap["status"].isin(["Critical", "Alert"])]
watch = snap[snap["status"].eq("Watch")]
elevated = snap[snap["status"].isin(ELEVATED)]

# --------------------------------------------------------------------------------------------
# page: what needs doing, and the one button that starts it
# --------------------------------------------------------------------------------------------
left, right = st.columns([5, 7], gap="large", vertical_alignment="center")
with left:
    first = elevated.iloc[0] if len(elevated) else snap[running].iloc[0] if running.any() else snap.iloc[0]
    if len(urgent):
        headline = f"{number_word(len(urgent))} pump{'s' if len(urgent) != 1 else ''} need{'s' if len(urgent) == 1 else ''} a repair plan"
    elif len(watch):
        headline = f"No alerts, {number_word(len(watch)).lower()} pump{'s' if len(watch) != 1 else ''} to watch"
    else:
        headline = "Every running pump is healthy"
    C.ui.title(headline, hero_text(first, live, as_of_ts, (LAST - as_of) / 24))
    with C.ui.reveal(1, "actions"):
        c_go, c_time = st.columns([1, 1], vertical_alignment="center")
        if c_go.button(f"Inspect {first['asset_id']}", type="primary", width="stretch", key="home_inspect",
                       icon=":material/arrow_forward:", icon_position="right"):
            st.session_state["asset_id"] = str(first["asset_id"])
            st.switch_page(ASSET_PAGE)
        with c_time:
            as_of_picker(LAST, as_of)
with right, C.ui.reveal(2, "wall"):
    C.ui.fleet_wall(wall_rows(snap))

# --------------------------------------------------------------------------------------------
# page: key figures
# --------------------------------------------------------------------------------------------
econ = METRICS.get("test", {}).get("economics", {})
cost_each = float(econ.get("hybrid", econ.get("reactive", {})).get("unplanned_cost_each", np.nan))
expected = float(np.nansum(snap.loc[running, "risk"]))
prev_counts = prev["status"].value_counts() if prev is not None else None


def _spark(col: str) -> list[float] | None:
    return trend[col].astype(float).tolist() if len(trend) > 1 else None


def _status_kpi(status: str, help_text: str) -> dict:
    n = int(counts.get(status, 0))
    if prev_counts is None:
        note, direction = "", ""
    else:
        d = n - int(prev_counts.get(status, 0))
        note = f"{d:+d} vs 24 h ago" if d else "Same as 24 h ago"
        direction = "bad" if d > 0 else "good" if d < 0 else ""
    return C.ui.kpi(status, str(n), note, trend=direction, help=help_text, spark=_spark(status.lower()),
                    status=status if n else "")


exposure = "in 7 days" + (f", {C.fmt_money(expected * cost_each)} exposure" if np.isfinite(cost_each) else "")
C.ui.kpi_band([
    _status_kpi("Critical", "Alert with median remaining life of 72 h or less: plan intervention within 24-48 h."),
    _status_kpi("Alert", f"Hybrid 7-day failure risk at or above the cost-optimal threshold ({THRESHOLD:.0%})."),
    _status_kpi("Watch", f"Risk above {THRESHOLD / 2:.0%} (half the threshold) or MSPC beyond 1.5x its control limit: "
                         "watch the trend more closely."),
    C.ui.kpi("Pumps running", f"{int(running.sum())} / {len(snap)}", f"{int((~running).sum())} stopped, not scored",
             help="Pumps with the motor running at the as-of hour. Stopped pumps (repair, PM, process outage) are "
                  "Offline and not scored.", spark=_spark("running")),
    C.ui.kpi("Expected failures", f"{expected:.2f}", exposure, spark=_spark("expected"),
             help="Sum of every running pump's 7-day failure probability: how many breakdowns to expect this week if "
                  "nothing is done." + (f" Exposure multiplies it by {C.fmt_money(cost_each)} per unplanned failure (repair, "
                                        "secondary damage and lost production, from the cost model)."
                                        if np.isfinite(cost_each) else "")),
], key="home-kpi")

# --------------------------------------------------------------------------------------------
# page: act on these first
# --------------------------------------------------------------------------------------------
if len(elevated) > 1:
    C.ui.section("Act on these first", "Ranked by severity, then by failure risk.")
    C.ui.priority_cards([
        {"id": r["asset_id"], "status": r["status"], "service": r.get("service", ""), "mode": mode_name(r),
         "risk": C.fmt_pct(r["risk"]), "life": short_hours(r["rul_p50"])}
        for _, r in elevated.head(3).iterrows()])

# --------------------------------------------------------------------------------------------
# page: fleet table
# --------------------------------------------------------------------------------------------
C.ui.section("Fleet status", "Riskiest first. Select a row to open that pump.")
view = st.segmented_control("Show", ["All pumps", "Needs attention", "Held-out test pumps"], default="All pumps",
                            key="home_view", label_visibility="collapsed")
shown = snap
if view == "Needs attention":
    shown = elevated
elif view == "Held-out test pumps":
    shown = snap[snap["split"].eq("test")]
table = fleet_table(shown.reset_index(drop=True))

if table.empty:
    st.success("No pump needs attention at this hour. Every running pump is Normal.")
else:
    with C.ui.reveal(3, "table"):
        event_sel = st.dataframe(
            table, hide_index=True, key="fleet_table", on_select="rerun", selection_mode="single-row",
            row_height=44, height=min(46 + 44 * len(table), 574),
            column_config={
                "Asset": st.column_config.TextColumn(pinned=True, width=80),
                "Status": C.status_column(width=96),
                "Risk (7 d)": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.0f%%", width=120,
                    help=f"Hybrid probability of failure within 7 days. Alert at {THRESHOLD:.0%}."),
                "RUL P50 (P10 – P90)": st.column_config.TextColumn(
                    width=165, help="Remaining useful life: median and 80% interval. Shown once the pump is on Watch or "
                                    "worse; a healthy pump has more than 30 days."),
                "Likely failure mode": st.column_config.TextColumn(
                    width=165, help="Most likely developing failure mode and its probability (when elevated)."),
                "Service": st.column_config.TextColumn(width=190),
                "Crit.": st.column_config.TextColumn(width=56, help="Criticality class: A = loss of production "
                                                     "or safety impact, B = spared / partial impact, C = low impact."),
                "Split": st.column_config.TextColumn(
                    width=84, help=f"Held-out: one of the {METRICS.get('data', {}).get('n_test_assets', 16)} pumps never "
                                   "used for training. Training: scored out-of-fold by models that never saw this pump."),
                "Top drivers": st.column_config.TextColumn(
                    width=320, help="The two signals furthest from the pump's healthy baseline (robust z-score, "
                                    "|z| >= 2). The asset page lists them all."),
            },
        )
    rows = event_sel.selection.rows if event_sel is not None else []
    if rows and rows[0] < len(table):
        st.session_state["asset_id"] = str(table.iloc[rows[0]]["Asset"])
        st.switch_page(ASSET_PAGE)

# --------------------------------------------------------------------------------------------
# page: how we got here
# --------------------------------------------------------------------------------------------
C.ui.section("How we got here",
             f"Daily maximum of each pump's 7-day failure risk over the last {HEATMAP_DAYS} days, in table order. Grey "
             "cells are below the Watch level, yellow ones crossed it, orange and red ones crossed the Alert threshold. "
             "Blank: stopped all day.")
left, right = st.columns([3, 2], gap="medium")
with left, C.ui.reveal(4, "heatmap"):
    w = window.assign(day=window["timestamp"].dt.floor("D"))
    daily = w.groupby(["asset_id", "day"])["risk"].max().unstack("day")
    order = snap["asset_id"].tolist()
    days = pd.date_range(as_of_ts.floor("D") - pd.Timedelta(days=HEATMAP_DAYS - 1), as_of_ts.floor("D"), freq="D")
    daily = daily.reindex(index=order, columns=days)
    z = daily.to_numpy(dtype=float)
    hover = np.where(np.isfinite(z), np.char.mod("%.0f%%", np.nan_to_num(100 * z)), "stopped")
    fig = go.Figure(go.Heatmap(
        z=z, x=days, y=order, text=hover, zmin=0, zmax=1, xgap=2, ygap=2,
        colorscale=risk_colorscale(THRESHOLD),
        hovertemplate="<b>%{y}</b><br>%{x|%a %d %b %Y}<br>Max 7-day risk: %{text}<extra></extra>",
        colorbar=dict(thickness=8, len=0.7, outlinewidth=0,
                      orientation="h", x=0, xanchor="left", y=1.01, yanchor="bottom",
                      tickvals=[0, THRESHOLD / 2, THRESHOLD, 0.5, 1],
                      ticktext=["0%", f"Watch {THRESHOLD / 2:.0%}", f"Alert {THRESHOLD:.0%}", "50%", "100%"]),
    ))
    C.style_fig(fig, height=150 + 17 * len(order))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11), dtick=1, showgrid=False)
    fig.update_xaxes(tickformat="%d %b", showgrid=False)
    C.chart(fig, "home_heatmap")

with right, C.ui.reveal(5, "alerts"):
    alerts = C.load_alerts()
    if not alerts.empty:
        hybrid = alerts[alerts["method"] == "hybrid"]
        renotify = set(zip(hybrid["asset_id"], hybrid["end_hour"] + 1))
        alerts = hybrid[(hybrid["start_hour"] <= as_of) & (hybrid["start_hour"] > as_of - ALERT_LOOKBACK_H)]
    if alerts.empty:
        C.ui.panel("Recent alerts", f"<p class='soft'>Sentinel raised no alerts in the {ALERT_LOOKBACK_H // 24} days "
                                    "before this hour.</p>")
    else:
        status_now = snap.set_index("asset_id")["status"]
        alerts = alerts.sort_values("start_hour", ascending=False)
        recent = pd.DataFrame({
            "Raised": [C.hour_to_timestamp(h) for h in alerts["start_hour"]],
            "Pump": alerts["asset_id"].to_numpy(),
            "Type": ["Re-notified" if (a, h) in renotify else "New"
                     for a, h in zip(alerts["asset_id"], alerts["start_hour"])],
            "State": np.where(alerts["end_hour"].to_numpy() >= as_of, "Active", "Cleared"),
            "Pump now": [[s] for s in status_now.reindex(alerts["asset_id"]).fillna("Offline")],
        })
        C.ui.panel("Recent alerts", "<p class='soft'>Alerts raised in the last 30 days, newest first. One that stays "
                                    "active is re-notified every 7 days as a new work request.</p>")
        st.dataframe(recent, hide_index=True, row_height=40, height=min(42 + 40 * len(recent), 602),
                     column_config={"Raised": st.column_config.DatetimeColumn(format="ddd DD MMM, HH:mm"),
                                    "Pump now": C.status_column(width=90)})

# --------------------------------------------------------------------------------------------
# page: why trust it
# --------------------------------------------------------------------------------------------
event = METRICS.get("test", {}).get("event", {}).get("hybrid", {})
if event:
    n_test = METRICS.get("data", {}).get("n_test_assets", 16)
    missed = int(event.get("failures", 0) - event.get("caught", 0))
    missed_sudden = int(event.get("failures", 0) - event.get("predictable_failures", 0))
    savings_pct = float(econ.get("hybrid", {}).get("savings_pct", np.nan))
    C.ui.section("Track record on pumps the models never saw")
    C.ui.kpi_band([
        C.ui.kpi("Failures caught", f"{event.get('caught', 0)} / {event.get('failures', 0)}",
                 f"{event.get('false_alarms', 0)} false alarms",
                 help=f"On {n_test} held-out pumps, {event.get('caught', 0)} of {event.get('failures', 0)} failures got a "
                      f"usable warning. {missed} were missed, {min(missed, missed_sudden)} of them sudden failures with "
                      "no precursor."),
        C.ui.kpi("Median warning", C.fmt_hours(event.get("median_lead_h") or np.nan), "from first alert to breakdown",
                 help=f"Median time from the first alert to the breakdown on the {n_test} held-out pumps: the window to "
                      "plan the repair."),
        C.ui.kpi("Maintenance cost saved", f"{savings_pct:.0f}%" if np.isfinite(savings_pct) else "-",
                 "versus run-to-failure", help="From the cost model; see Maintenance Economics to use your own figures."),
    ], key="home-record")
    try:
        st.page_link("pages/2_Model_Performance.py", label="See how this was measured", icon=":material/arrow_forward:",
                     icon_position="right")
    except StreamlitPageNotFoundError:  # page opened on its own (e.g. under AppTest)
        pass

with st.expander("How to read this page"):
    st.markdown(
        f"""
**What Sentinel does.** It watches {len(snap)} centrifugal process pumps around the clock and forecasts which ones are
likely to fail in the next 7 days, how much life they have left and *why*. It combines gradient-boosted models of failure
risk, remaining life and failure mode with multivariate statistical process control (MSPC).

**Status** (re-evaluated every hour for every running pump)

| Status | Rule | What to do |
|---|---|---|
| **Critical** | Alert **and** median remaining life ≤ 72 h | Intervene within 24-48 h; prepare the standby pump |
| **Alert** | Hybrid 7-day failure risk ≥ {THRESHOLD:.0%}, the cost-optimal threshold | Schedule the repair in the next planning window; order parts |
| **Watch** | Risk ≥ {THRESHOLD / 2:.0%} (half the threshold) **or** MSPC ≥ 1.5x its 99% control limit | Take a route vibration reading; review the trend daily |
| **Normal** | None of the above | Normal monitoring |
| **Offline** | Pump stopped (repair, PM or process outage) | Not scored |

**Where the alert threshold comes from.** It was chosen on the training fleet to minimise total maintenance
cost (missed failures vs planned repairs vs wasted inspections), within a budget of at most one nuisance alert
per pump every two years.

**Training vs held-out pumps.** {METRICS.get('data', {}).get('n_train_assets', 32)} pumps were used for
training, and their scores here are *out-of-fold*: each was scored by a model that never saw it.
{METRICS.get('data', {}).get('n_test_assets', 16)} pumps were held out completely. Their numbers are the honest
test of how Sentinel would do on a new unit.

**Remaining life and failure mode** are conditional on a failure developing. They are shown only once a pump is
on Watch or worse; a healthy pump simply has more than 30 days.

**Top drivers** are the signals furthest from that pump's own healthy baseline after its last maintenance
(robust z-scores; ±2σ or more is listed).

**Replay.** Pick any past date and hour. Every panel is recomputed from data up to that hour, as the control
room would have seen it.

**Data.** The plant data is *simulated*: a physics-informed model of a 48-pump fleet over one year, with four
failure modes, sudden failures, process outages, sensor faults and a maintenance log. Real historian data
cannot be published. The pipeline is the same one you would run on historian exports.
"""
    )
