"""Live Monitor: replay a held-out pump hour by hour, the way the control room would have seen it.

The point of a replay is to make the *timeline* of predictive maintenance tangible: the quiet weeks,
the first alert, the work order with the likely failure mode, the remaining-life estimate shrinking,
and finally the trip (with or without a warning). It is also an honesty check, so the page never
peeks at the future: every panel is built only from data with ``hour <= cursor``. Alert raises
come from ``alerts.csv`` but are shown only once their raise hour has passed, and an alert's
active span is clipped at the cursor.

Playback uses ``st.fragment(run_every=...)``: while playing, only the monitor panel re-runs once a
second and advances the cursor; when paused, ``run_every`` is ``None`` so nothing refreshes. The
replay pauses itself when the pump trips, so the outcome is not scrolled past.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ folder
import common as C

C.page_setup("Live Monitor", ":material/sensors:")
C.require_artifacts()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from sentinel_pdm.config import Config  # noqa: E402
from sentinel_pdm.features import SIGNALS  # noqa: E402

# --------------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------------
M = C.load_metrics()
CFG = Config.from_dict(M.get("config", {}))
THR = float(M.get("thresholds", {}).get("hybrid", 0.5))
VERSION = str(M.get("generated_at", ""))
LEAD_IN_H = 21 * 24                       # default replay start: 3 weeks before the chosen failure
TRACE_H = 21 * 24                         # risk trace window
SPARK_H = 7 * 24                          # sensor sparkline window
TICK_S = 1.0                              # seconds between auto-advances while playing
REPAIRED_H = 72                           # how long a completed repair stays on screen
SPEEDS = [1, 2, 3, 6, 12, 24]             # hours advanced per tick
SPARKS = ["vib_rms", "vib_hf", "vib_2x", "bearing_temp", "motor_temp", "current_imbalance",
          "suction_pressure", "flow"]     # one or more leading indicators for every failure mode
PROB_COLS = [f"prob_{m}" for m in C.FAILURE_MODES]
PRED_COLS = ["asset_id", "hour", "timestamp", "running", "risk", "rul_p10", "rul_p50", "rul_p90", *PROB_COLS,
             "mspc_score", "pred_mode", "status", *[f"z_{s}" for s in SIGNALS]]


# --------------------------------------------------------------------------------------------
# data (cached per pump)
# --------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def pump_history(asset_id: str, version: str) -> pd.DataFrame:
    """One pump's hourly model outputs joined with its cleaned sensor values."""
    p = C.load_predictions(PRED_COLS)
    p = p[p["asset_id"] == asset_id]
    s = C.load_clean(["asset_id", "hour", *SPARKS])
    s = s[s["asset_id"] == asset_id].drop(columns="asset_id")
    out = p.merge(s, on="hour", how="left").sort_values("hour").reset_index(drop=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out


@st.cache_data(show_spinner=False)
def test_pumps(version: str) -> pd.DataFrame:
    assets = C.load_assets()
    return assets[assets["split"] == "test"].sort_values("asset_id").reset_index(drop=True)


def pump_events(asset_id: str) -> pd.DataFrame:
    ev = C.load_events()
    return ev[ev["asset_id"] == asset_id].sort_values("hour").reset_index(drop=True)


def pump_raises(asset_id: str) -> pd.DataFrame:
    """Sentinel (hybrid) alert raises for the pump, flagged when they continue an earlier raise."""
    al = C.load_alerts()
    al = al[(al["asset_id"] == asset_id) & (al["method"] == "hybrid") & (al["split"] == "test")]
    al = al.sort_values("start_hour").reset_index(drop=True)
    prev_end = al["end_hour"].shift(1)
    al["continues"] = (al["start_hour"] == prev_end + 1).fillna(False).astype(bool)
    nxt = al["continues"].shift(-1).fillna(False).astype(bool)
    # an alert closes once the score has stayed below threshold for clear_h hours
    al["closed_at"] = np.where(nxt, np.nan, al["end_hour"] + CFG.alerts.clear_h)
    return al


def hybrid_outcomes() -> pd.DataFrame:
    fo = C.load_failure_outcomes()
    return fo[(fo["method"] == "hybrid") & (fo["split"] == "test")].reset_index(drop=True)


def showcase_failure() -> pd.Series | None:
    """A representative caught failure: lead time closest to the fleet median (not the best case)."""
    fo = hybrid_outcomes()
    caught = fo[fo["caught"].astype(bool) & (fo["hour"] >= LEAD_IN_H)]
    if caught.empty:
        return None
    med = caught["lead_h"].median()
    return caught.loc[(caught["lead_h"] - med).abs().idxmin()]


# --------------------------------------------------------------------------------------------
# replay state
# --------------------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("lm_playing", False)


def _advance(hours: int) -> bool:
    """Move the cursor forward; stop on a trip or at the end of the record. Returns True if it paused."""
    cur = int(ss["lm_cursor"])
    target = min(cur + hours, int(ss["lm_end"]))
    trips = [f for f in ss.get("lm_trip_hours", []) if cur < f <= target]
    if trips:
        target = trips[0]
    ss["lm_cursor"] = target
    if trips or target >= int(ss["lm_end"]):
        ss["lm_playing"] = False
        return True
    return False


def _toggle() -> None:
    ss["lm_playing"] = not ss["lm_playing"]


def _step(hours: int) -> None:
    ss["lm_playing"] = False
    _advance(hours)


def _reset() -> None:
    ss["lm_playing"] = False
    ss["lm_cursor"] = int(ss["lm_start"])
    ss["lm_replay"] = ss.get("lm_replay", 0) + 1


# --------------------------------------------------------------------------------------------
# setup
# --------------------------------------------------------------------------------------------
with C.ui.loading("Reading the pump's history", "title", "controls", "panels", "chart", key="live"):
    pumps = test_pumps(VERSION)
    outcomes = hybrid_outcomes()
    if not pumps.empty:
        pump_history(str(ss.get("lm_asset") or pumps["asset_id"].iloc[0]), VERSION)
if pumps.empty:
    st.warning("No held-out test pumps in this run.")
    st.stop()
fail_count = outcomes.groupby("asset_id").size()
show = showcase_failure()
pump_ids = pumps["asset_id"].tolist()
default_pump = pump_ids.index(show["asset_id"]) if show is not None and show["asset_id"] in pump_ids else 0
pump_info = pumps.set_index("asset_id")


def pump_label(a: str) -> str:
    r = pump_info.loc[a]
    n = int(fail_count.get(a, 0))
    return f"{a} · {r['service']} · {n} failure{'s' if n != 1 else ''}"


C.ui.title("Replay a pump, hour by hour",
           "Watch the quiet weeks, the first alert and the repair as the control room would have seen them. Only data "
           "up to the replay clock is shown, on a pump the models never saw.")
with C.ui.reveal(1, "setup"):
    c_pump, c_start, c_speed = st.columns([3, 3.4, 2], gap="medium")
    asset = c_pump.selectbox("Held-out pump", pump_ids, index=default_pump, format_func=pump_label, key="lm_asset")
    hist = pump_history(asset, VERSION)
    events = pump_events(asset)
    record_end = int(hist["hour"].max())

    starts: list[tuple[str, int]] = []
    for e in events.itertuples():
        when = str(e.timestamp)[:10]
        if e.event_type == "failure":
            starts.append((f"3 weeks before the {e.mode} failure ({when})", max(int(e.hour) - LEAD_IN_H, 0)))
        elif e.mode != "none":
            starts.append((f"3 weeks before PM that found {e.mode} ({when})", max(int(e.hour) - LEAD_IN_H, 0)))
    starts.append(("Start of the record", 0))
    starts.append(("Custom day...", -1))
    default_start = 0
    pump_fo = outcomes[outcomes["asset_id"] == asset]
    caught = pump_fo[pump_fo["caught"].astype(bool)]
    if show is not None and show["asset_id"] == asset:
        pick = show
    elif not caught.empty:
        pick = caught.iloc[0]
    elif not pump_fo.empty:
        pick = pump_fo.iloc[0]
    else:
        pick = None
    if pick is not None:
        default_start = next((i for i, (_, h) in enumerate(starts) if h == max(int(pick["hour"]) - LEAD_IN_H, 0)), 0)
    start_i = c_start.selectbox("Start the replay", range(len(starts)), index=default_start,
                           format_func=lambda i: starts[i][0], key=f"lm_start_{asset}")
    start_hour = starts[start_i][1]
    if start_hour < 0:
        day = st.slider("Start day of the year", 0, max(record_end // 24, 0), 0, key=f"lm_day_{asset}")
        start_hour = int(day) * 24
    speed = c_speed.select_slider("Playback speed", options=SPEEDS, value=6, key="lm_speed",
                             format_func=lambda h: f"{h} h per second")

anchor = (asset, start_hour)
if ss.get("lm_anchor") != anchor:          # new pump or new start point: rewind and pause
    ss["lm_anchor"] = anchor
    ss["lm_replay"] = ss.get("lm_replay", 0) + 1
    ss["lm_cursor"] = start_hour
    ss["lm_playing"] = False
ss["lm_start"] = start_hour
ss["lm_end"] = record_end
ss["lm_trip_hours"] = sorted(int(h) for h in events.loc[events["event_type"] == "failure", "hour"])
ss["lm_cursor"] = int(min(max(int(ss["lm_cursor"]), 0), record_end))

# --------------------------------------------------------------------------------------------
# transport controls
# --------------------------------------------------------------------------------------------
info = pump_info.loc[asset]
playing = bool(ss["lm_playing"])
at_end = int(ss["lm_cursor"]) >= record_end
with C.ui.reveal(2, "transport"):
    b1, b2, b3, b4 = st.columns([1.5, 1.2, 1, 3], vertical_alignment="center")
    with b1.container(key="swap-play"):
        st.button("Pause" if playing else "Play", icon=":material/pause:" if playing else ":material/play_arrow:",
                  on_click=_toggle, disabled=at_end and not playing, key="lm_toggle", width="stretch", type="primary")
    b2.button(f"Step {speed} h", icon=":material/skip_next:", on_click=_step, args=(speed,), disabled=at_end,
              key="lm_step", width="stretch")
    b3.button("Start over", on_click=_reset, key="lm_reset", width="stretch", type="tertiary")
    b4.caption("Pauses by itself when the pump trips.")


# --------------------------------------------------------------------------------------------
# panels
# --------------------------------------------------------------------------------------------
def risk_panel(now: pd.Series) -> None:
    """The one figure to watch, its position between the limits, and what it means for planning."""
    risk, status = float(now["risk"]), str(now["status"])
    running = np.isfinite(risk)
    watch = running and risk >= THR / 2
    mode = str(now["pred_mode"])
    life = C.fmt_hours(float(now["rul_p50"])) if watch and np.isfinite(now["rul_p50"]) else "> 30 days" if running else "-"
    life_note = (f"median life left ({C.fmt_hours(float(now['rul_p10']))} to {C.fmt_hours(float(now['rul_p90']))})"
                 if watch else "remaining life")
    if watch:
        p_mode = float(now.get(f"prob_{mode}", np.nan))
        what = C.MODE_SHORT.get(mode, mode)
        what_note = "likely failure mode" + (f" ({p_mode:.0%})" if np.isfinite(p_mode) else "")
    else:
        what, what_note = ("No fault developing", "likely failure mode") if running else ("Stopped", "not scored")
    figure = f"{risk:.0%}" if running else "Offline"
    C.ui.panel(
        "Failure risk, next 7 days",
        f"<div class='sp-risk {C.ui.status_class(status)}' data-roll='lm-risk'>{figure}</div>"
        + C.ui.health_bar(risk, status, [(THR / 2, "Watch"), (THR, "Alert")], key="lm-bar")
        + f"<div class='sp-figs'><span><b>{C.ui.esc(life)}</b>{C.ui.esc(life_note)}</span>"
          f"<span><b>{C.ui.esc(what)}</b>{C.ui.esc(what_note)}</span></div>",
        C.ui.badge(status, "lm-status"))


def risk_trace(past: pd.DataFrame, raises: pd.DataFrame, trips: pd.DataFrame, cursor: int) -> go.Figure:
    lo = max(cursor - TRACE_H, int(past["hour"].min()))
    w = past[past["hour"] >= lo]
    fig = go.Figure()
    for r in raises.itertuples():
        end = min(r.end_hour, cursor)
        if end >= lo:
            fig.add_vrect(x0=C.hour_to_timestamp(max(r.start_hour, lo)), x1=C.hour_to_timestamp(end),
                          fillcolor=C.STATUS_COLORS["Alert"], opacity=0.12, line_width=0, layer="below")
    fig.add_scatter(x=w["timestamp"], y=w["risk"], mode="lines", name="Sentinel risk", connectgaps=False,
                    line=dict(color=C.ACCENT, width=2), hovertemplate="%{x|%b %d %H:%M}<br>risk %{y:.1%}<extra></extra>")
    fig.add_hline(y=THR, line=dict(color=C.T.TRUTH, dash="dash", width=1),
                  annotation_text=f"alert {THR:.0%}", annotation_position="top left")
    fig.add_hline(y=THR / 2, line=dict(color=C.STATUS_COLORS["Watch"], dash="dot", width=1),
                  annotation_text="watch", annotation_position="bottom left")
    for t in trips.itertuples():
        if lo <= t.hour <= cursor:
            ts = C.hour_to_timestamp(t.hour)
            fig.add_vline(x=ts, line=dict(color=C.T.FAILURE, width=2))
            fig.add_annotation(x=ts, y=1, yref="paper", text="trip", showarrow=False, yanchor="bottom",
                               font=dict(color=C.T.FAILURE))
    fig.update_layout(title="Risk, last 21 days (shaded: alert active)", showlegend=False,
                      yaxis=dict(range=[0, 1.02], tickformat=".0%", title=None),
                      xaxis=dict(range=[C.hour_to_timestamp(lo), C.hour_to_timestamp(cursor + 6)]))
    return C.style_fig(fig, height=358, legend_top=False)


def sparklines(past: pd.DataFrame, cursor: int) -> go.Figure:
    w = past[past["hour"] > cursor - SPARK_H]
    titles = []
    for s in SPARKS:
        label, unit = C.SIGNAL_INFO[s]
        last = w[s].dropna()
        val = f"{last.iat[-1]:.2f} {unit}".strip() if len(last) else "no data"
        titles.append(f"{label}<br><b>{val}</b>")
    fig = make_subplots(rows=2, cols=4, subplot_titles=titles, vertical_spacing=0.22, horizontal_spacing=0.06)
    for i, s in enumerate(SPARKS):
        r, c = i // 4 + 1, i % 4 + 1
        fig.add_scatter(x=w["timestamp"], y=w[s], mode="lines", line=dict(color=C.T.SIGNAL, width=1.6),
                        connectgaps=False, showlegend=False,
                        hovertemplate="%{x|%b %d %H:%M}<br>%{y:.2f} " + C.SIGNAL_INFO[s][1] + "<extra></extra>",
                        row=r, col=c)
        if s == "vib_rms" and w[s].max() > 0.8 * C.ISO_ZONE_LIMITS["B/C"]:
            for zone in ("B/C", "C/D"):
                fig.add_hline(y=C.ISO_ZONE_LIMITS[zone], line=dict(color=C.T.FAILURE if zone == "C/D" else C.STATUS_COLORS["Watch"],
                                                                   dash="dot", width=1), row=r, col=c)
    fig.update_annotations(font=dict(size=12, color=C.T.INK_2))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(nticks=3, tickfont=dict(size=10))
    return C.style_fig(fig, height=330, legend_top=False).update_layout(margin=dict(l=24, r=24, t=64, b=20))


def event_log(past: pd.DataFrame, raises: pd.DataFrame, events: pd.DataFrame, start: int, cursor: int) -> str:
    """What happened between the replay start and the cursor, newest first (HTML list)."""
    rows: list[tuple[int, str, str]] = [(start, "", "Replay started")]      # hour, severity, HTML text
    by_hour = past.set_index("hour")
    for r in raises.itertuples():
        if start <= r.start_hour <= cursor:
            at = by_hour.loc[r.start_hour] if r.start_hour in by_hour.index else None
            mode = C.MODE_LABELS.get(at["pred_mode"], at["pred_mode"]).lower() if at is not None else "unknown"
            risk = f", risk {at['risk']:.0%}" if at is not None and np.isfinite(at["risk"]) else ""
            if r.continues:
                rows.append((r.start_hour, "Alert", f"<b>Alert re-issued</b>, still active after "
                                                    f"{CFG.alerts.realert_h // 24} days: new work request"))
            else:
                rows.append((r.start_hour, "Alert", f"<b>Alert raised</b>: likely {C.ui.esc(mode)}{risk}"))
        if np.isfinite(r.closed_at) and start <= r.closed_at <= cursor:
            rows.append((int(r.closed_at), "Normal", f"Alert closed, risk below threshold for {CFG.alerts.clear_h} h"))
    maint = []
    for e in events.itertuples():
        maint += [int(e.hour), int(e.end_hour)]
        found = "no defect" if e.mode == "none" else C.MODE_LABELS.get(e.mode, e.mode).lower()
        if start <= e.hour <= cursor:
            if e.event_type == "failure":
                rows.append((int(e.hour), "Critical", f"<b>Pump tripped</b>: {C.ui.esc(found)} ({C.ui.esc(e.event_id)})"))
            else:
                rows.append((int(e.hour), "Offline", f"Preventive maintenance started ({C.ui.esc(e.event_id)}), found "
                                                     f"{C.ui.esc(found)}"))
        if start <= e.end_hour <= cursor:
            rows.append((int(e.end_hour), "Normal", f"Back in service after {int(e.downtime_h)} h"))
    # process stops / restarts that are not maintenance (operators see these too)
    run = past[["hour", "running"]]
    change = run[run["running"].diff().fillna(0) != 0]
    for h, r in zip(change["hour"], change["running"]):
        if start < h <= cursor and not any(abs(h - m) <= 1 for m in maint):
            rows.append((int(h), "Offline", "Pump restarted" if r == 1 else "Pump stopped by operations"))
    items = "".join(f"<li class='{C.ui.status_class(sev) if sev else ''}'><time>{C.hour_to_timestamp(h):%d %b %H:%M}</time>"
                    f"<i></i><span>{text}</span></li>" for h, sev, text in sorted(rows, key=lambda x: -x[0]))
    return f"<ul class='sp-log' tabindex='0' aria-label='Event log'>{items}</ul>"


def work_order(now: pd.Series, raised_hour: int) -> None:
    """The open work request. It stays open (with its actions) while the alert is active, even if the
    risk dips below the threshold for a few hours before the alert clears."""
    rec_status = now["status"] if now["status"] in ("Alert", "Critical") else "Alert"
    rec = C.recommendation(now["pred_mode"], rec_status, float(now["rul_p10"]))
    actions = "".join(f"<li>{C.ui.esc(a)}</li>" for a in rec["actions"])
    C.ui.panel(
        f"Work request WR-{now['asset_id']}-{raised_hour}",
        f"<p><b>{C.ui.esc(rec['mode_label'])}.</b> {C.ui.esc(rec['when'])}</p><ol>{actions}</ol>"
        f"<p class='soft'>Typical evidence: {C.ui.esc(rec['evidence'])}</p>",
        f"<span class='soft'>Raised by Sentinel {C.hour_to_timestamp(raised_hour):%d %b %Y, %H:%M}</span>")


def trip_report(t: pd.Series) -> None:
    """The outcome, stated as plainly for a miss as for a catch."""
    fo = outcomes[outcomes["event_id"] == t["event_id"]]
    o = fo.iloc[0] if not fo.empty else None
    if o is not None and bool(o["caught"]):
        verdict = C.ui.tag(f"Warned {C.fmt_hours(float(o['lead_h']))} ahead", "Normal")
        text = (f"The first alert came on {C.hour_to_timestamp(int(t['hour'] - o['lead_h'])):%d %b at %H:%M}: enough time to "
                "stage parts and plan the repair instead of a breakdown.")
    elif o is not None and bool(o["late_only"]):
        verdict = C.ui.tag("Warned too late", "Watch")
        text = f"Sentinel alerted less than {CFG.alerts.min_lead_h} h before the trip, too late to plan."
    elif not bool(t["predictable"]):
        verdict = C.ui.tag("No warning", "Critical")
        text = ("A sudden failure (process upset, foreign object) has no measurable precursor. No monitoring system could "
                "have seen it coming.")
    else:
        verdict = C.ui.tag("Missed", "Critical")
        text = "Sentinel did not raise an actionable alert before this failure."
    what = C.MODE_LABELS.get(t["mode"], t["mode"]).lower()
    C.ui.panel(f"{asset} tripped: {what}",
               f"<p>{C.ui.esc(text)}</p><p class='soft'>{C.hour_to_timestamp(int(t['hour'])):%d %b %Y, %H:%M}, "
               f"{C.ui.esc(t['event_id'])}. Out of service for {int(t['downtime_h'])} h.</p>", verdict)


@st.fragment(run_every=TICK_S if ss["lm_playing"] else None)
def monitor() -> None:
    """The live panel. On timed re-runs (playing) it advances the clock first, then redraws."""
    if ss["lm_playing"] and not ss.pop("lm_full_run", False):
        if _advance(int(ss["lm_speed"])):
            st.rerun(scope="app")            # paused itself: re-run the page so the timer stops
    cursor = int(ss["lm_cursor"])
    start = int(ss["lm_start"])
    past = hist[hist["hour"] <= cursor]
    now = past.iloc[-1]
    raises = pump_raises(asset)
    raises = raises[raises["start_hour"] <= cursor]
    trips = events[events["event_type"] == "failure"]

    risk = float(now["risk"])
    elapsed = cursor - start
    st.html(f"<div class='sp-clock'><b>{now['timestamp']:%a %d %b %Y, %H:%M}</b>"
            f"<span>{elapsed / 24:.1f} days into the replay of {C.ui.esc(asset)}, {C.ui.esc(info['unit'])}, criticality "
            f"{C.ui.esc(info['criticality'])}, {info['motor_kw']:.0f} kW</span></div>")
    st.progress(min(max(elapsed / max(record_end - start, 1), 0.0), 1.0))

    # alert state, known at the cursor: last raise not yet closed
    alert_hour = None
    if not raises.empty:
        last = raises.iloc[-1]
        closed = np.isfinite(last["closed_at"]) and last["closed_at"] <= cursor
        if not closed:
            first = last
            for r in raises.iloc[::-1].itertuples():   # walk back over re-issues to the original raise
                first = r
                if not r.continues:
                    break
            alert_hour = int(first.start_hour)

    c_risk, c_why = st.columns([3, 2], gap="medium")
    with c_risk:
        risk_panel(now)
    with c_why:
        drivers = C.top_drivers(now, n=4) if np.isfinite(risk) else []
        C.ui.panel("Furthest from healthy", C.ui.driver_list(drivers) if drivers else
                   "<p class='soft'>" + ("Every signal is within ±2σ of this pump's healthy baseline." if np.isfinite(risk)
                                         else "No readings while the pump is stopped.") + "</p>")

    tripped = trips[(trips["hour"] <= cursor) & (trips["end_hour"] > cursor)]
    repaired = trips[(trips["hour"] >= start) & (trips["end_hour"] <= cursor) & (trips["end_hour"] > cursor - REPAIRED_H)]
    if not tripped.empty:
        trip_report(tripped.iloc[-1])
    elif alert_hour is not None and np.isfinite(risk):
        work_order(now, alert_hour)
    elif not repaired.empty:
        t = repaired.iloc[-1]
        fo = outcomes[(outcomes["event_id"] == t["event_id"]) & outcomes["caught"].astype(bool)]
        if not fo.empty:           # only a warned failure is a job well done; a missed one just ends in the log
            C.ui.success(f"Work order closed, {asset} is back in service",
                         f"{C.MODE_LABELS.get(t['mode'], t['mode'])} repaired in {int(t['downtime_h'])} h. Sentinel had "
                         f"warned {C.fmt_hours(float(fo.iloc[0]['lead_h']))} ahead.",
                         event_id=f"lm-{t['event_id']}-{ss['lm_replay']}", confetti=True)

    t1, t2 = st.columns([5, 3], gap="medium")
    C.chart(risk_trace(past, raises, trips, cursor), "lm_trace", t1)
    with t2:
        C.ui.panel("Event log", event_log(past, raises, events, start, cursor))
    C.chart(sparklines(past, cursor), "lm_sparks")
    st.caption("Key sensors over the last 7 days (cleaned historian data). Vibration lines: ISO 10816-3 zone "
               "boundaries B/C and C/D, shown once vibration approaches them.")


ss["lm_full_run"] = True       # tells the fragment this run came from the page, not the timer
with st.container(key="live-panels"):
    monitor()
