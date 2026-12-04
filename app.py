"""
Flight Delay and Passenger Traffic Analytics Dashboard
Codegnan Hackathon - Team Code Vanguards

Run:  streamlit run app.py
"""
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

import anomaly
import auth
import cleaning
import db
import kpis
import report
from sample_data import make_airlines, make_sample

DATA_PATH = os.path.join("data", "cleaned_flights.csv.gz")
REPORT_PATH = os.path.join("data", "cleaning_report.json")
SLOT_ORDER = ["Morning", "Afternoon", "Evening", "Night"]

st.set_page_config(page_title="Flight Delay Analytics", page_icon="✈️", layout="wide")
auth.init_users()


# =============================================================================
# Login / registration
# =============================================================================
def login_screen():
    st.title("✈️ Flight Delay & Passenger Traffic Analytics")
    st.caption("Internal tool for Operations Analysts")
    tab_login, tab_register = st.tabs(["Login", "Register (Analyst)"])

    with tab_login:
        u = st.text_input("Username", key="login_user")
        p = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login", type="primary"):
            role = auth.verify(u, p)
            if role:
                st.session_state["user"] = u.strip().lower()
                st.session_state["role"] = role
                st.rerun()
            else:
                st.error("Wrong username or password.")
        st.caption("Demo accounts: admin / Admin@123  (upload data)  |  analyst / Analyst@123")

    with tab_register:
        nu = st.text_input("Choose a username", key="reg_user")
        np_ = st.text_input("Choose a password (6+ characters)", type="password", key="reg_pass")
        if st.button("Create account"):
            ok, msg = auth.create_user(nu, np_, "Analyst")
            (st.success if ok else st.error)(msg)


if "user" not in st.session_state:
    login_screen()
    st.stop()

role = st.session_state["role"]


# =============================================================================
# Data loading (cached)
# =============================================================================
@st.cache_data(show_spinner="Loading data...")
def load_data(mtime: float) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "month_start"])
    df["hour"] = df["hour"].astype("Int64")
    df["flight_number"] = df["flight_number"].astype(str)      # CSV reload makes it a number
    return df


def get_data():
    if not os.path.exists(DATA_PATH):
        return None
    return load_data(os.path.getmtime(DATA_PATH))


def get_cleaning_report():
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH) as f:
            return json.load(f)
    return None


def save_dataset(clean: pd.DataFrame, rep: dict):
    os.makedirs("data", exist_ok=True)
    clean.to_csv(DATA_PATH, index=False, compression="gzip")
    with open(REPORT_PATH, "w") as f:
        json.dump(rep, f)
    with st.spinner("Saving Flights / Airlines / Routes / DelayRecords to SQLite..."):
        db.save_entities(clean)
    st.cache_data.clear()
    st.session_state.pop("flags_result", None)


# =============================================================================
# Sidebar: navigation + filters
# =============================================================================
st.sidebar.title("✈️ Flight Delay Analytics")
st.sidebar.write(f"👤 **{st.session_state['user']}**  ({role})")
if st.sidebar.button("Logout"):
    for k in ["user", "role", "flags_result"]:
        st.session_state.pop(k, None)
    st.rerun()
st.sidebar.divider()

pages = ["1. Data ingestion & cleaning", "2. On-time performance KPIs",
         "3. Delay anomaly detection", "4. Drill-down & report export"]
page = st.sidebar.radio("Module", pages)

raw_df = get_data()


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.divider()
    st.sidebar.subheader("Filters")
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        start, end = rng
    else:
        start, end = dmin, dmax
    names = sorted(df["airline_name"].unique())
    chosen = st.sidebar.multiselect("Airlines", names, default=names)
    thr = st.sidebar.slider("On-time if delay ≤ (minutes)", 0, 60, 15, step=5)

    out = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)
             & (df["airline_name"].isin(chosen))]
    out = kpis.apply_threshold(out, thr)
    st.session_state["on_time_minutes"] = thr
    st.sidebar.caption(f"{len(out):,} flights selected")
    return out


def need_data():
    st.warning("No dataset loaded yet. Ask the Admin to upload one in "
               "**1. Data ingestion & cleaning** (or use the demo data button there).")
    st.stop()


def chart(fig):
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")


# =============================================================================
# PAGE 1 - Data ingestion & cleaning
# =============================================================================
def page_ingestion():
    st.header("1. Data ingestion & cleaning")

    if role != "Admin":
        st.info("Only the **Admin** can upload data. You can use the other modules "
                "once a dataset is loaded.")
    else:
        st.write("Upload a flight schedule / delay CSV (Kaggle *2015 Flight Delays* "
                 "`flights.csv` format, or a CSV with flight number, airline, origin, "
                 "destination, scheduled & actual times).")
        st.caption("Tip: the full Kaggle file has 5.8M rows. Run `python tools/sample_kaggle.py` "
                   "first to make a smaller `flights_sample.csv`, or use the row limit below.")

        c1, c2 = st.columns(2)
        flights_file = c1.file_uploader("Flights CSV", type="csv")
        airlines_file = c2.file_uploader("Airlines CSV (optional: IATA_CODE, AIRLINE)", type="csv")
        limit = st.number_input("Use at most this many rows (random sample, 0 = all)",
                                min_value=0, value=300000, step=50000)

        b1, b2 = st.columns(2)
        if b1.button("Clean & process uploaded file", type="primary", disabled=flights_file is None):
            try:
                with st.spinner("Reading and cleaning..."):
                    raw = cleaning.load_csv(flights_file, sample_n=int(limit) or None)
                    airlines = pd.read_csv(airlines_file) if airlines_file else None
                    clean, rep = cleaning.clean_flights(raw, airlines)
                save_dataset(clean, rep)
                st.success("Dataset cleaned and saved. Open the next modules from the sidebar.")
            except Exception as e:
                st.error(f"Could not process the file: {e}")

        if b2.button("Load DEMO data (no file needed)"):
            with st.spinner("Generating demo data..."):
                clean, rep = cleaning.clean_flights(make_sample(60000), make_airlines())
            save_dataset(clean, rep)
            st.success("Demo dataset loaded (synthetic data, for testing only).")

    # ---- show current dataset ---------------------------------------------
    df, rep = get_data(), get_cleaning_report()
    if df is None:
        return
    st.divider()
    st.subheader("Current dataset")
    if rep:
        m = st.columns(5)
        m[0].metric("Rows uploaded", f"{rep['rows_uploaded']:,}")
        m[1].metric("Duplicates removed", f"{rep['duplicates_removed']:,}")
        m[2].metric("Cancelled (excluded)", f"{rep['cancelled_flights']:,}")
        m[3].metric("Missing delay/date removed", f"{rep['rows_missing_delay_or_date_removed']:,}")
        m[4].metric("Rows analysed", f"{rep['rows_final']:,}")
        st.caption(f"Date range: {rep['date_from']} → {rep['date_to']}  |  "
                   f"{rep['airlines']} airlines  |  {rep['routes']} routes")
    st.write("**Cleaning steps applied:** column names standardised, duplicates dropped, "
             "cancelled flights excluded, missing delays removed, route / time-slot / season "
             "features created, early arrivals counted as 0 delay for averages.")
    st.dataframe(df.head(50), width="stretch", hide_index=True)


# =============================================================================
# PAGE 2 - KPI dashboard
# =============================================================================
def page_kpis():
    st.header("2. On-time performance KPIs")
    if raw_df is None:
        need_data()
    df = sidebar_filters(raw_df)
    if df.empty:
        st.warning("No flights match the filters.")
        st.stop()

    o = kpis.overall_kpis(df)
    thr = st.session_state["on_time_minutes"]
    m = st.columns(5)
    m[0].metric("Flights", f"{o['flights']:,}")
    m[1].metric("On-time performance", f"{o['on_time_pct']:.1f}%", help=f"Delay ≤ {thr} min")
    m[2].metric("Avg delay (all flights)", f"{o['avg_delay']:.1f} min")
    m[3].metric("Avg delay (late flights)", f"{o['avg_delay_when_late']:.1f} min")
    m[4].metric("90th percentile delay", f"{o['p90_delay']:.0f} min")

    tabs = st.tabs(["Trend", "Airlines", "Routes", "Time of day", "Delay reasons", "Seasonal"])

    with tabs[0]:
        span = (df["date"].max() - df["date"].min()).days
        default = 0 if span < 62 else 2
        freq = st.radio("Group by", ["Daily", "Weekly", "Monthly"], index=default, horizontal=True)
        t = kpis.trend(df, freq)
        chart(px.line(t, x="period", y="on_time_pct", markers=True,
                      title="On-time performance (%) over time",
                      labels={"period": "", "on_time_pct": "On-time %"}))
        chart(px.line(t, x="period", y="avg_delay", markers=True,
                      title="Average delay (min) over time",
                      labels={"period": "", "avg_delay": "Avg delay (min)"}))

    with tabs[1]:
        a = kpis.group_kpis(df, "airline_name").sort_values("on_time_pct")
        c1, c2 = st.columns(2)
        with c1:
            chart(px.bar(a, x="on_time_pct", y="airline_name", orientation="h",
                         title="On-time % by airline", text="on_time_pct",
                         labels={"on_time_pct": "On-time %", "airline_name": ""}))
        with c2:
            chart(px.bar(a.sort_values("avg_delay"), x="avg_delay", y="airline_name",
                         orientation="h", title="Average delay (min) by airline",
                         text="avg_delay", labels={"avg_delay": "Avg delay (min)", "airline_name": ""}))
        st.dataframe(a.sort_values("on_time_pct", ascending=False), width="stretch", hide_index=True)

    with tabs[2]:
        c1, c2 = st.columns(2)
        min_f = c1.slider("Minimum flights per route", 10, 500, 50, step=10)
        top_n = c2.slider("Routes to show", 5, 30, 10)
        r = kpis.group_kpis(df, "route", min_flights=min_f)
        if r.empty:
            st.info("No routes have that many flights. Lower the minimum.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                w = r.sort_values("avg_delay", ascending=False).head(top_n).sort_values("avg_delay")
                chart(px.bar(w, x="avg_delay", y="route", orientation="h", text="avg_delay",
                             title=f"Top {top_n} routes - highest average delay",
                             labels={"avg_delay": "Avg delay (min)", "route": ""}))
            with c2:
                b = r.sort_values("avg_delay").head(top_n).sort_values("avg_delay", ascending=False)
                chart(px.bar(b, x="avg_delay", y="route", orientation="h", text="avg_delay",
                             title=f"Top {top_n} routes - lowest average delay",
                             labels={"avg_delay": "Avg delay (min)", "route": ""}))
            st.dataframe(r.sort_values("avg_delay", ascending=False), width="stretch", hide_index=True)

    with tabs[3]:
        s = kpis.group_kpis(df, "time_slot")
        c1, c2 = st.columns(2)
        with c1:
            chart(px.bar(s, x="time_slot", y="avg_delay", text="avg_delay",
                         category_orders={"time_slot": SLOT_ORDER},
                         title="Average delay by time of day",
                         labels={"time_slot": "", "avg_delay": "Avg delay (min)"}))
        with c2:
            chart(px.bar(s, x="time_slot", y="on_time_pct", text="on_time_pct",
                         category_orders={"time_slot": SLOT_ORDER},
                         title="On-time % by time of day",
                         labels={"time_slot": "", "on_time_pct": "On-time %"}))
        h = kpis.group_kpis(df.assign(hour=df["hour"].astype("float")), "hour")
        chart(px.line(h, x="hour", y="avg_delay", markers=True,
                      title="Average delay by scheduled departure hour",
                      labels={"hour": "Hour of day", "avg_delay": "Avg delay (min)"}))
        hm = kpis.hour_dow_heatmap(df)
        chart(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                        title="Average delay (min): day of week × hour",
                        labels=dict(x="Hour", y="", color="Avg delay")))

    with tabs[4]:
        rs = kpis.delay_reasons(df)
        if rs.empty:
            st.info("This dataset has no delay-reason columns (weather, airline, late aircraft...).")
        else:
            c1, c2 = st.columns(2)
            with c1:
                chart(px.pie(rs, names="reason", values="delay_minutes", hole=0.4,
                             title="Share of total delay minutes by reason"))
            with c2:
                st.dataframe(rs, width="stretch", hide_index=True)
            st.caption("Reason data is only recorded for flights delayed 15+ minutes.")

    with tabs[5]:
        if df["month"].nunique() < 4:
            st.info("Seasonal view needs at least a few months of data.")
        else:
            sea = kpis.season_summary(df)
            c1, c2 = st.columns(2)
            with c1:
                chart(px.bar(sea, x="season", y="on_time_pct", text="on_time_pct",
                             title="On-time % by season",
                             labels={"season": "", "on_time_pct": "On-time %"}))
            with c2:
                ms = kpis.monsoon_summary(df)
                chart(px.bar(ms, x="period", y="avg_delay", text="avg_delay",
                             title="Monsoon months (Jun-Sep) vs rest of year",
                             labels={"period": "", "avg_delay": "Avg delay (min)"}))
            mo = kpis.group_kpis(df, "month")
            chart(px.bar(mo, x="month", y="avg_delay", title="Average delay by month",
                         labels={"month": "Month", "avg_delay": "Avg delay (min)"}))


# =============================================================================
# PAGE 3 - Anomaly detection engine
# =============================================================================
def run_detection(df, level, method, thr, iqr_k, contamination, min_flights):
    stats = anomaly.build_stats(df, level)
    res = anomaly.detect(stats, method, thr, iqr_k, contamination, min_flights)
    res["label"] = res["route"] if "time_slot" not in res.columns else res["route"] + " | " + res["time_slot"]
    return stats, res


def page_anomaly():
    st.header("3. Delay anomaly detection engine")
    if raw_df is None:
        need_data()
    df = sidebar_filters(raw_df)
    if df.empty:
        st.stop()

    st.write("Flags routes (or route + time-slot combinations) whose delays are "
             "**statistically unusual** compared with all other routes.")

    c1, c2, c3 = st.columns(3)
    level = c1.radio("Check at level", ["Route", "Route + Time slot"])
    method = c2.selectbox("Method", ["Z-score", "IQR", "Isolation Forest"])
    min_flights = c3.number_input("Min flights (ignore tiny samples)", 5, 1000,
                                  30 if level == "Route" else 20)

    thr, iqr_k, contamination = 2.0, 1.5, 0.05
    if method == "Z-score":
        thr = st.slider("Z-score threshold (flag if above)", 1.0, 4.0, 2.0, 0.1,
                        help="2.0 ≈ about 2.3% of routes are flagged if delays are normally distributed")
    elif method == "IQR":
        iqr_k = st.slider("IQR multiplier k (fence = Q3 + k × IQR)", 1.0, 3.0, 1.5, 0.1)
    else:
        contamination = st.slider("Expected share of unusual routes", 0.01, 0.20, 0.05, 0.01)

    stats, res = run_detection(df, level, method, thr, iqr_k, contamination, min_flights)
    st.session_state["flags_result"] = res
    flagged = res[res["flag"]]

    m = st.columns(3)
    m[0].metric("Analysed", f"{len(res):,}")
    m[1].metric("Flagged", f"{len(flagged):,}")
    m[2].metric("Share flagged", f"{(len(flagged) / len(res) * 100 if len(res) else 0):.1f}%")

    if res.empty:
        st.info("Not enough routes with that many flights. Lower the minimum.")
        return

    with st.expander("How does this method work? (explainable logic)"):
        if method == "Z-score":
            st.markdown(
                "For every route we compute **average delay** and **% of late flights**. "
                "The z-score says how many standard deviations a route is above the average "
                f"route. A route is flagged if either z-score is **above {thr}**. "
                "The 'reason' column shows the exact numbers.")
        elif method == "IQR":
            st.markdown(
                "Routes are sorted by average delay (and late %). The fence is "
                f"**Q3 + {iqr_k} × IQR** (the box-plot outlier rule). Anything above the "
                "fence is flagged. It is less affected by extreme values than z-score.")
        else:
            st.markdown(
                "Isolation Forest is a machine-learning model that isolates routes with an "
                "unusual combination of average delay, late % and 90th-percentile delay. "
                "It is shown only as a **comparison**; z-score / IQR are easier to explain.")

    fig = px.scatter(res, x="avg_delay", y="delay_rate", color="flag", size="flights",
                     hover_name="label", size_max=22,
                     color_discrete_map={True: "#d62728", False: "#9ecae1"},
                     title="Average delay vs % late flights (red = flagged)",
                     labels={"avg_delay": "Average delay (min)", "delay_rate": "% flights late",
                             "flag": "Flagged"})
    chart(fig)

    st.subheader("Flagged routes / slots")
    if flagged.empty:
        st.success("Nothing flagged with the current settings.")
    else:
        cols = [c for c in ["route", "time_slot", "flights", "avg_delay", "delay_rate",
                            "p90_delay", "severity", "reason"] if c in flagged.columns]
        st.dataframe(flagged[cols].round(2), width="stretch", hide_index=True)

    b1, b2 = st.columns(2)
    if b1.button("Save flags to database (AnomalyFlags table)"):
        db.save_anomaly_flags(res)
        st.success("Saved.")
    if not flagged.empty:
        b2.download_button("Download flagged list (CSV)",
                           flagged.drop(columns=["label"]).round(2).to_csv(index=False),
                           "flagged_routes.csv", "text/csv")

    with st.expander("Compare all three methods (optional)"):
        cmp = anomaly.compare_methods(stats, thr, iqr_k, contamination, min_flights)
        if cmp.empty:
            st.write("No route is flagged by any method.")
        else:
            st.dataframe(cmp, width="stretch", hide_index=True)
            st.caption("Routes flagged by all 3 methods are the most reliable findings.")


# =============================================================================
# PAGE 4 - Drill-down & export
# =============================================================================
def page_drilldown():
    st.header("4. Analyst drill-down & report export")
    if raw_df is None:
        need_data()
    df = sidebar_filters(raw_df)
    if df.empty:
        st.stop()

    flags = st.session_state.get("flags_result")
    if flags is None:
        _, flags = run_detection(df, "Route", "Z-score", 2.0, 1.5, 0.05, 30)

    tab_route, tab_flight, tab_export = st.tabs(["Route drill-down", "Flight number drill-down",
                                                 "Export report"])

    # ---- route -------------------------------------------------------------
    with tab_route:
        flagged_routes = list(dict.fromkeys(flags[flags["flag"]]["route"]))
        others = sorted(set(df["route"]) - set(flagged_routes))
        options = flagged_routes + others
        label = lambda r: f"⚠️ {r}" if r in flagged_routes else r
        route = st.selectbox("Select a route (flagged routes are listed first)",
                             options, format_func=label)
        d = df[df["route"] == route]
        if d.empty:
            st.info("No flights for this route in the current filters.")
        else:
            o = kpis.overall_kpis(d)
            m = st.columns(4)
            m[0].metric("Flights", f"{o['flights']:,}")
            m[1].metric("On-time %", f"{o['on_time_pct']:.1f}%")
            m[2].metric("Avg delay", f"{o['avg_delay']:.1f} min")
            m[3].metric("90th pct delay", f"{o['p90_delay']:.0f} min")
            if route in flagged_routes:
                why = flags[(flags["route"] == route) & flags["flag"]]["reason"].iloc[0]
                st.warning(f"Flagged: {why}")

            freq = "Weekly" if (d["date"].max() - d["date"].min()).days > 60 else "Daily"
            t = kpis.trend(d, freq)
            chart(px.line(t, x="period", y="avg_delay", markers=True,
                          title=f"{route}: average delay over time ({freq.lower()})",
                          labels={"period": "", "avg_delay": "Avg delay (min)"}))
            c1, c2 = st.columns(2)
            with c1:
                s = kpis.group_kpis(d, "time_slot")
                chart(px.bar(s, x="time_slot", y="avg_delay", text="avg_delay",
                             category_orders={"time_slot": SLOT_ORDER},
                             title="Average delay by time of day",
                             labels={"time_slot": "", "avg_delay": "Avg delay (min)"}))
            with c2:
                a = kpis.group_kpis(d, "airline_name").sort_values("avg_delay")
                chart(px.bar(a, x="avg_delay", y="airline_name", orientation="h", text="avg_delay",
                             title="Average delay by airline",
                             labels={"airline_name": "", "avg_delay": "Avg delay (min)"}))
            rs = kpis.delay_reasons(d)
            if not rs.empty:
                chart(px.bar(rs, x="reason", y="delay_minutes", title="Delay minutes by reason",
                             labels={"reason": "", "delay_minutes": "Delay minutes"}))

            st.subheader("Flight history on this route")
            hist = d.sort_values("delay_min", ascending=False)[
                ["date", "airline_name", "flight_number", "hour", "time_slot", "delay_min", "is_on_time"]]
            st.dataframe(hist.head(500), width="stretch", hide_index=True)
            st.download_button("Download this route's history (CSV)", hist.to_csv(index=False),
                               f"{route}_history.csv", "text/csv")

    # ---- flight number -----------------------------------------------------
    with tab_flight:
        key = df["airline"] + " " + df["flight_number"]
        counts = key.value_counts()
        counts = counts[counts >= 5]
        if counts.empty:
            st.info("No flight number has 5 or more records in the current filters.")
        else:
            choice = st.selectbox("Select a flight (airline + number, 5+ records, busiest first)",
                                  counts.index.tolist())
            f = df[key == choice].sort_values("date")
            o = kpis.overall_kpis(f)
            m = st.columns(4)
            m[0].metric("Records", f"{o['flights']:,}")
            m[1].metric("On-time %", f"{o['on_time_pct']:.1f}%")
            m[2].metric("Avg delay", f"{o['avg_delay']:.1f} min")
            m[3].metric("Routes flown", f"{f['route'].nunique()}")
            chart(px.scatter(f, x="date", y="delay_min", color="is_on_time", hover_data=["route"],
                             color_discrete_map={True: "#2ca02c", False: "#d62728"},
                             title=f"{choice}: delay of every flight (min)",
                             labels={"delay_min": "Delay (min)", "date": "", "is_on_time": "On time"}))
            st.dataframe(f[["date", "route", "hour", "time_slot", "delay_min", "is_on_time"]],
                         width="stretch", hide_index=True)

    # ---- export ------------------------------------------------------------
    with tab_export:
        st.write("The Excel report contains: summary KPIs, performance by airline, by route, "
                 "by time of day, the monthly trend and the flagged routes / slots "
                 "(using the settings from module 3, or defaults).")
        thr = st.session_state.get("on_time_minutes", 15)
        if st.button("Prepare Excel report", type="primary"):
            with st.spinner("Building report..."):
                st.session_state["excel_bytes"] = report.build_excel(df, flags, thr)
        if "excel_bytes" in st.session_state:
            st.download_button("⬇️ Download performance report (.xlsx)",
                               st.session_state["excel_bytes"], "flight_performance_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# =============================================================================
# Router
# =============================================================================
if page == pages[0]:
    page_ingestion()
elif page == pages[1]:
    page_kpis()
elif page == pages[2]:
    page_anomaly()
else:
    page_drilldown()
