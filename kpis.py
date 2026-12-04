"""
kpis.py  -  Module 2: On-time performance KPIs
----------------------------------------------
All functions take the clean DataFrame produced by cleaning.py.
"""
import numpy as np
import pandas as pd

from cleaning import REASON_COLS, REASON_LABELS


def apply_threshold(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Re-define 'on time' using a user-chosen threshold (default 15 min)."""
    df = df.copy()
    df["is_on_time"] = df["delay_min"] <= minutes
    df["is_delayed"] = ~df["is_on_time"]
    return df


def overall_kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return dict(flights=0, on_time_pct=0, avg_delay=0, avg_delay_when_late=0,
                    median_delay=0, p90_delay=0, delayed_flights=0)
    late = df[df["is_delayed"]]
    return dict(
        flights=n,
        on_time_pct=df["is_on_time"].mean() * 100,
        avg_delay=df["delay_pos"].mean(),
        avg_delay_when_late=late["delay_pos"].mean() if len(late) else 0,
        median_delay=df["delay_min"].median(),
        p90_delay=df["delay_pos"].quantile(0.9),
        delayed_flights=int(df["is_delayed"].sum()),
    )


def group_kpis(df: pd.DataFrame, by, min_flights: int = 1) -> pd.DataFrame:
    """On-time %, average delay, delay rate for any grouping column(s)."""
    g = df.groupby(by, observed=True).agg(
        flights=("delay_min", "size"),
        on_time_pct=("is_on_time", "mean"),
        avg_delay=("delay_pos", "mean"),
        median_delay=("delay_min", "median"),
    ).reset_index()
    g["on_time_pct"] = g["on_time_pct"] * 100
    g["delay_rate_pct"] = 100 - g["on_time_pct"]
    g = g[g["flights"] >= min_flights]
    num = g.select_dtypes("number").columns
    g[num] = g[num].round(2)
    return g


def trend(df: pd.DataFrame, freq: str = "Monthly") -> pd.DataFrame:
    """On-time % and average delay over time (Daily / Weekly / Monthly)."""
    d = df.copy()
    if freq == "Daily":
        d["period"] = d["date"].dt.normalize()
    elif freq == "Weekly":
        d["period"] = d["date"].dt.to_period("W").dt.start_time
    else:
        d["period"] = d["month_start"]
    return group_kpis(d, "period").sort_values("period")


def hour_dow_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Average delay: rows = day of week, columns = scheduled hour."""
    names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    p = df.pivot_table(index="dow", columns="hour", values="delay_pos", aggfunc="mean")
    p.index = [names[i] for i in p.index]
    return p.round(1)


def time_slot_order() -> list:
    return ["Morning", "Afternoon", "Evening", "Night"]


def delay_reasons(df: pd.DataFrame) -> pd.DataFrame:
    """Total delay minutes by reason (only available in some datasets)."""
    totals = {REASON_LABELS[c]: df[c].sum() for c in REASON_COLS}
    out = pd.DataFrame({"reason": list(totals), "delay_minutes": list(totals.values())})
    out = out[out["delay_minutes"] > 0].sort_values("delay_minutes", ascending=False)
    out["share_pct"] = (out["delay_minutes"] / out["delay_minutes"].sum() * 100).round(1)
    return out


def season_summary(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Winter", "Spring", "Summer", "Autumn"]
    s = group_kpis(df, "season")
    s["season"] = pd.Categorical(s["season"], categories=order, ordered=True)
    return s.sort_values("season")


def monsoon_summary(df: pd.DataFrame) -> pd.DataFrame:
    s = group_kpis(df, "is_monsoon")
    s["period"] = s["is_monsoon"].map({True: "Monsoon (Jun-Sep)", False: "Rest of year"})
    return s[["period", "flights", "on_time_pct", "avg_delay", "delay_rate_pct"]]
