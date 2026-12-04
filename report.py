"""
report.py - builds the exportable operational performance report (Excel)
"""
import io

import pandas as pd

import anomaly
import kpis


def build_excel(df: pd.DataFrame, flags: pd.DataFrame | None, on_time_minutes: int = 15) -> bytes:
    o = kpis.overall_kpis(df)
    summary = pd.DataFrame({
        "Metric": ["Date range", "Flights analysed", "On-time performance (%)",
                   "Average delay (min, early = 0)", "Average delay of late flights (min)",
                   "Median delay (min)", "90th percentile delay (min)",
                   "On-time definition"],
        "Value": [f"{df['date'].min().date()} to {df['date'].max().date()}",
                  f"{o['flights']:,}", round(o["on_time_pct"], 2), round(o["avg_delay"], 2),
                  round(o["avg_delay_when_late"], 2), round(o["median_delay"], 2),
                  round(o["p90_delay"], 2), f"Arrival within {on_time_minutes} min of schedule"],
    })
    airlines = kpis.group_kpis(df, ["airline", "airline_name"]).sort_values("on_time_pct")
    routes = kpis.group_kpis(df, "route", min_flights=30).sort_values("on_time_pct")
    slots = kpis.group_kpis(df, "time_slot")
    monthly = kpis.trend(df, "Monthly")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        airlines.to_excel(w, sheet_name="By Airline", index=False)
        routes.to_excel(w, sheet_name="By Route (30+ flights)", index=False)
        slots.to_excel(w, sheet_name="By Time of Day", index=False)
        monthly.to_excel(w, sheet_name="Monthly Trend", index=False)
        if flags is not None:
            f = flags[flags["flag"]].copy()
            cols = [c for c in ["route", "time_slot", "flights", "avg_delay", "delay_rate",
                                "severity", "method", "reason"] if c in f.columns]
            f[cols].round(2).to_excel(w, sheet_name="Flagged Routes-Slots", index=False)
        for ws in w.book.worksheets:                      # tidy column widths
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 70)
    return buf.getvalue()
