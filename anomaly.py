"""
anomaly.py  -  Module 3: Delay anomaly detection engine
-------------------------------------------------------
Flags routes (or route + time-slot combinations) whose delay behaviour is
statistically unusual.  Two EXPLAINABLE methods + one optional ML method:

  1. Z-score   : how many standard deviations above the average route?
  2. IQR       : is it above Q3 + k*IQR  (the box-plot outlier rule)?
  3. Isolation Forest (optional comparison, less explainable)

Two measures are checked for every route / slot:
  * avg_delay   - average delay in minutes (early arrivals count as 0)
  * delay_rate  - % of flights that were late (> on-time threshold)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def build_stats(df: pd.DataFrame, level: str = "Route") -> pd.DataFrame:
    """One row per route (or per route + time slot) with delay measures."""
    keys = ["route"] if level == "Route" else ["route", "time_slot"]
    g = df.groupby(keys, observed=True)
    stats = g.agg(
        flights=("delay_min", "size"),
        avg_delay=("delay_pos", "mean"),
        delay_rate=("is_delayed", "mean"),
    )
    stats["delay_rate"] = stats["delay_rate"] * 100
    stats["p90_delay"] = g["delay_pos"].quantile(0.9)
    return stats.reset_index()


def _prepare(stats: pd.DataFrame, min_flights: int) -> pd.DataFrame:
    s = stats[stats["flights"] >= min_flights].copy()
    return s.reset_index(drop=True)


def zscore_flags(stats, threshold=2.0, min_flights=30) -> pd.DataFrame:
    s = _prepare(stats, min_flights)
    if len(s) < 3:
        return s.assign(flag=False, severity=0.0, reason="")
    for col in ["avg_delay", "delay_rate"]:
        std = s[col].std(ddof=0)
        s[f"z_{col}"] = (s[col] - s[col].mean()) / std if std > 0 else 0.0

    s["flag"] = (s["z_avg_delay"] > threshold) | (s["z_delay_rate"] > threshold)
    s["severity"] = s[["z_avg_delay", "z_delay_rate"]].max(axis=1)

    def why(r):
        parts = []
        if r["z_avg_delay"] > threshold:
            parts.append(f"avg delay {r['avg_delay']:.1f} min (z={r['z_avg_delay']:.2f})")
        if r["z_delay_rate"] > threshold:
            parts.append(f"{r['delay_rate']:.1f}% flights late (z={r['z_delay_rate']:.2f})")
        return "; ".join(parts)

    s["reason"] = s.apply(why, axis=1)
    return s


def iqr_flags(stats, k=1.5, min_flights=30) -> pd.DataFrame:
    s = _prepare(stats, min_flights)
    if len(s) < 4:
        return s.assign(flag=False, severity=0.0, reason="")
    flag = np.zeros(len(s), dtype=bool)
    severity = np.zeros(len(s))
    reasons = [""] * len(s)
    for col, label in [("avg_delay", "avg delay {:.1f} min"),
                       ("delay_rate", "{:.1f}% flights late")]:
        q1, q3 = s[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper = q3 + k * iqr
        values = s[col].to_numpy()
        for i, v in enumerate(values):
            if v > upper:
                flag[i] = True
                if iqr > 0:
                    severity[i] = max(severity[i], (v - upper) / iqr)
                part = f"{label.format(v)} > fence {upper:.1f}"
                reasons[i] = part if reasons[i] == "" else reasons[i] + "; " + part
    s["flag"], s["severity"], s["reason"] = flag, np.round(severity, 2), reasons
    return s


def isolation_forest_flags(stats, contamination=0.05, min_flights=30) -> pd.DataFrame:
    s = _prepare(stats, min_flights)
    if len(s) < 10:
        return s.assign(flag=False, severity=0.0, reason="")
    X = s[["avg_delay", "delay_rate", "p90_delay"]].values
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    pred = model.fit_predict(X)
    score = -model.decision_function(X)                  # higher = more unusual
    worse_than_median = s["avg_delay"] > s["avg_delay"].median()   # ignore unusually GOOD routes
    s["flag"] = (pred == -1) & worse_than_median
    s["severity"] = score.round(3)
    s["reason"] = np.where(s["flag"], "isolated by model (unusual delay profile)", "")
    return s


def detect(stats, method="Z-score", threshold=2.0, iqr_k=1.5,
           contamination=0.05, min_flights=30) -> pd.DataFrame:
    if method == "Z-score":
        out = zscore_flags(stats, threshold, min_flights)
    elif method == "IQR":
        out = iqr_flags(stats, iqr_k, min_flights)
    else:
        out = isolation_forest_flags(stats, contamination, min_flights)
    out["method"] = method
    return out.sort_values(["flag", "severity"], ascending=False).reset_index(drop=True)


def compare_methods(stats, threshold, iqr_k, contamination, min_flights) -> pd.DataFrame:
    """Which routes does each method flag? (for the optional comparison view)"""
    keys = [c for c in ["route", "time_slot"] if c in stats.columns]
    z = zscore_flags(stats, threshold, min_flights)[keys + ["flag"]].rename(columns={"flag": "Z-score"})
    q = iqr_flags(stats, iqr_k, min_flights)[keys + ["flag"]].rename(columns={"flag": "IQR"})
    i = isolation_forest_flags(stats, contamination, min_flights)[keys + ["flag"]].rename(columns={"flag": "IsolationForest"})
    m = z.merge(q, on=keys, how="outer").merge(i, on=keys, how="outer").fillna(False)
    m["methods_agreeing"] = m[["Z-score", "IQR", "IsolationForest"]].sum(axis=1)
    return m[m["methods_agreeing"] > 0].sort_values("methods_agreeing", ascending=False)
