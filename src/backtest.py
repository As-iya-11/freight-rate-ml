"""Out-of-time and unseen-city validation of the final pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline import FreightModel, metrics

FOLDS = [("2025-08-01", "2025-08-31"), ("2025-09-01", "2025-09-30"), ("2025-10-01", "2025-10-31")]
GAP_DAYS = 7


def run_backtest(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start, end in FOLDS:                       # expanding-window, purged by a 7-day gap
        cutoff = pd.Timestamp(start) - pd.Timedelta(days=GAP_DAYS)
        tr, va = df[df.date < cutoff], df[(df.date >= start) & (df.date <= end)]
        p = FreightModel().fit(tr).predict(va)
        rows.append({"scheme": f"time fold {start[:7]}", "n_train": len(tr), "n_val": len(va),
                     **metrics(p, va.posted_rate.values, va.distance.values)})

    cities = sorted(set(df.pickup) | set(df.delivery))
    for seed in range(3):                          # unseen-city stress test (8 cities held out)
        hold = set(np.random.RandomState(seed).choice(cities, 8, replace=False))
        touches = df.pickup.isin(hold) | df.delivery.isin(hold)
        tr = df[~touches & (df.date < "2025-09-24")]
        va = df[touches & (df.date >= "2025-10-01")]
        p = FreightModel().fit(tr).predict(va)
        rows.append({"scheme": f"unseen cities #{seed + 1}", "n_train": len(tr), "n_val": len(va),
                     **metrics(p, va.posted_rate.values, va.distance.values)})
    return pd.DataFrame(rows)
