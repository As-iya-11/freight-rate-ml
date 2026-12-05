"""Freight rate pipeline: cleaning, features, model, validation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

SEED = 42
EQUIP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
WEIGHT_CAP = 47_500.0

# Final hyper-parameters (chosen on out-of-time folds, see README / report)
GBM_PARAMS = dict(loss="absolute_error", max_iter=800, learning_rate=0.03, random_state=SEED)
TRIM_K = 4.0          # drop training rows whose log-residual is > K robust sigmas away
LAMBDA_OD = 50.0      # shrinkage for origin / destination residual corrections
LAMBDA_LANE = 10.0    # shrinkage for lane residual corrections


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    """Load-level features. market_index / quote_signal are intentionally NOT used
    (they did not generalise out-of-time, see report)."""
    X = pd.DataFrame(index=df.index)
    X["dist"] = df["distance"]
    X["log_dist"] = np.log(df["distance"])
    X["hav"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["detour_ratio"] = df["distance"] / X["hav"]
    X["equipment"] = df["equipment"].map(EQUIP)
    w = df["weight"].abs()                         # negatives are sign-flip errors
    X["weight"] = w.fillna(weight_fill)            # median fill
    X["weight_missing"] = df["weight"].isna().astype(int)
    X["weight_capped"] = (w >= WEIGHT_CAP).astype(int)
    X["weight_was_negative"] = (df["weight"] < 0).astype(int)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = df[c]
    X["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    return X


def _gbm(**kw):
    return HistGradientBoostingRegressor(**{**GBM_PARAMS, **kw})


def _robust_keep(X, y, k=TRIM_K):
    """First-pass model; keep rows whose residual is within k robust sigmas (MAD)."""
    m = _gbm(max_iter=200, learning_rate=0.08).fit(X, y)
    r = y - m.predict(X)
    med = np.median(r)
    sigma = 1.4826 * np.median(np.abs(r - med))
    return (np.abs(r - med) < k * sigma).to_numpy()


def _shrunk_means(keys, res, lam):
    g = pd.DataFrame({"k": keys, "r": res}).groupby("k")["r"].agg(["sum", "count"])
    return g["sum"] / (g["count"] + lam)


class FreightModel:
    """GBM on log(rate) + shrunk origin/destination/lane residual corrections."""

    def fit(self, train: pd.DataFrame):
        train = train.reset_index(drop=True)
        self.weight_fill_ = float(train["weight"].abs().median())
        X = build_features(train, self.weight_fill_)
        y = np.log(train["posted_rate"])
        keep = _robust_keep(X, y)
        self.n_trimmed_ = int((~keep).sum())

        # out-of-fold residuals (grouped by date) -> location corrections
        oof = np.zeros(len(train))
        for ia, ib in GroupKFold(5).split(X, y, groups=train["date"]):
            ka = keep[ia]
            m = _gbm(max_iter=300, learning_rate=0.05).fit(X.iloc[ia][ka], y.iloc[ia][ka])
            oof[ib] = m.predict(X.iloc[ib])
        res = (y - oof)[keep].to_numpy()
        T = train[keep]
        self.origin_ = _shrunk_means(T["pickup"].values, res, LAMBDA_OD)
        self.dest_ = _shrunk_means(T["delivery"].values, res, LAMBDA_OD)
        self.lane_ = _shrunk_means((T["pickup"] + ">" + T["delivery"]).values, res, LAMBDA_LANE)

        self.gbm_ = _gbm().fit(X[keep], y[keep])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = df.reset_index(drop=True)
        X = build_features(df, self.weight_fill_)
        adj = (
            df["pickup"].map(self.origin_).fillna(0.0)      # unseen city -> 0 correction
            + df["delivery"].map(self.dest_).fillna(0.0)
            + (df["pickup"] + ">" + df["delivery"]).map(self.lane_).fillna(0.0)
        ).to_numpy()
        return np.exp(self.gbm_.predict(X) + adj)


def metrics(pred, actual, distance) -> dict:
    ape = np.abs(pred - actual) / actual
    rpm = actual / distance
    clean = (rpm > 1) & (rpm < 5)       # excludes the ~1.3% corrupted labels
    return {
        "MAE_all": float(np.abs(pred - actual).mean()),
        "MAPE_all_%": float(ape.mean() * 100),
        "MedAPE_all_%": float(np.median(ape) * 100),
        "MAE_clean": float(np.abs(pred - actual)[clean].mean()),
        "MAPE_clean_%": float(ape[clean].mean() * 100),
    }
