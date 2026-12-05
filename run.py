"""End-to-end run: (optional) backtest -> final fit -> predictions -> December inputs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from backtest import run_backtest          # noqa: E402
from pipeline import FreightModel          # noqa: E402

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def december_frame(train: pd.DataFrame) -> pd.DataFrame:
    """Fixed-lane December inputs: coordinates come from the training data."""
    dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    pick = train.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
    dele = train.drop_duplicates("delivery").set_index("delivery")[["delivery_lat", "delivery_lon"]]
    full = dec.join(pick, on="pickup").join(dele, on="delivery")
    assert full[["pickup_lat", "delivery_lat"]].notna().all().all(), "city coordinates not found"
    return dec, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true", help="also run validation experiments")
    args = ap.parse_args()

    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    (ROOT / "results").mkdir(exist_ok=True)

    if args.backtest:
        bt = run_backtest(train)
        bt.round(3).to_csv(ROOT / "results" / "backtest_metrics.csv", index=False)
        print(bt.round(2).to_string(index=False))

    model = FreightModel().fit(train)
    print(f"Final model trained on {len(train):,} rows ({model.n_trimmed_} outlier labels trimmed).")

    valid["predicted_rate"] = model.predict(valid).round(2)
    out = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert len(out) == 12_000 and out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec, dec_full = december_frame(train)
    dec["predicted_rate"] = model.predict(dec_full).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("Wrote validation_predictions.csv and data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
