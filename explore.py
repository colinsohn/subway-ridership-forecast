"""Station/date CLI forecast explorer for development folds only."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import duckdb

from backtest import validate_config
from calibrate import NOMINAL_LEVELS, calibrate_past_residual_intervals
from forecast_window import next_day_window
from ingest import ValidationError

STATION_NAMES = {
    "602": "14 St-Union Sq",
    "611": "Times Sq-42 St / Port Authority",
    "628": "Fulton St",
}


def load_study_config(path=Path("study_config.json")):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_station_date_exploration(
    prediction_records,
    config,
    station_complex_id,
    target_day_str,
    lag_days=1,
    method="pooled_boosted_trees",
):
    """Query a 24-hour station-day forecast profile with calibrated prediction intervals.

    Refuses any target_day in the October 2026 final holdout or outside declared validation folds.
    """
    dates, folds = validate_config(config)
    prediction_records = list(prediction_records)
    station_id = str(station_complex_id)
    allowed_stations = set(config.get("station_complex_ids") or config.get("stations") or ())
    if station_id not in allowed_stations:
        raise ValidationError(f"unknown station_complex_id: {station_id}")

    try:
        target_day = date.fromisoformat(str(target_day_str))
    except ValueError as exc:
        raise ValidationError(f"invalid ISO target date: {target_day_str}") from exc

    if target_day >= dates["holdout_start"]:
        raise ValidationError(
            f"final holdout date {target_day.isoformat()} requires the separate final evaluation"
        )
    if target_day >= dates["calibration_start"]:
        raise ValidationError(
            f"September 2026 date {target_day.isoformat()} is outside declared development folds"
        )
    if target_day.replace(day=1) not in folds:
        raise ValidationError("target date is outside declared development validation folds")

    lag = int(lag_days)
    allowed_lags = {int(x) for x in (config.get("publication_lag_days") or config.get("reporting_lags_days") or ())}
    if lag not in allowed_lags:
        raise ValidationError(f"unsupported reporting lag_days: {lag}")

    issued_on = target_day - timedelta(days=1)
    window = next_day_window(issued_on, lag)
    cutoff_str = window.observed_through.isoformat()

    day_rows = [
        r
        for r in prediction_records
        if str(r["station_complex_id"]) == station_id
        and str(r["target_day"]) == target_day.isoformat()
        and int(r["lag_days"]) == lag
    ]
    if not day_rows:
        raise ValidationError(
            f"no development fold predictions found for station={station_id} date={target_day.isoformat()} lag={lag}"
        )

    method_rows = [r for r in day_rows if str(r["method"]) == str(method)]
    if not method_rows:
        raise ValidationError(f"unknown forecast method: {method}")
    method_rows.sort(key=lambda r: int(r["hour"]))

    # Verify chronology barrier on every record returned by the explorer
    seen_hours = set()
    for r in method_rows:
        hour = int(r["hour"])
        if hour not in range(24) or hour in seen_hours:
            raise ValidationError("selected station/day/method must have unique hours in 0..23")
        seen_hours.add(hour)
        for source_key in ("newest_reference_date", "feature_newest_source_date"):
            newest_ref = r.get(source_key)
            if newest_ref is not None and str(newest_ref) > cutoff_str:
                raise ValidationError(
                    f"chronology violation in explorer: source date {newest_ref} > cutoff {cutoff_str}"
                )

    # Calibrate prediction intervals across past folds (folds 2..6)
    calibrated, audit_count = calibrate_past_residual_intervals(
        prediction_records, config, levels=NOMINAL_LEVELS
    )
    cal_by_hour = {
        int(c["hour"]): c
        for c in calibrated
        if str(c["station_complex_id"]) == station_id
        and str(c["target_day"]) == target_day.isoformat()
        and int(c["lag_days"]) == lag
        and str(c["method"]) == str(method)
    }

    # Build cross-method comparison by hour
    by_hour_all_methods = {}
    for r in day_rows:
        by_hour_all_methods.setdefault(int(r["hour"]), {})[str(r["method"])] = (
            round(float(r["prediction"]), 2) if r.get("prediction") is not None else None
        )

    hourly_profile = []
    abs_errors = []
    sq_errors = []
    total_actual = 0.0
    interval_hits = {"p50": 0, "p80": 0, "p90": 0}
    interval_scored = 0

    for r in method_rows:
        hr = int(r["hour"])
        actual = float(r["actual"]) if r.get("actual") is not None else None
        pred = float(r["prediction"]) if r.get("prediction") is not None else None
        scoreable = bool(r.get("scoreable", False))
        err = (actual - pred) if (scoreable and actual is not None and pred is not None) else None
        abs_err = abs(err) if err is not None else None

        if abs_err is not None and actual is not None:
            abs_errors.append(abs_err)
            sq_errors.append(err * err)
            total_actual += actual

        cal_entry = cal_by_hour.get(hr)
        intervals_out = None
        if cal_entry is not None:
            intervals_out = cal_entry["intervals"]
            interval_scored += 1
            for k in ("p50", "p80", "p90"):
                if intervals_out.get(k, {}).get("covered"):
                    interval_hits[k] += 1

        hourly_profile.append(
            {
                "hour": hr,
                "day_type": str(r.get("day_type", "")),
                "hour_band": str(r.get("hour_band", "")),
                "status": str(r.get("target_status") or r.get("status") or "observed"),
                "scoreable": scoreable,
                "actual": round(actual, 2) if actual is not None else None,
                "prediction": round(pred, 2) if pred is not None else None,
                "signed_error": round(err, 2) if err is not None else None,
                "abs_error": round(abs_err, 2) if abs_err is not None else None,
                "all_method_predictions": by_hour_all_methods.get(hr, {}),
                "oldest_source_date": r.get("oldest_reference_date") or r.get("feature_oldest_source_date"),
                "newest_source_date": r.get("newest_reference_date") or r.get("feature_newest_source_date"),
                "calibrated_intervals": intervals_out,
            }
        )

    n_scored = len(abs_errors)
    mae = (sum(abs_errors) / n_scored) if n_scored > 0 else None
    rmse = ((sum(sq_errors) / n_scored) ** 0.5) if n_scored > 0 else None
    wape = (sum(abs_errors) / total_actual) if total_actual > 0 else None

    return {
        "station_complex_id": station_id,
        "station_name": STATION_NAMES.get(station_id, station_id),
        "target_day": target_day.isoformat(),
        "issued_on": issued_on.isoformat(),
        "lag_days": lag,
        "observed_through_cutoff": cutoff_str,
        "selected_method": str(method),
        "fold_start": str(method_rows[0].get("fold_start", "")),
        "leakage_assertions_verified": audit_count,
        "holdout_locked": True,
        "daily_summary": {
            "scheduled_hours": len(method_rows),
            "scored_hours": n_scored,
            "total_actual_entries": round(total_actual, 2),
            "total_predicted_entries": round(
                sum(h["prediction"] for h in hourly_profile if h["prediction"] is not None), 2
            ),
            "mae": round(mae, 2) if mae is not None else None,
            "rmse": round(rmse, 2) if rmse is not None else None,
            "wape": round(wape, 6) if wape is not None else None,
            "interval_scored_hours": interval_scored,
            "empirical_coverage": (
                {
                    k: round(interval_hits[k] / interval_scored, 4)
                    for k in ("p50", "p80", "p90")
                }
                if interval_scored > 0
                else None
            ),
        },
        "hourly_profile": hourly_profile,
    }


def load_predictions_parquet(parquet_path):
    path = Path(parquet_path)
    if not path.exists():
        raise ValidationError(f"predictions parquet not found: {path}")
    con = duckdb.connect(":memory:")
    try:
        cur = con.execute("SELECT * FROM read_parquet(?)", [str(path)])
        cols = [d[0] for d in cur.description]
        records = []
        for row in cur.fetchall():
            rec = dict(zip(cols, row))
            for k, v in rec.items():
                if isinstance(v, date):
                    rec[k] = v.isoformat()
            records.append(rec)
        return records
    finally:
        con.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Explore 24-hour station ridership forecasts and calibrated intervals on development folds."
    )
    parser.add_argument(
        "predictions_parquet",
        type=Path,
        help="Path to data/processed/model-development/predictions.parquet",
    )
    parser.add_argument("--station", default="611", help="Station complex ID (602, 611, or 628)")
    parser.add_argument("--date", default="2026-07-15", help="Target service date (YYYY-MM-DD)")
    parser.add_argument("--lag", type=int, default=1, help="Assumed reporting lag in days (1, 3, 7, 14)")
    parser.add_argument(
        "--method",
        default="pooled_boosted_trees",
        help="Forecast method (pooled_boosted_trees, seasonal_latest, seasonal_mean4)",
    )
    parser.add_argument("--config", type=Path, default=Path("study_config.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    config = load_study_config(args.config)
    records = load_predictions_parquet(args.predictions_parquet)
    report = build_station_date_exploration(
        prediction_records=records,
        config=config,
        station_complex_id=args.station,
        target_day_str=args.date,
        lag_days=args.lag,
        method=args.method,
    )
    formatted = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
