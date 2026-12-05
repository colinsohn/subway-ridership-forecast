"""One-shot September 2026 residual calibration and October 2026 final holdout evaluation.

Enforces the pre-declared study boundaries in study_config.json / EVALUATION_PLAN.md:
- Release-date gate: refuses execution before holdout_release_pacific (2026-12-02).
- Frozen model architecture & hyperparameters from model.py (no tuning on October).
- Strict chronology & reporting-lag cutoffs on training labels, features, and calibration residuals.
- Explicit coverage disclosure for September 2026 and October 2026 before scoring.
"""
import argparse
from datetime import date, datetime, timedelta
import json
import math
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import duckdb

from aggregate import calendar_hours, sql_path
from backtest import Observation, PEAK_HOURS, metrics, validate_config
from calibrate import MIN_STRATUM_SAMPLES, NOMINAL_LEVELS, empirical_quantile, summarize_calibration, winkler_score
from features import FeatureHistory, validate_feature_row, validate_training_cut
from forecast_window import next_day_window
from ingest import ValidationError, sha256
from model import ALL_METHODS, MODEL_NAME, MODEL_PREDICTION_TYPES, PooledBoostedTrees


def current_pacific_date():
    return datetime.now(ZoneInfo("America/Los_Angeles")).date()


def verify_holdout_release_date(config, as_of_pacific=None):
    """Fail closed if invoked before the declared holdout_release_pacific date."""
    release_str = config.get("holdout_release_pacific")
    if not release_str:
        raise ValidationError("study_config.json missing holdout_release_pacific")
    release_day = date.fromisoformat(str(release_str))
    today = current_pacific_date() if as_of_pacific is None else as_of_pacific
    if isinstance(today, str):
        today = date.fromisoformat(today)
    if today < release_day:
        raise ValidationError(
            f"October 2026 final holdout is locked until {release_day.isoformat()} Pacific (current: {today.isoformat()})"
        )
    return release_day, today


def load_full_study_panel(directory, config):
    """Verify full-study panel (development + calibration + holdout) checksums and grid completeness."""
    dates, _ = validate_config(config)
    directory = Path(directory)
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    if audit.get("format_version") != 1 or audit.get("timezone") != config["timezone"]:
        raise ValidationError("unsupported panel audit")
    for filename in ("station_hours.duckdb", "station_hours.parquet"):
        if sha256(directory / filename) != audit["artifacts"][filename]:
            raise ValidationError("panel checksum mismatch: " + filename)
    selection = audit["selection"]
    start = date.fromisoformat(selection["start"])
    end = date.fromisoformat(selection["end_exclusive"])
    if start != dates["development_start"] or end != dates["holdout_end_exclusive"]:
        raise ValidationError(
            f"full study panel [{dates['development_start']}..{dates['holdout_end_exclusive']}) required; "
            f"got [{start}..{end})"
        )
    if sorted(selection["station_complex_ids"]) != sorted(config["station_complex_ids"]):
        raise ValidationError("panel station selection differs from study")

    with duckdb.connect() as db:
        raw = db.execute(
            "SELECT station_complex_id, local_timestamp, target, status "
            "FROM read_parquet(?) ORDER BY 1, 2",
            [str(directory / "station_hours.parquet")],
        ).fetchall()

    expected = {
        (station, row[0]): row[4]
        for station in config["station_complex_ids"]
        for row in calendar_hours(start, end)
    }
    if len(raw) != len(expected):
        raise ValidationError("full study panel does not contain the complete declared station-hour grid")

    seen = set()
    observations = []
    for station, stamp, value, status in raw:
        key = (station, stamp)
        if key not in expected or key in seen:
            raise ValidationError("unexpected/duplicate station-hour key")
        seen.add(key)
        if status not in ("observed", "missing", "excluded_dst_day") or (status == "excluded_dst_day") != expected[key]:
            raise ValidationError("panel DST or status policy differs from study")
        if (value is not None) != (status == "observed"):
            raise ValidationError("missing/DST targets must be null and observed targets nonnull")
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValidationError("invalid panel target")
        observations.append(Observation(station, stamp, value, status))
    return observations, audit


def audit_period_coverage(observations, start_day, end_exclusive):
    """Audit observed/missing/DST counts and list any missing station-hours in [start_day, end_exclusive)."""
    period_obs = [obs for obs in observations if start_day <= obs.stamp.date() < end_exclusive]
    observed = [obs for obs in period_obs if obs.status == "observed"]
    missing = [obs for obs in period_obs if obs.status == "missing"]
    dst_excluded = [obs for obs in period_obs if obs.status == "excluded_dst_day"]
    by_station = {}
    for obs in period_obs:
        st = by_station.setdefault(
            obs.station,
            {"scheduled": 0, "observed": 0, "missing": 0, "excluded_dst_day": 0},
        )
        st["scheduled"] += 1
        st[obs.status] += 1
    return {
        "start": start_day.isoformat(),
        "end_exclusive": end_exclusive.isoformat(),
        "scheduled_hours": len(period_obs),
        "observed_hours": len(observed),
        "missing_hours": len(missing),
        "dst_excluded_hours": len(dst_excluded),
        "observed_rate": round(len(observed) / len(period_obs), 6) if period_obs else 0.0,
        "by_station": by_station,
        "missing_station_hours": [
            {"station_complex_id": obs.station, "local_timestamp": obs.stamp.isoformat()}
            for obs in missing
        ],
    }


def _score_period_with_frozen_model(
    all_rows,
    period_start,
    period_end_exclusive,
    lag,
    stations,
    dst_days,
    bounds,
):
    """Fit frozen PooledBoostedTrees strictly at/before period_start's lag cutoff and predict period_start..period_end."""
    first_issued = period_start - timedelta(days=1)
    period_cutoff = next_day_window(first_issued, lag).observed_through

    train_rows = [
        r
        for r in all_rows
        if date.fromisoformat(r["target_day"]) <= period_cutoff
        and r["eligible_target"]
        and r["feature_ready"]
    ]
    eval_rows = [
        r
        for r in all_rows
        if period_start <= date.fromisoformat(r["target_day"]) < period_end_exclusive
    ]
    validate_training_cut(train_rows, eval_rows, period_cutoff, dst_days=dst_days, bounds=bounds)

    model = PooledBoostedTrees(stations=stations)
    model.fit(train_rows)

    top_features = sorted(model.feature_importance_.items(), key=lambda kv: kv[1], reverse=True)[:6]
    diagnostics = {
        "period_start": period_start.isoformat(),
        "period_end_exclusive": period_end_exclusive.isoformat(),
        "lag_days": lag,
        "period_start_observed_through": period_cutoff.isoformat(),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "seasonal_anchor_alpha_on_lag1": model.alpha,
        "residual_bias_adjustment": round(model.bias, 4),
        "top_features_by_gain": [
            {"feature": name, "relative_gain": gain} for name, gain in top_features
        ],
    }

    records = []
    for r in eval_rows:
        validate_feature_row(r, dst_days=dst_days, bounds=bounds)
        is_dst = r["target_status"] == "excluded_dst_day"
        p_latest = None if is_dst else r["same_weekday_lag1"]
        p_mean4 = None if is_dst else r["same_weekday_mean4"]
        p_gbdt = None if is_dst else model.predict_row(r)
        for method, pred in (
            ("seasonal_latest", p_latest),
            ("seasonal_mean4", p_mean4),
            (MODEL_NAME, p_gbdt),
        ):
            records.append(
                {
                    "fold_start": period_start.isoformat(),
                    "issued_on": r["issued_on"],
                    "target_day": r["target_day"],
                    "observed_through": r["observed_through"],
                    "station_complex_id": r["station_complex_id"],
                    "hour": r["hour"],
                    "lag_days": lag,
                    "method": method,
                    "actual": r["target"],
                    "prediction": pred,
                    "target_status": r["target_status"],
                    "reference_count": r["same_weekday_count4"],
                    "reference_oldest": r["same_weekday_oldest_date"],
                    "reference_newest": r["feature_newest_source_date"]
                    if method == MODEL_NAME
                    else r["same_weekday_newest_date"],
                    "scoreable": (r["target"] is not None and pred is not None),
                    "day_type": "weekend" if r["is_weekend"] == 1 else "weekday",
                    "hour_band": "peak" if r["is_peak_hour"] == 1 else "off_peak",
                }
            )
    return records, diagnostics, period_cutoff


def calibrate_holdout_from_september(cal_records, holdout_records, config, levels=NOMINAL_LEVELS):
    """Apply September 2026 signed-residual quantiles (strictly <= holdout_cutoff) to October 2026 predictions."""
    dates, _ = validate_config(config)
    holdout_start = dates["holdout_start"]
    first_issued = holdout_start - timedelta(days=1)

    cal_scoreable = [
        r for r in cal_records if r.get("scoreable") and r.get("actual") is not None and r.get("prediction") is not None
    ]
    ho_scoreable = [
        r for r in holdout_records if r.get("scoreable") and r.get("actual") is not None and r.get("prediction") is not None
    ]

    lags = sorted({int(r["lag_days"]) for r in ho_scoreable})
    methods = sorted({str(r["method"]) for r in ho_scoreable})

    calibrated_records = []
    leakage_audit_count = 0
    stratum_usage = {}

    for lag in lags:
        holdout_cutoff = next_day_window(first_issued, lag).observed_through
        cutoff_str = holdout_cutoff.isoformat()

        for method in methods:
            past_rows = [
                r
                for r in cal_scoreable
                if int(r["lag_days"]) == lag
                and str(r["method"]) == method
                and str(r["target_day"]) <= cutoff_str
            ]
            target_rows = [
                r
                for r in ho_scoreable
                if int(r["lag_days"]) == lag and str(r["method"]) == method
            ]
            if not past_rows or not target_rows:
                raise ValidationError(
                    f"missing calibration or holdout rows for lag={lag} method={method}"
                )

            by_full_stratum = {}
            by_station_band = {}
            global_res = []
            for pr in past_rows:
                if str(pr["target_day"]) > cutoff_str:
                    raise ValidationError("future residual leaked into holdout calibrator")
                leakage_audit_count += 1
                res = float(pr["actual"]) - float(pr["prediction"])
                full_key = (str(pr["station_complex_id"]), str(pr["day_type"]), str(pr["hour_band"]))
                sb_key = (str(pr["station_complex_id"]), str(pr["hour_band"]))
                by_full_stratum.setdefault(full_key, []).append(res)
                by_station_band.setdefault(sb_key, []).append(res)
                global_res.append(res)

            for k in by_full_stratum:
                by_full_stratum[k].sort()
            for k in by_station_band:
                by_station_band[k].sort()
            global_res.sort()

            for tr in target_rows:
                full_key = (str(tr["station_complex_id"]), str(tr["day_type"]), str(tr["hour_band"]))
                sb_key = (str(tr["station_complex_id"]), str(tr["hour_band"]))
                if len(by_full_stratum.get(full_key, ())) >= MIN_STRATUM_SAMPLES:
                    res_pool = by_full_stratum[full_key]
                    stratum_used = "station_daytype_hourband"
                elif len(by_station_band.get(sb_key, ())) >= MIN_STRATUM_SAMPLES:
                    res_pool = by_station_band[sb_key]
                    stratum_used = "station_hourband"
                else:
                    res_pool = global_res
                    stratum_used = "global_lag_method"
                stratum_usage[stratum_used] = stratum_usage.get(stratum_used, 0) + 1

                pred = float(tr["prediction"])
                actual = float(tr["actual"])
                rec = {
                    "fold_start": holdout_start.isoformat(),
                    "fold_cutoff": cutoff_str,
                    "target_day": str(tr["target_day"]),
                    "station_complex_id": str(tr["station_complex_id"]),
                    "hour": int(tr["hour"]),
                    "day_type": str(tr["day_type"]),
                    "hour_band": str(tr["hour_band"]),
                    "lag_days": lag,
                    "method": method,
                    "actual": actual,
                    "prediction": pred,
                    "calibration_sample_count": len(res_pool),
                    "calibration_stratum": stratum_used,
                    "intervals": {},
                }
                for level in levels:
                    alpha = 1.0 - level
                    q_lo = empirical_quantile(res_pool, alpha / 2.0)
                    q_hi = empirical_quantile(res_pool, 1.0 - alpha / 2.0)
                    lower = max(0.0, pred + q_lo)
                    upper = max(lower, pred + q_hi)
                    covered = lower <= actual <= upper
                    rec["intervals"][f"p{int(round(level * 100))}"] = {
                        "nominal": level,
                        "lower": round(lower, 3),
                        "upper": round(upper, 3),
                        "width": round(upper - lower, 3),
                        "covered": covered,
                        "winkler_score": round(winkler_score(actual, lower, upper, level), 3),
                    }
                calibrated_records.append(rec)

    return calibrated_records, leakage_audit_count, stratum_usage


def evaluate_final_holdout(observations, config, as_of_pacific=None):
    """Run one-shot September 2026 calibration and October 2026 final holdout evaluation."""
    release_day, evaluated_on = verify_holdout_release_date(config, as_of_pacific=as_of_pacific)
    dates, _ = validate_config(config)
    bounds = (dates["development_start"], dates["holdout_end_exclusive"])
    if any(not bounds[0] <= obs.stamp.date() < bounds[1] for obs in observations):
        raise ValidationError("observation outside declared full study period refused")

    september_coverage = audit_period_coverage(
        observations, dates["calibration_start"], dates["calibration_end_exclusive"]
    )
    october_coverage = audit_period_coverage(
        observations, dates["holdout_start"], dates["holdout_end_exclusive"]
    )

    history = FeatureHistory(observations)
    stations = tuple(sorted(config["station_complex_ids"]))

    cal_records = []
    cal_diagnostics = []
    holdout_records = []
    holdout_diagnostics = []

    for lag in config["publication_lag_days"]:
        first_target = dates["development_start"] + timedelta(days=lag + 1)
        lag_rows = []
        day = first_target
        while day < dates["holdout_end_exclusive"]:
            for station in config["station_complex_ids"]:
                for hour in range(24):
                    lag_rows.append(history.build_row(station, day, hour, lag, bounds=bounds))
            day += timedelta(days=1)

        c_recs, c_diag, _ = _score_period_with_frozen_model(
            lag_rows,
            dates["calibration_start"],
            dates["calibration_end_exclusive"],
            lag,
            stations,
            history.dst_days,
            bounds,
        )
        cal_records.extend(c_recs)
        cal_diagnostics.append(c_diag)

        h_recs, h_diag, _ = _score_period_with_frozen_model(
            lag_rows,
            dates["holdout_start"],
            dates["holdout_end_exclusive"],
            lag,
            stations,
            history.dst_days,
            bounds,
        )
        holdout_records.extend(h_recs)
        holdout_diagnostics.append(h_diag)

    calibrated_holdout, cal_leakage_checks, stratum_usage = calibrate_holdout_from_september(
        cal_records, holdout_records, config, levels=NOMINAL_LEVELS
    )
    calibration_summary = summarize_calibration(calibrated_holdout, levels=NOMINAL_LEVELS)

    return {
        "release_day": release_day.isoformat(),
        "evaluated_on_pacific": evaluated_on.isoformat(),
        "september_coverage": september_coverage,
        "october_coverage": october_coverage,
        "calibration_records": cal_records,
        "calibration_diagnostics": cal_diagnostics,
        "holdout_records": holdout_records,
        "holdout_diagnostics": holdout_diagnostics,
        "holdout_interval_calibration": {
            "nominal_levels": list(NOMINAL_LEVELS),
            "min_stratum_samples": MIN_STRATUM_SAMPLES,
            "calibration_residual_source": "September 2026 predictions with target_day <= holdout_start_observed_through",
            "leakage_checks_verified": cal_leakage_checks,
            "stratum_usage_counts": stratum_usage,
            **calibration_summary,
        },
    }


def _compute_duckdb_period_metrics(records, period_start_str, period_end_exclusive_str):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=True) as tmp:
        for row in records:
            tmp.write(json.dumps(row, allow_nan=False) + "\n")
        tmp.flush()
        with duckdb.connect() as db:
            columns = "{" + ",".join(f"'{name}':'{kind}'" for name, kind in MODEL_PREDICTION_TYPES.items()) + "}"
            db.execute(
                f"CREATE TABLE predictions AS SELECT * FROM read_json(?, format='newline_delimited', columns={columns})",
                [tmp.name],
            )
            violations = db.execute(
                """
                SELECT count(*) FROM predictions
                WHERE reference_newest > observed_through
                   OR observed_through >= issued_on
                   OR issued_on >= target_day
                   OR target_day < ?
                   OR target_day >= ?
                """,
                [period_start_str, period_end_exclusive_str],
            ).fetchone()[0]
            if violations:
                raise ValidationError(f"holdout chronology audit failed with {violations} violations")

            mismatch = db.execute(
                """
                SELECT count(*) FROM (
                    SELECT lag_days, count(DISTINCT scored) AS distinct_counts
                    FROM (
                        SELECT lag_days, method, count(*) FILTER (WHERE scoreable) AS scored
                        FROM predictions
                        GROUP BY lag_days, method
                    )
                    GROUP BY lag_days
                    HAVING count(DISTINCT scored) <> 1
                )
                """
            ).fetchone()[0]
            if mismatch:
                raise ValidationError("scored case count mismatch across methods in holdout evaluation")

            return {
                "chronology_violations": violations,
                "overall": metrics(db, ["lag_days", "method"]),
                "by_station": metrics(db, ["station_complex_id", "lag_days", "method"]),
                "by_day_type": metrics(db, ["day_type", "lag_days", "method"]),
                "by_hour_band": metrics(db, ["hour_band", "lag_days", "method"]),
            }


def run_final_holdout_evaluation(panel_dir, destination, config, report_path=None, as_of_pacific=None):
    """Execute full-study audit, September calibration, and one-shot October 2026 holdout scoring."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("holdout evaluation output already exists")
    observations, audit = load_full_study_panel(panel_dir, config)
    result = evaluate_final_holdout(observations, config, as_of_pacific=as_of_pacific)

    cal_metrics = _compute_duckdb_period_metrics(
        result["calibration_records"],
        config["calibration_start"],
        config["calibration_end_exclusive"],
    )
    holdout_metrics = _compute_duckdb_period_metrics(
        result["holdout_records"],
        config["holdout_start"],
        config["holdout_end_exclusive"],
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".holdout-", dir=destination.parent))
    try:
        all_saved = result["calibration_records"] + result["holdout_records"]
        with (stage / "holdout_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in all_saved:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

        with duckdb.connect() as db:
            columns = "{" + ",".join(f"'{name}':'{kind}'" for name, kind in MODEL_PREDICTION_TYPES.items()) + "}"
            db.execute(
                f"CREATE TABLE predictions AS SELECT * FROM read_json(?, format='newline_delimited', columns={columns})",
                [str(stage / "holdout_predictions.jsonl")],
            )
            db.execute("COPY predictions TO " + sql_path(stage / "predictions.parquet") + " (FORMAT PARQUET)")

        (stage / "holdout_predictions.jsonl").unlink()
        parquet_hash = sha256(stage / "predictions.parquet")

        report = {
            "format_version": 1,
            "evaluation_type": "one_shot_final_holdout_october_2026",
            "holdout_release_pacific": result["release_day"],
            "evaluated_on_pacific": result["evaluated_on_pacific"],
            "model_name": MODEL_NAME,
            "methods_compared": list(ALL_METHODS),
            "study_config": config,
            "input_source_rows_sha256": audit["source_rows_sha256"],
            "input_source_version": audit["source_version"],
            "panel_parquet_sha256": audit["artifacts"]["station_hours.parquet"],
            "predictions_parquet_sha256": parquet_hash,
            "coverage_audit": {
                "september_2026_calibration": result["september_coverage"],
                "october_2026_holdout": result["october_coverage"],
            },
            "september_2026_calibration_period": {
                "model_diagnostics": result["calibration_diagnostics"],
                **cal_metrics,
            },
            "october_2026_final_holdout": {
                "model_diagnostics": result["holdout_diagnostics"],
                **holdout_metrics,
                "interval_calibration_from_september": result["holdout_interval_calibration"],
            },
            "peak_hours": list(PEAK_HOURS),
            "duckdb_version": duckdb.__version__,
            "limitations": [
                "One-shot final holdout evaluation opened on/after declared holdout_release_pacific (2026-12-02) with frozen model hyperparameters; no post-hoc model selection or tuning on October 2026.",
                "October 2026 prediction intervals are calibrated exclusively on September 2026 residuals with target_day <= holdout_start_observed_through.",
                "Current revised MTA records with simulated reporting lags across three Manhattan hubs (602, 611, 628); not an as-published or system-wide claim.",
            ],
        }

        formatted = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        (stage / "metrics.json").write_text(formatted, encoding="utf-8")
        if destination.exists():
            raise FileExistsError("holdout evaluation output appeared during run")
        stage.rename(destination)

        if report_path is not None:
            rp = Path(report_path)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(formatted, encoding="utf-8")
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="Aggregated full-study panel directory (2025-01-01 to 2026-11-01)")
    parser.add_argument("--config", type=Path, default=Path("study_config.json"))
    parser.add_argument("--output", type=Path, required=True, help="Output directory for holdout predictions and metrics")
    parser.add_argument("--report", type=Path, default=Path("reports/holdout_october_2026.json"))
    parser.add_argument("--as-of-pacific", type=str, default=None, help="Override Pacific date for testing gate")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = run_final_holdout_evaluation(
        args.panel,
        args.output,
        config,
        report_path=args.report,
        as_of_pacific=args.as_of_pacific,
    )
    print(
        json.dumps(
            {
                "evaluated_on_pacific": report["evaluated_on_pacific"],
                "october_coverage": report["coverage_audit"]["october_2026_holdout"],
                "october_overall": report["october_2026_final_holdout"]["overall"],
                "october_calibration_overall": report["october_2026_final_holdout"][
                    "interval_calibration_from_september"
                ]["overall"][:3],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
