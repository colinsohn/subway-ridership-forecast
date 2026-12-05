"""Unit and leakage tests for the one-shot October 2026 final holdout evaluation."""
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import unittest

from backtest import Observation
from holdout import (
    audit_period_coverage,
    evaluate_final_holdout,
    verify_holdout_release_date,
)
from ingest import ValidationError


def _synthetic_full_study_observations(config):
    """Build deterministic observations spanning 2025-01-01 .. 2026-11-01 with one missing October hour."""
    start = date.fromisoformat(config["development_start"])
    end = date.fromisoformat(config["holdout_end_exclusive"])
    dst_days = {date(2025, 3, 9), date(2025, 11, 2), date(2026, 3, 8)}
    obs = []
    day = start
    while day < end:
        is_dst = day in dst_days
        for s_idx, station in enumerate(config["station_complex_ids"]):
            for hour in range(24):
                stamp = datetime(day.year, day.month, day.day, hour, 0, 0)
                if is_dst:
                    obs.append(Observation(station, stamp, None, "excluded_dst_day"))
                elif station == "628" and day == date(2026, 10, 15) and hour == 3:
                    obs.append(Observation(station, stamp, None, "missing"))
                else:
                    base = 500.0 + s_idx * 150.0 + hour * 40.0 + (200.0 if day.weekday() < 5 else 0.0)
                    # Add mild smooth trend + deterministic variation
                    val = base + ((day - start).days % 7) * 5.0
                    obs.append(Observation(station, stamp, val, "observed"))
        day += timedelta(days=1)
    return obs


class HoldoutEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(Path("study_config.json").read_text(encoding="utf-8"))
        # Narrow lags in unit test for speed while preserving full study calendar boundaries
        self.fast_config = dict(self.config)
        self.fast_config["publication_lag_days"] = [1, 14]

    def test_release_date_gate_refuses_before_dec_2_and_allows_on_or_after(self):
        with self.assertRaises(ValidationError):
            verify_holdout_release_date(self.config, as_of_pacific="2026-12-01")

        rel, cur = verify_holdout_release_date(self.config, as_of_pacific="2026-12-02")
        self.assertEqual(rel, date(2026, 12, 2))
        self.assertEqual(cur, date(2026, 12, 2))

        rel2, cur2 = verify_holdout_release_date(self.config, as_of_pacific="2026-12-04")
        self.assertEqual(rel2, date(2026, 12, 2))
        self.assertEqual(cur2, date(2026, 12, 4))

    def test_one_shot_holdout_discloses_missing_hours_and_enforces_cutoffs(self):
        obs = _synthetic_full_study_observations(self.fast_config)
        cov = audit_period_coverage(obs, date(2026, 10, 1), date(2026, 11, 1))
        self.assertEqual(cov["scheduled_hours"], 31 * 24 * 3)
        self.assertEqual(cov["missing_hours"], 1)
        self.assertEqual(cov["missing_station_hours"][0]["station_complex_id"], "628")

        result = evaluate_final_holdout(obs, self.fast_config, as_of_pacific="2026-12-04")
        self.assertEqual(result["october_coverage"]["missing_hours"], 1)

        # Verify training cutoffs never cross into October or unpublished late-September days
        diag_by_lag = {d["lag_days"]: d for d in result["holdout_diagnostics"]}
        self.assertEqual(diag_by_lag[1]["period_start_observed_through"], "2026-09-29")
        self.assertEqual(diag_by_lag[14]["period_start_observed_through"], "2026-09-16")

        # Verify every October prediction obeys reference_newest <= observed_through < issued_on < target_day
        for rec in result["holdout_records"]:
            self.assertGreaterEqual(rec["target_day"], "2026-10-01")
            self.assertLess(rec["target_day"], "2026-11-01")
            self.assertLess(rec["observed_through"], rec["issued_on"])
            self.assertLess(rec["issued_on"], rec["target_day"])
            if rec["reference_newest"] is not None:
                self.assertLessEqual(rec["reference_newest"], rec["observed_through"])

        # Verify September-calibrated intervals scored all observed October station-hours
        cal_out = result["holdout_interval_calibration"]
        self.assertGreater(cal_out["leakage_checks_verified"], 0)
        self.assertEqual(len(cal_out["overall"]), 2 * 3)  # 2 lags x 3 methods
        for entry in cal_out["overall"]:
            self.assertEqual(entry["scored_hours"], 31 * 24 * 3 - 1)


if __name__ == "__main__":
    unittest.main()
