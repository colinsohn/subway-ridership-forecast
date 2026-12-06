"""Development explorer metrics, chronology and holdout guard regressions."""
import unittest

from explore import build_station_date_exploration, load_study_config
from ingest import ValidationError


def _synthetic_fold_predictions():
    """Build synthetic multi-fold predictions across March 2025 (fold 1) and June 2025 (fold 2)."""
    rows = []
    # Fold 1: 2025-03-01 .. 2025-03-02 (48 hours for station 611 -> >= 24 samples per stratum)
    for day_num in (1, 2):
        d_str = f"2025-03-0{day_num}"
        for hr in range(24):
            actual = 1000.0 + hr * 25.0
            for method, offset in (("pooled_boosted_trees", 15.0), ("seasonal_latest", 30.0), ("seasonal_mean4", -20.0)):
                rows.append(
                    {
                        "fold_start": "2025-03-01",
                        "target_day": d_str,
                        "issued_on": "2025-02-28",
                        "observed_through": "2025-02-27",
                        "station_complex_id": "611",
                        "hour": hr,
                        "day_type": "weekend",
                        "hour_band": "peak" if hr in (7, 8, 9, 16, 17, 18) else "off_peak",
                        "lag_days": 1,
                        "method": method,
                        "status": "observed",
                        "scoreable": True,
                        "actual": actual,
                        "prediction": actual - offset + (hr % 5) * 4.0,
                        "oldest_reference_date": "2025-02-01",
                        "newest_reference_date": "2025-02-22",
                    }
                )
    # Fold 2: 2025-06-07 (24 hours for station 611)
    for hr in range(24):
        actual = 1200.0 + hr * 30.0
        for method, offset in (("pooled_boosted_trees", 10.0), ("seasonal_latest", 35.0), ("seasonal_mean4", -25.0)):
            rows.append(
                {
                    "fold_start": "2025-06-01",
                    "target_day": "2025-06-07",
                    "issued_on": "2025-06-06",
                    "observed_through": "2025-06-05",
                    "station_complex_id": "611",
                    "hour": hr,
                    "day_type": "weekend",
                    "hour_band": "peak" if hr in (7, 8, 9, 16, 17, 18) else "off_peak",
                    "lag_days": 1,
                    "method": method,
                    "status": "observed",
                    "scoreable": True,
                    "actual": actual,
                    "prediction": actual - offset,
                    "oldest_reference_date": "2025-05-10",
                    "newest_reference_date": "2025-05-31",
                }
            )
    return rows


class TestForecastExplorer(unittest.TestCase):
    def setUp(self):
        self.config = load_study_config()
        self.records = _synthetic_fold_predictions()

    def test_explorer_returns_24_hour_profile_and_calibrated_intervals(self):
        report = build_station_date_exploration(
            prediction_records=self.records,
            config=self.config,
            station_complex_id="611",
            target_day_str="2025-06-07",
            lag_days=1,
            method="pooled_boosted_trees",
        )
        self.assertEqual(report["station_complex_id"], "611")
        self.assertEqual(report["target_day"], "2025-06-07")
        self.assertEqual(report["observed_through_cutoff"], "2025-06-05")
        self.assertTrue(report["holdout_locked"])
        self.assertEqual(report["daily_summary"]["scheduled_hours"], 24)
        self.assertEqual(report["daily_summary"]["scored_hours"], 24)
        self.assertEqual(report["daily_summary"]["interval_scored_hours"], 24)
        self.assertIsNotNone(report["daily_summary"]["empirical_coverage"])
        self.assertEqual(len(report["hourly_profile"]), 24)
        first_hour = report["hourly_profile"][0]
        self.assertIn("pooled_boosted_trees", first_hour["all_method_predictions"])
        self.assertIn("seasonal_latest", first_hour["all_method_predictions"])
        self.assertIn("seasonal_mean4", first_hour["all_method_predictions"])
        self.assertIn("p50", first_hour["calibrated_intervals"])
        self.assertIn("p80", first_hour["calibrated_intervals"])
        self.assertIn("p90", first_hour["calibrated_intervals"])
        self.assertGreater(report["daily_summary"]["empirical_coverage"]["p80"], 0.0)

    def test_explorer_strictly_refuses_october_2026_holdout_and_future_source_leakage(self):
        with self.assertRaises(ValidationError):
            build_station_date_exploration(
                prediction_records=self.records,
                config=self.config,
                station_complex_id="611",
                target_day_str="2026-10-15",
                lag_days=1,
            )

        # Inject a leaked source date after observed_through_cutoff (2025-06-05)
        leaked = [dict(r) for r in self.records]
        for r in leaked:
            if r["target_day"] == "2025-06-07":
                r["newest_reference_date"] = "2025-06-06"
        with self.assertRaises(ValidationError):
            build_station_date_exploration(
                prediction_records=leaked,
                config=self.config,
                station_complex_id="611",
                target_day_str="2025-06-07",
                lag_days=1,
            )

    def test_unscoreable_rows_are_displayed_but_excluded_from_metrics(self):
        for row in self.records:
            if row["target_day"] == "2025-06-07" and row["hour"] == 0:
                row["scoreable"] = False
                row["actual"] = 999999.0
        report = build_station_date_exploration(self.records, self.config, "611", "2025-06-07")
        self.assertEqual(report["daily_summary"]["scored_hours"], 23)
        self.assertEqual(report["daily_summary"]["mae"], 10.0)
        self.assertIsNone(report["hourly_profile"][0]["abs_error"])
        self.assertEqual(report["daily_summary"]["interval_scored_hours"], 23)

    def test_each_source_date_is_checked_even_when_other_source_is_valid(self):
        for row in self.records:
            if row["target_day"] == "2025-06-07":
                row["feature_newest_source_date"] = "2025-06-06"
        with self.assertRaises(ValidationError):
            build_station_date_exploration(self.records, self.config, "611", "2025-06-07")

    def test_duplicate_hours_and_undeclared_folds_are_rejected(self):
        with self.assertRaises(ValidationError):
            build_station_date_exploration(self.records + [dict(self.records[-3])], self.config, "611", "2025-06-07")
        with self.assertRaises(ValidationError):
            build_station_date_exploration(self.records, self.config, "611", "2025-05-07")


if __name__ == "__main__":
    unittest.main()
