"""Проверки временной доступности, диагностики и отказов, без внешней сети/БД."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import forecasting as fc
import diagnostics
import processing
import gui_tasks
from gui_accounts import Accounts, ADMIN, ANALYST


class ForecastUpdateTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.period_range("2018-01", periods=100, freq="M")
        self.frame = pd.DataFrame({"fx_usd_yoy": np.arange(100) / 100,
                                   "nonworking_dev": 0.,
                                   "sochi_rainy_days_anom": 1.,
                                   "anapa_sunshine_h_anom": 2.}, index=self.index)
        self.settings = fc.ForecastSettings()
        self.origin = self.index[70]
        self.future = pd.period_range(self.origin + 1, periods=6, freq="M")
        rng = np.random.default_rng(42)
        self.y = pd.Series(np.exp(12 + .2 * np.sin(np.arange(55) * 2 * np.pi / 12)
                                  + rng.normal(0, .03, 55)), index=self.index[:55])

    def test_future_changes_do_not_change_features(self):
        before = fc.build_exog(self.frame, self.future, self.origin, self.settings)
        changed = self.frame.copy()
        # Календарь известен заранее, поэтому меняем только неизвестные факты.
        changed.loc[changed.index > self.origin,
                    ["fx_usd_yoy", "sochi_rainy_days_anom", "anapa_sunshine_h_anom"]] = 99999
        after = fc.build_exog(changed, self.future, self.origin, self.settings)
        pd.testing.assert_frame_equal(before, after)
        end = self.future[0] - 7
        expected = self.frame.loc[end - 2:end, "fx_usd_yoy"].mean()
        self.assertAlmostEqual(before.iloc[0]["fx_usd_yoy_mean3_lag7"], expected)
        self.assertTrue((before.sochi_rainy_days_anom == 0).all())

    def test_missing_month_does_not_compress_window(self):
        end = self.future[0] - 7
        changed = self.frame.drop(end - 1)
        x = fc.build_exog(changed, self.future, self.origin, self.settings)
        self.assertEqual(x.iloc[0]["fx_usd_yoy_mean3_lag7"], 0.)

    def test_each_winner_has_diagnostics(self):
        for model in fc.MODELS:
            with self.subTest(model=model):
                table, lb, acf, report = diagnostics.diagnose(
                    self.frame, self.y, model, self.settings)
                self.assertGreater(len(table), 15)
                self.assertTrue(np.isfinite(table.residual_log).all())
                self.assertEqual(report["model"], model)
                self.assertTrue(lb.lb_pvalue.between(0, 1).all())
                if model == "SARIMAX":
                    self.assertGreaterEqual(report["burn_in_excluded"], 13)

    def test_constant_residuals_are_reported_without_invalid_json(self):
        y = pd.Series(100., index=self.y.index)
        data = diagnostics.diagnose(self.frame, y, fc.BASELINE, self.settings)
        self.assertIsNone(data[3]["ljung_box_pvalue_last"])
        json.dumps(data[3], allow_nan=False)

    def test_diagnostic_chart_is_discovered_selected_and_exported_by_gui(self):
        import gui
        from unittest.mock import Mock
        data = diagnostics.diagnose(self.frame, self.y, fc.BASELINE, self.settings)
        label = "Диагностика лучшей модели"
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            chart = diagnostics.save_diagnostics(folder, data)
            self.assertEqual(chart, folder / "figures" / f"{label}.png")
            app = Mock()
            app.chart_source = None
            app.chart_select.get.return_value = label
            app.choose_chart = lambda: gui.TourFlow.choose_chart(app)
            app.export = lambda source: gui.TourFlow.export(app, source)
            with patch.object(gui.tasks, "active_results", return_value=folder), \
                 patch.object(gui, "set_rows"), patch.object(gui, "set_text"):
                gui.TourFlow.refresh_results(app)
            self.assertIn(label, app.charts)
            self.assertEqual(app.chart_path, chart)
            self.assertIsNotNone(app.chart_source)
            app.save_png.configure.assert_called_with(state="normal")
            destination = folder / "exported.png"
            with patch.object(gui.filedialog, "asksaveasfilename", return_value=str(destination)):
                gui.TourFlow.export_png(app)
            self.assertEqual(chart.read_bytes(), destination.read_bytes())
            app.chart_source.close()

    def test_old_results_without_diagnostics_still_open(self):
        import gui
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as d:
            app = Mock()
            app.chart_source = None
            app.chart_select.get.return_value = ""
            app.choose_chart = lambda: gui.TourFlow.choose_chart(app)
            with patch.object(gui.tasks, "active_results", return_value=Path(d)), \
                 patch.object(gui, "set_rows"), patch.object(gui, "set_text"):
                gui.TourFlow.refresh_results(app)
            self.assertEqual(app.charts, {})
            self.assertIsNone(app.chart_source)
            app.save_png.configure.assert_called_with(state="disabled")

    def test_scaling_uses_training_only(self):
        train = pd.DataFrame({"a": [1., 3., 5.]})
        future = pd.DataFrame({"a": [10000.]})
        a, b = fc._standardise(train, future)
        self.assertAlmostEqual(float(a.mean()), 0.)
        self.assertGreater(float(b[0, 0]), 1000.)

    def test_bad_target_is_rejected(self):
        frame = self.y.to_frame("placed_total")
        for broken in (frame.drop(frame.index[5]), pd.concat([frame, frame.iloc[:1]])):
            with self.assertRaises(ValueError):
                processing.target_series(broken, "placed_total")
        frame.iloc[5, 0] = 0
        with self.assertRaises(ValueError):
            processing.target_series(frame, "placed_total")

    def test_failure_does_not_give_model_easier_comparison(self):
        settings = fc.ForecastSettings(initial_train=48)
        def good(y, a, b, horizon):
            return np.full(horizon, float(y.iloc[-1]))
        def fails_once(y, a, b, horizon):
            if len(y) == 48:
                raise ValueError("simulated failure")
            return good(y, a, b, horizon)
        models = {fc.BASELINE: good, "Регрессия": good, "SARIMAX": fails_once}
        with patch.object(fc, "available_models", return_value=models):
            result = fc.run_forecasting(self.frame, self.y, settings)
        self.assertEqual(result.validation["excluded_origins"], 1)
        self.assertEqual(result.metrics.n.nunique(), 1)

    def test_calibration_does_not_use_future_actuals(self):
        backtest = fc.rolling_backtest(self.frame, self.y, self.settings,
                                      {fc.BASELINE: fc.seasonal_naive})
        before = fc.check_interval_coverage(backtest, min_errors=2)
        row = before.iloc[0]
        changed = backtest.copy()
        changed.loc[changed.period > row.origin, "actual"] *= 10
        after = fc.check_interval_coverage(changed, min_errors=2)
        match = after[(after.origin == row.origin) & (after.h == row.h)].iloc[0]
        self.assertEqual(row.lower, match.lower)
        self.assertEqual(row.upper, match.upper)

    def test_accounts_enforce_roles_and_wrong_password(self):
        with tempfile.TemporaryDirectory() as d:
            accounts = Accounts(Path(d) / "accounts.db")
            admin = accounts.create("admin", "testing123", ADMIN, None)
            analyst = accounts.create("analyst", "testing456", ANALYST, admin)
            with self.assertRaises(ValueError):
                accounts.authenticate("admin", "incorrect")
            with self.assertRaises(PermissionError):
                accounts.create("other", "testing789", ANALYST, analyst)
            self.assertEqual(accounts.authenticate("analyst", "testing456").role, ANALYST)

    def test_failed_calculation_preserves_previous_run(self):
        with tempfile.TemporaryDirectory() as d:
            state = Path(d)
            runs = state / "runs"
            previous = runs / "old"
            previous.mkdir(parents=True)
            (previous / "run.json").write_text("{}")
            mart = state / "mart.csv"
            mart.write_text("placeholder")
            with patch.multiple(gui_tasks, STATE=state, RUNS=runs), \
                 patch.object(gui_tasks, "read_config", return_value={}), \
                 patch.object(gui_tasks, "offline_mart", return_value=mart), \
                 patch("main.step_analyze", side_effect=ValueError("simulated failure")):
                with self.assertRaises(ValueError):
                    gui_tasks.run("analyze")
                self.assertEqual(gui_tasks.active_results(), previous)
                self.assertEqual(list(runs.iterdir()), [previous])

    def test_invalid_excel_is_rejected(self):
        with self.assertRaises(ValueError):
            gui_tasks.check_excel(Path("does-not-exist.xlsx"))

    def test_second_rosstat_load_does_not_repeat_records(self):
        import collection
        from unittest.mock import Mock
        config = {"sources": {"rosstat": {"file": __file__, "indicators": {}}},
                  "region": {"rosstat_name": "Краснодарский край"}}
        record = {"indicator": "placed_total", "period": "2026-08",
                  "value": 100., "footnote": False}
        store = Mock()
        store.query.side_effect = [[], [("placed_total", "2026-08")]]
        store.upsert.side_effect = [1, 0]
        with patch.object(collection.rosstat, "parse", return_value=[record]):
            collection.run_rosstat(store, config, "one", False)
            collection.run_rosstat(store, config, "two", False)
        calls = store.upsert.call_args_list
        self.assertEqual(len(calls[0].args[2]), 1)
        self.assertEqual(calls[1].args[2], [])

    def test_damaged_excel_is_logged_as_failure(self):
        import collection
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "broken.xlsx"
            bad.write_text("not an Excel workbook")
            store = Mock()
            config = {"sources": {"rosstat": {"file": str(bad), "indicators": {}}},
                      "region": {"rosstat_name": "Краснодарский край"}}
            collection.run_rosstat(store, config, "test", False)
            self.assertEqual(store.log_finish.call_args.args[2], "failed")
            store.upsert.assert_not_called()

    def test_partial_source_failure_is_visible(self):
        import collection
        record = ("test", "weather", None, "failed", 0, 0, None, None, "timeout")
        config = {"sources": {"rosstat": {"enabled": False}},
                  "storage": {"postgres": {}}}
        with patch.object(collection, "collect", return_value=0), \
             patch.object(gui_tasks, "journal", return_value=[record]):
            warnings = gui_tasks.collect_sources(config, Path("unused.xlsx"))
        self.assertEqual(warnings, ["Погода"])

    def test_unavailable_database_error_is_not_swallowed(self):
        import psycopg2
        with patch.object(psycopg2, "connect", side_effect=psycopg2.OperationalError("unavailable")):
            with self.assertRaises(psycopg2.OperationalError):
                gui_tasks.journal(pg_config={})

    def test_http_timeout_retry_and_rate_limit(self):
        import requests
        from ingest import http
        with patch.object(http.requests, "get", side_effect=requests.Timeout), \
             patch.object(http.time, "sleep"):
            with self.assertRaises(http.SourceUnavailable):
                http.get("https://example.invalid", max_retries=2)
        from unittest.mock import Mock
        responses = [Mock(status_code=429), Mock(status_code=200)]
        with patch.object(http.requests, "get", side_effect=responses) as get, \
             patch.object(http.time, "sleep"):
            self.assertEqual(http.get("https://example.invalid").status_code, 200)
            self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
