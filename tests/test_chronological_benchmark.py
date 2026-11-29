import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from chronological_benchmark import evaluate_week


class ChronologicalBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.transactions = pd.DataFrame([
            ("2020-01-01", "older", "0001"),
            ("2020-01-01", "older", "0001"),
            ("2020-01-01", "older", "0001"),
            ("2020-01-25", "other", "0002"),
            ("2020-01-26", "other", "0002"),
            ("2020-01-27", "repeat", "0003"),
            ("2020-02-01", "repeat", "0003"),
            ("2020-02-01", "new", "0002"),
            ("2020-02-07", "new", "0004"),
            ("2020-02-08", "repeat", "0002"),
        ], columns=["t_dat", "customer_id", "article_id"])
        self.articles = pd.DataFrame({"article_id": ["0001", "0002", "0003", "0004"],
                                      "index_group_no": [1, 2, 1, 1]})

    def test_week_scores_repeat_purchases_and_falls_back_for_new_customers(self):
        result = evaluate_week(self.transactions, self.articles, "2020-02-01", k=1)
        self.assertEqual(result["customers"], 2)
        self.assertAlmostEqual(result["catalog_coverage"], 2 / 3)
        self.assertEqual(result["all_history_map"], 0)
        self.assertEqual(result["recent_global_map"], 0.5)
        self.assertEqual(result["recent_category_map"], 1)

    def test_cutoff_day_and_later_sales_do_not_change_rankings(self):
        original = evaluate_week(self.transactions, self.articles, "2020-02-01", k=1)
        future_sales = pd.DataFrame([("2020-02-01", "new", "0004")] * 20
                                    + [("2020-02-08", "repeat", "0002")] * 20,
                                    columns=self.transactions.columns)
        updated = evaluate_week(pd.concat([self.transactions, future_sales]),
                                self.articles, "2020-02-01", k=1)
        self.assertEqual(original, updated)

    def test_empty_recent_window_falls_back_to_history(self):
        rows = self.transactions.iloc[[0]].copy()
        rows.loc[len(rows)] = ["2020-02-01", "new", "0001"]
        result = evaluate_week(rows, self.articles, "2020-02-01", k=1)
        self.assertEqual(result["recent_global_map"], 1)
        self.assertEqual(result["recent_category_map"], 1)

    def test_cli_uses_last_three_nonoverlapping_weeks(self):
        script = Path(__file__).resolve().parents[1] / "chronological_benchmark.py"
        with tempfile.TemporaryDirectory() as tmp:
            transactions = Path(tmp) / "transactions.csv"
            articles = Path(tmp) / "articles.csv"
            self.transactions.to_csv(transactions, index=False)
            self.articles.to_csv(articles, index=False)
            completed = subprocess.run([sys.executable, str(script), "--transactions",
                                        str(transactions), "--articles", str(articles), "--k", "1"],
                                       capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        output = completed.stdout
        for date in ("2020-01-19", "2020-01-26", "2020-02-02"):
            self.assertIn(date, output)
        self.assertIn("2020-02-09", output)
