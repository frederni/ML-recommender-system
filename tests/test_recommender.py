import importlib
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from utils.metrics import MAPk


cf = importlib.import_module("2-collaborative-filtering")


def rows(train, val, batch_size=2):
    data = cf.Data_HM.__new__(cf.Data_HM)
    data.df_id = pd.DataFrame(train + val, columns=["customer_id", "article_id", "label"])
    data.train = torch.utils.data.Subset(data, range(len(train)))
    data.val = torch.utils.data.Subset(data, range(len(train), len(train + val)))
    data.batch_size = batch_size
    data.transform = data.target_transform = None
    return data


class RecommenderTests(unittest.TestCase):
    def test_map_counts_each_relevant_item_once_and_accepts_short_lists(self):
        self.assertAlmostEqual(MAPk(4, [[1, 1], []], [[1, 1, 2], [3]]), 0.25)

    def test_map_uses_only_held_out_purchases_and_counts_missing_users(self):
        data = rows([(0, 1, 1)], [(0, 2, 1), (1, 2, 1), (2, 1, 0)])
        scores = cf.compute_map({0: [[1, 2]]}, data, k=12)
        np.testing.assert_array_equal(scores, [0.5, 0.0])

    def test_popularity_never_counts_validation_purchases(self):
        data = rows([(2, 1, 1)], [(0, 2, 1), (1, 2, 1)])
        self.assertEqual(cf.predictions_aggregator(data, by_index=False), {0: [[1]], 1: [[1]]})

    def test_split_keeps_duplicate_pairs_together_and_accepts_test_portion(self):
        transactions = pd.DataFrame({"customer_id": ["a"] * 10 + ["b"] * 10,
                                     "article_id": [1] * 10 + [2] * 10})
        torch.manual_seed(42)
        data = cf.Data_HM(20, 0, transactions, 4, test_portion=0.5)
        def pairs(subset):
            return set(data.get_data_from_subset(subset).itertuples(index=False, name=None))
        self.assertEqual((len(data.train), len(data.val)), (10, 10))
        self.assertFalse(pairs(data.train) & pairs(data.val))

    def test_integer_articles_keep_one_encoding_and_negatives_exclude_purchases(self):
        transactions = pd.DataFrame({"customer_id": ["a", "b"], "article_id": [1, 2]})
        data = cf.Data_HM(4, 0.5, transactions, 2, train_portion=0.5)
        self.assertEqual(data.le_art.classes_.tolist(), [1, 2])
        negatives = data.df_id.query("label == 0")
        self.assertTrue((negatives.customer_id != negatives.article_id).all())

    def test_validation_loss_averages_all_examples(self):
        data = rows([(0, 0, 1)], [(0, 1, 1), (0, 2, 0), (0, 3, 0)])
        model = cf.load_model(True, data, emb_sz=1, bias=False)
        with torch.no_grad():
            model.customer_embed.weight.fill_(1)
            model.art_embed.weight.copy_(torch.tensor([[0.0], [2.0], [2.0], [-2.0]]))
        params = cf.Hyperparameters(epochs=1, lr_rate=0, save_loss=False)
        expected = (2 + 3 * math.log1p(math.exp(-2))) / 3
        self.assertAlmostEqual(cf.train(model, data, params), expected, places=6)

    def test_checkpoint_ranks_training_catalog_in_descending_score_order(self):
        data = rows([(1, i, 1) for i in range(3)] + [(0, 3, 1)], [(0, 4, 1), (2, 4, 1)])
        model = cf.load_model(True, data, emb_sz=1, bias=False)
        with torch.no_grad():
            model.customer_embed.weight.fill_(1)
            model.art_embed.weight.copy_(torch.tensor([[2.0], [0.0], [1.0], [4.0], [3.0]]))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pth"
            torch.save(model.state_dict(), checkpoint)
            self.assertEqual(cf.topk_for_all_customers(checkpoint, data, k=2, baseline=True),
                             {0: [[0, 2]]})

    def test_extended_metadata_preserves_split_rows_and_indexes_high_groups(self):
        data = rows([(0, 0, 1), (1, 1, 1)], [(0, 1, 1), (1, 0, 0)])
        data.le_cust = cf.LabelEncoder().fit(["a", "b"])
        data.le_art = cf.LabelEncoder().fit(["0001", "0002"])
        customers = pd.DataFrame({"customer_id": ["a"], "age": [20]})
        articles = pd.DataFrame({"article_id": ["0001", "0002"],
                                 "index_group_no": [26, 1], "garment_group_no": [1001, 1025]})
        model = cf.load_model(False, data, emb_sz=2, customer_data=customers, article_data=articles)
        self.assertEqual(data.df_id[["customer_id", "article_id", "label"]].to_numpy().tolist(),
                         [[0, 0, 1], [1, 1, 1], [0, 1, 1], [1, 0, 0]])
        predictions = cf.rank_customers(model, data, baseline=False)
        self.assertEqual(set(predictions), {0})
        self.assertEqual(predictions[0][0], [1])

    def test_popularity_removes_seen_items_before_cutting_to_k(self):
        data = rows([(0, 1, 1), (1, 1, 1), (1, 2, 1)], [(0, 2, 1)])
        self.assertEqual(cf.predictions_aggregator(data, by_index=False, k=1), {0: [[2]]})

    def test_extended_checkpoint_with_legacy_feature_table_sizes(self):
        data = rows([(0, 0, 1), (1, 1, 1)], [(0, 1, 1)])
        data.df_id = data.df_id.assign(age=20, garment_group_no=1001, index_group_no=1)[
            ["customer_id", "article_id", "age", "garment_group_no", "index_group_no", "label"]
        ]
        legacy_model = cf.HM_Extended(2, 2, 20, 1, 1001, 2)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "legacy.pth"
            torch.save(legacy_model.state_dict(), checkpoint)
            self.assertEqual(cf.topk_for_all_customers(checkpoint, data), {0: [[1]]})

    def test_bundled_data_trains_without_kaggle_or_cached_files(self):
        params = cf.Hyperparameters(epochs=1, embedding_size=4, dataset_cases=80,
                                    dataset_batch_size=16, save_loss=False)
        for baseline in (True, False):
            with self.subTest(baseline=baseline):
                loss = cf.load_dataset_and_train(use_min_dataset=True, hyperparams=params,
                                                 baseline=baseline)
                self.assertTrue(math.isfinite(loss))

    def test_default_embedding_width_does_not_saturate_at_initialization(self):
        torch.manual_seed(42)
        ids = torch.arange(64)
        extended_rows = torch.stack((ids, ids, ids % 20 + 20,
                                     ids % 5 + 1001, ids % 5 + 1), dim=1)
        with torch.no_grad():
            baseline_scores = cf.HM_model(64, 64, 500)(ids, ids)
            extended_scores = cf.HM_Extended(64, 64, 60, 5, 5, 500)(extended_rows)
            no_bias_scores = cf.HM_Extended(64, 64, 60, 5, 5, 500, bias_nodes=False)(extended_rows)
        for scores in (baseline_scores, extended_scores, no_bias_scores):
            fraction = ((scores > 0.01) & (scores < 0.99)).float().mean().item()
            self.assertGreater(fraction, 0.95)
