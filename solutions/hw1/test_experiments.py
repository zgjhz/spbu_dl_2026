import unittest

import pandas as pd
import torch

from fashion import BaseNetwork, probe
from songs import YearNet, submission


class TestExperiments(unittest.TestCase):
    def test_all_nine_layers(self):
        torch.manual_seed(9)
        model = BaseNetwork("Identity", "Xavier")
        rows = probe(model, (torch.randn(16, 28, 28), torch.arange(16) % 10),
                     "Identity", "Xavier")
        self.assertEqual(len(rows), 9)
        for i in (0, 2, 4, 6):
            self.assertEqual(rows[i]["rms"], rows[i+1]["rms"])
            self.assertEqual(rows[i]["grad_rms"], rows[i+1]["grad_rms"])
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_year_model(self):
        torch.manual_seed(7)
        x = torch.randn(32, 90)
        x[:, 1] = 0
        y = torch.linspace(1922, 2011, len(x)).round()
        model = YearNet(x, y)
        model.loss(x, y).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        pred = model.predict(x[:7])
        self.assertEqual(pred.shape, (7,))
        self.assertEqual(pred.dtype, torch.long)
        torch.testing.assert_close(pred, model.predict(x[:7]))

    def test_submission_preserves_order(self):
        ids = pd.Index([29, 1, 567], name="id")
        pred = torch.tensor([2001, 1922, 2011])
        table = submission(ids, pred)
        self.assertEqual(list(table), ["index", "year"])
        self.assertEqual(table["index"].tolist(), list(ids))
        self.assertEqual(table["year"].tolist(), pred.tolist())
        with self.assertRaises(ValueError):
            submission(pd.Index([1, 1, 2]), pred)
        with self.assertRaises(ValueError):
            submission(ids, pred.float())
        with self.assertRaises(ValueError):
            submission(ids, pred[:2])
