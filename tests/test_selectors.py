import unittest

import torch

from inference import prune_tokens


class TestSelectors(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.toks = torch.randn(128, 32, generator=g)
        self.toks += torch.arange(128, dtype=torch.float32)[:, None] / 64

    def test_contract(self):
        names = ["random", "divprune", "otprune", "vlmpruner", "stprune"]
        got = {}
        for name in names:
            for kr in (0.5, 0.25, 1.0):
                idx, kept = prune_tokens(self.toks, kr, name, seed=0)
                k = max(1, int(round(128 * kr)))
                self.assertEqual(idx.numel(), k)
                self.assertEqual(idx.dtype, torch.long)
                self.assertTrue(bool((idx[1:] > idx[:-1]).all()))
                self.assertEqual(tuple(kept.shape), (k, 32))
                self.assertTrue(bool(torch.isfinite(kept).all()))
                if kr == 1.0:
                    self.assertTrue(torch.equal(idx, torch.arange(128)))
                if kr == 0.5:
                    got[name] = idx
        for a in names:
            for b in names:
                if a < b:
                    self.assertFalse(torch.equal(got[a], got[b]))

    def test_none(self):
        idx, kept = prune_tokens(self.toks, 0.5, "none")
        self.assertTrue(torch.equal(kept, self.toks))
        self.assertEqual(idx.numel(), 128)


if __name__ == "__main__":
    unittest.main()
