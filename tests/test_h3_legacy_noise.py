import unittest

import torch

from turbodiffusion.h3.dit.legacy_noise import legacy_bf16_normal


class LegacyBf16NoiseTest(unittest.TestCase):
    def test_seeded_draw_is_deterministic(self):
        for count in (16, 17, 1000):
            first = legacy_bf16_normal((count,), torch.Generator("cpu").manual_seed(0))
            second = legacy_bf16_normal((count,), torch.Generator("cpu").manual_seed(0))
            self.assertEqual(first.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(first, second))

    def test_distribution_keeps_torch_211_bounds(self):
        # torch 2.11's scalar_t bf16 Box-Muller is bounded and slightly narrow.
        x = legacy_bf16_normal((1, 24, 72, 48, 84), torch.Generator("cpu").manual_seed(0)).float()
        self.assertLessEqual(x.abs().max().item(), 3.33)
        self.assertLess(x.std().item(), 1.0)

    def test_small_draws_keep_the_stock_torch_path(self):
        got = legacy_bf16_normal((8,), torch.Generator("cpu").manual_seed(0))
        want = torch.randn(8, generator=torch.Generator("cpu").manual_seed(0), dtype=torch.bfloat16)
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
