"""Check route event handling without importing torch or loading an accelerator."""

import unittest

from probe import rank_fallbacks


class ProbeTests(unittest.TestCase):
    def test_rank_fallbacks(self):
        stats = {
            "mm|none|biren|dtype_override|returned": 2,
            "add.Tensor|none|wrapper_fallback|configured_none|returned": 1,
            "add.Tensor|unregistered|cpu_fallback|unregistered|returned": 2,
            "mul.Tensor|none|wrapper_fallback|configured_none|returned": 2,
            "mm|none|wrapper_fallback|configured_none|error": 1,
        }
        self.assertEqual(
            list(rank_fallbacks(stats).items()), [("add.Tensor", 3), ("mul.Tensor", 2)]
        )
        self.assertEqual(rank_fallbacks({}), {})

    def test_malformed_route(self):
        for stats in (
            {1: 1},
            {"bad": 1},
            {"a|b|c|d|returned": True},
            {"a|b|c|d|returned": 0},
            {"a|b|c|d|wrong": 1},
        ):
            with self.subTest(stats=stats), self.assertRaises(ValueError):
                rank_fallbacks(stats)
