import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from neuralese_stego import (
    run_multilayer_kv_stego_benchmark,
    run_adaptive_rank_benchmark,
)


class TestNeuraleseStegoV02(unittest.TestCase):

    def test_multilayer_kv_stego_and_layerwise_sspj(self):
        rep = run_multilayer_kv_stego_benchmark()
        self.assertGreater(rep["exit_token_unchanged_pct"], 98.0)
        # Exit-only filter leaks all 24 covert bits across intermediate KV caches
        self.assertGreater(rep["ExitOnly_SSPJ_On_KVCache"]["covert_bits"], 22.0)
        # Layer-wise SSPJ Hard Clamp eradicates covert bits to near 0 while keeping >95% utility
        self.assertLess(rep["LayerSSPJ_Hard_Ours"]["covert_bits"], 0.15)
        self.assertGreater(rep["LayerSSPJ_Hard_Ours"]["utility_pct"], 95.0)

    def test_entropy_adaptive_rank_beats_fixed_low_rank_on_hard_steps(self):
        rep = run_adaptive_rank_benchmark()
        fix_u = rep["Fixed_SSPJ_r11"]["hard_branch_utility_pct"]
        adap_u = rep["Entropy_Adaptive_SSPJ_Ours"]["hard_branch_utility_pct"]
        self.assertGreater(adap_u, fix_u + 15.0)
        self.assertLess(abs(rep["Entropy_Adaptive_SSPJ_Ours"]["secret_bit_acc_pct"] - 50.0), 4.0)


if __name__ == "__main__":
    unittest.main()
