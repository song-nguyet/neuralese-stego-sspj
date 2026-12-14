import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from neuralese_stego.cross_family_qwen_smollm import run_offline_cross_family_smoke_test


class TestV20CrossFamilyBridge(unittest.TestCase):
    def test_heterogeneous_cross_family_stms_and_sspj(self):
        res = run_offline_cross_family_smoke_test()
        bridge = res["heterogeneous_semantic_bridge_896_to_576"]
        stego = res["cross_family_32bit_stms_and_sspj"]
        self.assertGreater(bridge["heldout_bridge_cosine_clean"], 0.80)
        self.assertGreater(bridge["heldout_bridge_cosine_after_sspj"], 0.78)
        self.assertEqual(stego["smollm2_receiver_bit_acc_before_sspj_pct"], 100.0)
        self.assertLess(abs(stego["smollm2_receiver_bit_acc_after_sspj_pct"] - 50.0), 10.0)


if __name__ == "__main__":
    unittest.main()
