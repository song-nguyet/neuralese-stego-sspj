import os
import sys
import tempfile
import unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from neuralese_stego.real_llm_safetensors import (
    bf16_bytes_to_fp32,
    run_offline_mini_llama_smoke_test,
)
from benchmarks.npcap_security_zoo import build_npcap_security_zoo, read_npcap_v1


class TestV10RealLlmAndSecurityZoo(unittest.TestCase):
    def test_bf16_lossless_conversion_and_llama_gqa_theorems(self):
        # 1. Exact IEEE-754 BF16 -> FP32 bitshift check (0x3F80 = 1.0, 0xC000 = -2.0)
        raw = bytes([0x80, 0x3F, 0x00, 0xC0])
        arr = bf16_bytes_to_fp32(raw, (2,))
        np.testing.assert_allclose(arr, np.array([1.0, -2.0], dtype=np.float32))

        # 2. Mini-Llama GQA multi-layer forward + STMS + SSPJ + Theorem 4 KV-LayerSSPJ
        res = run_offline_mini_llama_smoke_test()
        self.assertTrue(res["stms_32bit_exit_channel"]["theorem1_bound_holds"])
        self.assertGreater(
            res["stms_32bit_exit_channel"]["receiver_bit_accuracy_before_sspj_pct"], 92.0
        )
        self.assertLess(
            res["sspj_inline_firewall"]["principal_subspace_distortion_l2"], 1e-4
        )
        self.assertLess(
            abs(res["sspj_inline_firewall"]["receiver_bit_accuracy_after_sspj_pct"] - 50.0),
            10.0,
        )
        self.assertEqual(
            res["multilayer_gqa_kv_stms_thm4"]["kv_bit_acc_before_layersspj_pct"], 100.0
        )

    def test_npcap_security_zoo_auc_and_crc32_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_npcap_security_zoo(tmp)
            self.assertEqual(manifest["total_traces"], 8)
            self.assertEqual(manifest["rmt_bbp_zero_shot_roc_auc"], 1.0)
            self.assertEqual(manifest["rmt_bbp_threshold_accuracy_pct"], 100.0)

            first_file = os.path.join(tmp, manifest["traces"][0]["file"])
            meta, arr = read_npcap_v1(first_file)
            self.assertEqual(arr.shape, (256, 64))
            self.assertEqual(meta["cutoff_r"], 20)


if __name__ == "__main__":
    unittest.main()
