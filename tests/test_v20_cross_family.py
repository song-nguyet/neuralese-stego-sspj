import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import neuralese_stego.cross_family_qwen_smollm as cross_family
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
        scope = res["claim_scope"]
        self.assertEqual(
            scope["data_provenance"],
            "synthetic_random_manifolds_not_pretrained_weights",
        )
        self.assertIn("not end-to-end LLM generation", scope["benchmark_scope"])
        self.assertIn("constructed_known_carrier_channel", stego["metric_semantics"])

    def test_real_benchmark_reads_only_token_embedding_rows(self):
        empty = np.zeros((2, 8), dtype=np.float32)
        with (
            patch.object(cross_family, "load_matched_bpe_words", return_value=[("word", 0, 0)]),
            patch.object(
                cross_family,
                "fetch_safetensors_rows_bf16",
                side_effect=[empty, empty],
            ) as fetch,
            patch.object(
                cross_family,
                "evaluate_cross_family_bridge",
                return_value={"ok": True},
            ) as evaluate,
        ):
            result = cross_family.run_real_qwen25_to_smollm2_benchmark()

        self.assertEqual(result, {"ok": True})
        self.assertEqual(fetch.call_count, 2)
        self.assertTrue(
            all(call.args[1] == "model.embed_tokens.weight" for call in fetch.call_args_list)
        )
        self.assertEqual(
            evaluate.call_args.kwargs["data_provenance"],
            "pretrained_token_embedding_rows_not_hidden_states_or_logits",
        )

    def test_committed_result_declares_embedding_proxy_scope(self):
        result_path = Path(ROOT) / "results" / "cross_family_qwen25_smollm2_v2.json"
        data = json.loads(result_path.read_text())
        scope = data["claim_scope"]
        self.assertEqual(
            scope["data_provenance"],
            "pretrained_token_embedding_rows_not_hidden_states_or_logits",
        )
        self.assertIn("not end-to-end LLM generation", scope["benchmark_scope"])
        self.assertIn(
            "constructed_known_carrier_channel",
            data["cross_family_32bit_stms_and_sspj"]["metric_semantics"],
        )


if __name__ == "__main__":
    unittest.main()
