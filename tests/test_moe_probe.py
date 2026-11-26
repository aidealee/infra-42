import copy
import json
import tempfile
import unittest
from pathlib import Path

from mixdet.moe_probe import compare_rank, find_prefill_marker, marker_ids, read_run


def observation(name, rank):
    tokens = 256 if name == "verify" else int(name.split("-")[-1])
    kernel = {"gemm": {"up": {"BLOCK_SIZE_M": 32}, "down": None},
              "combine": "moe_sum_reduce_torch_compile" if tokens <= 32 else "moe_sum_reduce"}
    layer = {"input": "a", "gate": "b", "top8": list(range(8)), "weights": [0.125] * 8,
             "margin_8_9": 0.01, "local_experts": "c", "post_tp": "d", **kernel}
    return {"rank": rank, "phase": name, "row": 0, "position": 30, "token": 940,
            "tokens": tokens, "width": 32 if name == "verify" else tokens,
            "layers": {str(i): layer.copy() for i in range(94)}, "one_row_logit_shard": "e",
            "final_hidden": "f", "native_logits": "ff", "prefix_lengths": [30] + [0] * 7,
            "kernel": kernel}


class MoeProbeTests(unittest.TestCase):
    def test_marker_in_mixed_prefill(self):
        import torch
        ids = torch.tensor([1700] * 128 + marker_ids(31) + [1701] * 128)
        self.assertEqual(find_prefill_marker(ids, [128, 31, 128]), ("prefill-31", 158, 1, 31))
        self.assertIsNone(find_prefill_marker(ids[:128], [128]))

    def test_same_token_and_first_operator_difference(self):
        self.assertEqual(marker_ids(31), marker_ids(33)[:31])
        a = observation("prefill-31", 2)
        b = copy.deepcopy(a)
        self.assertIsNone(compare_rank(a, b))
        b["layers"]["19"]["post_tp"] = "another"
        self.assertEqual(compare_rank(a, b)["layer"], 19)
        b["position"] += 1
        with self.assertRaisesRegex(ValueError, "different logical tokens"):
            compare_rank(a, b)

    def test_eight_rank_operator_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            phases = ("prefill-31", "prefill-32", "prefill-33", "verify")
            for rank in range(8):
                path = out / f"moe-rank-{rank}.jsonl"
                path.write_text("".join(json.dumps(observation(p, rank)) + "\n" for p in phases))
            self.assertEqual(len(read_run(out, True, 32, 8)), 8)
            with self.assertRaisesRegex(ValueError, "geometry"):
                read_run(out, True, 64, 8)
            entries = [observation(p, rank) for p in phases]
            entries[0]["layers"]["26"]["gemm"] = {}
            path.write_text("".join(json.dumps(r) + "\n" for r in entries))
            with self.assertRaisesRegex(ValueError, "Incomplete native MoE"):
                read_run(out, True, 32, 8)
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "Missing"):
                read_run(out, True, 32, 8)
