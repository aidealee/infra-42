"""The tokenizer fixture emits synthetic IDs; no model, dataset or weights are accessed."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixdet import trace
from mixdet.profiles import QWEN_MODEL


class Tokenizer:
    all_special_ids = [0, 7]
    def apply_chat_template(self, turns, **_):
        key, size = turns[0]["content"].split("-")
        return [int(key) + 8] * int(size) + [7]

    def encode(self, text, **_):
        return [7] if text == "<think>\n" else [6] * 20

    def get_vocab(self):
        return {"zero": 0, "word": 3, "another": 4, "think": 7}

    def get_chat_template(self):
        return "fixture_thinking_template"


def dialogs():
    return [{"conversations": [{"from": "human", "value": f"{i}-{1024 if i % 2 else 10}"},
                               {"from": "gpt", "value": "answer"}]} for i in range(64)]


class QwenTraceTests(unittest.TestCase):
    def test_frozen_strata_shapes_and_disjoint_pilot(self):
        data = trace.qwen_inputs(Tokenizer(), dialogs(), 12, 42, 16382)
        self.assertEqual(set(data), set(trace.QWEN_CORPORA))
        cohorts = [set(row["source_index"] for row in data[k]) for k in ("sharegpt", "mixed", "pilot")]
        self.assertEqual(len(set.union(*cohorts)), 36)
        for k in ("mixed", "pilot"):
            self.assertEqual(sum(r["stratum"] == "long" for r in data[k]), 6)
        for name, length, budget in [("synthetic_1024_256", 1024, 256),
                                     ("synthetic_4096_1024", 4096, 1024), ("short_group", 128, 192)]:
            row = next(data[name])
            self.assertEqual((len(row["input_ids"]), row["budget"]), (length, budget))
            self.assertFalse(set(row["input_ids"]) & set(Tokenizer.all_special_ids))
        self.assertEqual(trace.sample_count(QWEN_MODEL, "full"), 2048)
        self.assertEqual(trace.sample_count("llama31-8b", "full"), 4096)

    def test_manifest_and_content_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fixture.json"
            source.write_text(json.dumps(dialogs()))
            args = argparse.Namespace(trace_root=root, model=QWEN_MODEL, profile="h100-tp8",
                                      size="quick", seed=42, dataset_file=str(source))
            with patch.object(trace, "source_file", return_value=source), \
                 patch.object(trace, "load_tokenizer", return_value=Tokenizer()), \
                 patch.object(trace, "sample_count", return_value=12):
                trace.trace_command(args)
                target, meta = trace.open_trace(args)
                self.assertEqual(meta["version"], 2)
                self.assertEqual(meta["input_lengths"]["mixed"]["count"], 12)
                path = target / "pilot.jsonl"
                path.write_text("{}\n")
                with self.assertRaisesRegex(ValueError, "pilot trace checksum"):
                    trace.open_trace(args)
