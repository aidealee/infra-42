"""Check native flags and frozen model data without importing CUDA modules."""
import ast
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from mixdet.engine import launch_spec, check_info, hash_snapshot
from mixdet.profiles import MODELS, MODES, engine_root, load_profile


class LaunchContract(unittest.TestCase):
    def test_argv_matches_selected_native_parser(self):
        for mode in MODES:
            spec = launch_spec("llama31-8b", mode)
            kind = spec["engine"]
            src = Path(os.getenv(f"MIXDET_{kind.upper()}_SRC", engine_root() / kind))
            tree = ast.parse((src / "python/sglang/srt/server_args.py").read_text("utf8"))
            flags = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                     for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
            with self.subTest(mode=mode):
                self.assertFalse({v for v in spec["argv"] if v.startswith("--")} - flags)
                options = spec["settings"]
                self.assertEqual((options["tp_size"],options["dp_size"],options["pp_size"]),(4,1,1))
                self.assertEqual(spec["engine"], "project" if mode in ("upstream-fill","ready-only") else "upstream")
                self.assertFalse(options["enable_llm42"] and options["enable_deterministic_inference"])
                self.assertEqual(spec["env"]["CUDA_VISIBLE_DEVICES"], "0,1,2,3")
                self.assertNotIn("--enable-torch-symm-mem", spec["argv"])
                active = dict(options, model_path=spec["argv"][4])
                check_info(active, spec)
                with self.assertRaisesRegex(RuntimeError, "tp_size"):
                    check_info(dict(active, tp_size=1), spec)

    def test_both_model_snapshots_are_locked(self):
        for model in MODELS:
            spec = load_profile(model)
            self.assertEqual(len(spec["revision"]), 40)
            for name in ("config.json","tokenizer.json","model.safetensors.index.json"):
                self.assertIn(name, spec["files"])
            shards = {k:v for k,v in spec["files"].items() if k.endswith(".safetensors")}
            self.assertTrue(all(len(shard["sha256"]) == 64 for shard in shards.values()))
            self.assertEqual(len(shards), 4 if model == "llama31-8b" else 62)

    def test_incompatible_profile_flags_and_snapshot_mismatch(self):
        with self.assertRaises(ValueError):
            launch_spec("llama31-8b", "global", profile_verification=True)
        with self.assertRaises(ValueError):
            launch_spec("k2-think-v2", "ready-only", window_size=0)
        import tempfile
        with tempfile.TemporaryDirectory() as base, patch.dict(os.environ, MODEL_ROOT=base):
            with self.assertRaisesRegex(ValueError, "Missing or wrong-size"):
                hash_snapshot("k2-think-v2")
