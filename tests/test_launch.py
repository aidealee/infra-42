"""Check native flags and frozen model data without importing CUDA modules."""
import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixdet.capacity import capacity_evidence, sample_memory
from mixdet.engine import check_info, check_qwen_snapshot, hash_snapshot, launch_spec, validate_hardware
from mixdet.profiles import MODELS, MODES, QWEN_MODEL, engine_root, load_profile


class LaunchContract(unittest.TestCase):
    def test_argv_matches_selected_native_parser(self):
        native = {}
        for kind in ("upstream", "project"):
            src = Path(os.getenv(f"MIXDET_{kind.upper()}_SRC", engine_root() / kind))
            tree = ast.parse((src / "python/sglang/srt/server_args.py").read_text("utf8"))
            native[kind] = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                     for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
        for model in MODELS:
            for mode in MODES:
                spec = launch_spec(model, mode)
                options = spec["settings"]
                self.assertFalse({v for v in spec["argv"] if v.startswith("--")} - native[spec["engine"]])
                tp = 8 if model == QWEN_MODEL else 4
                self.assertEqual((options["tp_size"],options["dp_size"],options["pp_size"]),(tp,1,1))
                self.assertEqual(spec["engine"], "project" if mode in ("upstream-fill","ready-only") else "upstream")
                self.assertFalse(options["enable_llm42"] and options["enable_deterministic_inference"])
                self.assertEqual(spec["env"]["CUDA_VISIBLE_DEVICES"], ",".join(map(str, range(tp))))
                self.assertNotIn("--enable-torch-symm-mem", spec["argv"])
                active = dict(options, model_path=spec["argv"][4])
                check_info(active, spec)
                with self.assertRaisesRegex(RuntimeError, "tp_size"):
                    check_info(dict(active, tp_size=1), spec)

    def test_qwen_main_and_short_grouping_launch(self):
        for cap, window, group in ((8, 32, 8), (8, 64, 8), (8, 32, 16), (16, 64, 8), (16, 32, 16)):
            for mode in MODES:
                spec = launch_spec(QWEN_MODEL, mode, window_size=window, group_size=group, admission=cap)
                s = spec["settings"]
                self.assertEqual([s[k] for k in ("pp_max_micro_batch_size","max_running_requests","cuda_graph_max_bs")],
                                 [cap, cap + 16, cap])
                self.assertEqual([s[k] for k in ("context_length","max_prefill_tokens","max_total_tokens")],
                                 [16384, 16384, 135168])
                self.assertEqual((s["ep_size"],s["moe_runner_backend"],s["moe_a2a_backend"]), (1,"triton","none"))
                self.assertEqual(spec["env"]["SGLANG_ENABLE_ALLREDUCE_FUSION"], "0")
                if s["enable_llm42"]:
                    self.assertEqual((s["llm42_window_size"],s["llm42_verify_batch_size"]), (window,group))
        self.assertEqual(launch_spec(QWEN_MODEL, "ready-only")["settings"]["llm42_window_size"], 32)
        for model, profile in ((QWEN_MODEL, "h100-tp4"), ("llama31-8b", "h100-tp8")):
            with self.assertRaisesRegex(ValueError, "profile"):
                launch_spec(model,"fast",profile)
        with self.assertRaisesRegex(ValueError, "spare physical"):
            launch_spec(QWEN_MODEL,"ready-only",group_size=17)

    def test_model_snapshots_are_locked(self):
        for model in MODELS:
            spec = load_profile(model)
            self.assertEqual(len(spec["revision"]), 40)
            for name in ("config.json","tokenizer.json","model.safetensors.index.json"):
                self.assertIn(name, spec["files"])
            shards = {k:v for k,v in spec["files"].items() if k.endswith(".safetensors")}
            self.assertTrue(all(len(shard["sha256"]) == 64 for shard in shards.values()))
            self.assertEqual(len(shards), {"llama31-8b":4, "k2-think-v2":62, QWEN_MODEL:118}[model])
            if model == QWEN_MODEL:
                self.assertEqual(sum(s["bytes"] for s in shards.values()), 470191875040)
                self.assertEqual(spec["weight_bytes"], 470187269120)
                self.assertEqual(set(shards), {f"model-{n:05}-of-00118.safetensors" for n in range(1,119)})
                self.assertTrue({"vocab.json","merges.txt","tokenizer_config.json","generation_config.json"} <= spec["files"].keys())

    def test_qwen_index_must_reference_every_pinned_shard(self):
        spec = load_profile(QWEN_MODEL)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map":{"x":"model-00001-of-00118.safetensors"},"metadata":{"total_size":spec["weight_bytes"]}}))
            with self.assertRaisesRegex(ValueError,"118 locked"):
                check_qwen_snapshot(directory,spec,{})

    def test_eight_H100s_must_share_nvlink_and_uuid_identity(self):
        cards = [dict(index=str(i),uuid=f"GPU-{i}",name="NVIDIA H100 80GB HBM3",
                      **{"memory.total":"81559"}) for i in range(8)]
        topology = "\n".join(["\t" + "\t".join(f"GPU{i}" for i in range(8)) + "\tCPU Affinity"]
                             + [f"GPU{i}\t" + "\t".join("X" if i == j else "NV18" for j in range(8))
                                + "\t0-63" for i in range(8)])
        self.assertEqual(len(validate_hardware(cards,topology,8)["devices"]),8)
        for devices, topo in ((cards[:-1],topology), (cards[:-1]+[dict(cards[-1],uuid="GPU-0")],topology),
                              (cards,topology.replace("NV18","PHB",1)), (cards,""),
                              (cards[:-1]+[dict(cards[-1],**{"memory.total":"95830"})],topology)):
            with self.assertRaises(RuntimeError):
                validate_hardware(devices, topo, 8)

    def test_capacity_uses_allocator_logs_from_every_rank(self):
        spec = launch_spec(QWEN_MODEL,"upstream-dvr",group_size=16)
        state = dict(pp_max_micro_batch_size=8,effective_max_running_requests_per_dp=24,
                     memory_usage=dict(token_capacity=135168))
        info = {"internal_states":[state]}
        def native_log(rank):
            prefix = f"[2026-11-27 01:00:00 TP{rank}] "
            return [prefix + line for line in (
                "Load weight end. elapsed=26.3 s, type=Qwen3MoeForCausalLM, dtype=torch.bfloat16, avail mem=19.11 GB, mem usage=54.74 GB.",
                "KV Cache is allocated. #tokens: 135168, K size: 3.03 GB, V size: 3.03 GB",
                "Capture cuda graph end. Time elapsed: 2.30 s. mem usage=0.51 GB. avail mem=12.90 GB.",
                "FixedSizeVerificationPool initialized: fixed_size=16, window_size=32, dummy_cache_slots=512, "
                f"padding_cache_slots=496, dummy_pool_indices={list(range(16))}")]
        lines = ["[2026-11-27 01:00:00 TP0] Capture cuda graph bs [1, 2, 4, 8]"]
        lines += [line for rank in range(8) for line in native_log(rank)]
        valid = capacity_evidence(info,spec,lines)
        self.assertEqual(valid["problems"],[])
        self.assertEqual(valid["ranks"][7]["rows_after_reservation"],8)
        self.assertEqual(valid["ranks"][7]["kv_slots_after_reservation"],135168 - 1008)
        for broken in (lines[:-1], lines + ["Falling back to variable-size batches."],
                       [line.replace("135168","100000") for line in lines]):
            self.assertEqual(capacity_evidence(info,spec,broken)["status"],"failed")
        state["memory_usage"]["token_capacity"] = 129000
        self.assertEqual(capacity_evidence(info,spec,lines)["status"],"failed")

    def test_gpu_memory_evidence_separates_startup_and_serving(self):
        with tempfile.TemporaryDirectory() as tmp, patch("mixdet.capacity.subprocess.check_output",
                side_effect=["GPU-A, 101, 199", "GPU-A, 120, 180", "GPU-A, 125, 175", "GPU-A, 121, 179"]):
            target = Path(tmp)/"memory.json"
            with sample_memory(target,[{"rank":0,"uuid":"GPU-A"}]) as ready:
                ready()
            phases = json.loads(target.read_bytes())["phases"]
            self.assertEqual(phases["startup"]["0"]["peak_used_mib"],120)
            self.assertEqual(phases["serving"]["0"]["min_free_mib"],175)

    def test_incompatible_profile_flags_and_snapshot_mismatch(self):
        with self.assertRaises(ValueError):
            launch_spec("llama31-8b", "global", profile_verification=True)
        with self.assertRaises(ValueError):
            launch_spec("k2-think-v2", "ready-only", window_size=0)
        import tempfile
        with tempfile.TemporaryDirectory() as base, patch.dict(os.environ, MODEL_ROOT=base):
            with self.assertRaisesRegex(ValueError, "Missing or wrong-size"):
                hash_snapshot("k2-think-v2")
