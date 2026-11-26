import ast
import asyncio
import importlib
import inspect
import json
import os
import tempfile
import time
import unittest
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from fixtures.engine.cpu import Allocator, Batch, ReqPool, Target, engine_modules, scheduler_methods
from mixdet.profiles import engine_root


class Finish(NS):
    def to_json(self):
        return vars(self).copy()


class Abort(Finish):
    pass


class EngineCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.getenv("MIXDET_PROJECT_SRC", engine_root() / "project")).resolve()
        cls.srt = cls.source / "python/sglang/srt"
        context = engine_modules(cls.source)
        cls.engine = context.__enter__()
        cls.addClassCleanup(context.__exit__, None, None, None)
        cls.contract = importlib.import_module("sglang.srt.llm42.service_contract")
        cls.Req = scheduler_methods(
            cls.srt / "managers/schedule_batch.py", "Req",
            ["finished", "check_finished", "_check_token_based_finish", "_check_vocab_boundary_finish",
             "_check_str_based_finish", "output_ids_through_stop", "init_incremental_detokenize", "reset_for_retract"],
            FINISH_MATCHED_TOKEN=Finish, FINISH_LENGTH=Finish, INIT_INCREMENTAL_DETOKENIZATION_OFFSET=5,
        )

    def request(self, pool, allocator, suffix, *, strict=True, prompt=(3, 5), budget=64):
        req = self.Req()
        req.req_pool_idx = pool.free_slots.pop(0)
        req.rid = f"cpu-{req.req_pool_idx}"
        req.origin_input_ids = list(prompt)
        req.origin_input_ids_unpadded = list(prompt)
        req.output_ids = [7, *suffix]
        req.llm42_verified_tokens = 1
        req.is_deterministic = strict
        req.is_retracted = req.finished_output = False
        req.finished_reason = req.finished_len = req.to_finish = None
        req.eos_token_ids = {1}
        req.tokenizer = req.grammar = None
        req.vocab_size = 256
        req.sampling_params = NS(is_deterministic=strict, max_new_tokens=budget, stop_token_ids=[2],
                                 ignore_eos=False, stop_strs=[], stop_regex_strs=[], stream_interval=1,
                                 skip_special_tokens=True, spaces_between_special_tokens=False, no_stop_trim=False)
        req.llm42_num_rollbacks = req.llm42_tokens_rolled_back = req.llm42_num_verification_windows = 0
        req.llm42_discarded_candidates = req.llm42_corrected_tokens = req.llm42_decode_tokens = 0
        req.return_logprob = req.return_hidden_states = req.return_routed_experts = False
        req.output_token_logprobs_val = None
        req.send_token_offset = req.send_output_token_logprobs_offset = req.send_decode_id_offset = 0
        req.surr_offset = req.read_offset = None
        req.stream = True
        req.customized_info = req.http_worker_ipc = None
        req.time_stats = Mock(completion_time=0, prefill_finished_ts=1)
        req.cached_tokens = req.retraction_count = 0
        req.decoded_text = ""
        valid = len(prompt) + len(req.output_ids) - 1
        req.kv_committed_len = req.kv_allocated_len = valid
        req.decode_batch_idx = len(suffix)
        slots = allocator.alloc(valid)
        pool.req_to_token[req.req_pool_idx, :valid] = slots.int()
        allocator.values[slots] = 1  # Fast path KV distinguishable from verifier writes.
        return req

    def rig(self, predictions=(), *, rows=2, width=3, policy="ready-only", context=16):
        pool, allocator, target = ReqPool(context=context), Allocator(128), Target(predictions)
        worker = self.engine.LLM42Worker(target, fixed_requests_per_verify=rows, window_size=width,
                                          group_policy=policy, req_to_token_pool=pool,
                                          token_to_kv_pool_allocator=allocator)
        return pool, allocator, worker, target

    @staticmethod
    def batch(reqs, pool, allocator):
        lengths = torch.tensor([len(req.origin_input_ids) + len(req.output_ids) - 1 for req in reqs])
        return Batch(reqs=reqs, req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
                     output_ids=torch.tensor([r.output_ids[-1] for r in reqs]), seq_lens=lengths,
                     seq_lens_cpu=lengths.clone(), device="cpu", model_config=NS(vocab_size=256),
                     tree_cache=None, spec_algorithm=NS(is_none=lambda: True), return_logprob=False)

    def test_raw_request_contract(self):
        validate = self.contract.validate_request
        validate(NS(sampling_params={"is_deterministic": False, "temperature": 1, "json_schema": "ordinary"}))
        validate(NS(input_ids=[5], sampling_params={"is_deterministic": True, "temperature": 0,
                                                      "stop_token_ids": [1], "max_new_tokens": 1}))
        for extra in ({"temperature": 0.5}, {"stop": "x"}, {"regex": "a"}, {"top_p": 0.1},
                      {"max_new_tokens": 0}, {"is_deterministic": 1}, {"is_deterministic": [True]}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate(NS(sampling_params={"is_deterministic": True, "temperature": 0, **extra}))
        for fields in ({"input_ids": [[1], [2]]}, {"return_hidden_states": True}, {"return_logprob": True}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate(NS(sampling_params={"is_deterministic": True, "top_k": 1}, **fields))
        with self.assertRaises(ValueError):
            validate(NS(sampling_params=[{"is_deterministic": True}]))

    def test_native_http_validation_and_tp_worker_wiring(self):
        manager = scheduler_methods(
            self.srt / "managers/tokenizer_manager.py", "TokenizerManager", ["generate_request"],
            GenerateReqInput=NS, time=time,
        )()
        manager.server_args = NS(enable_llm42=3)
        manager.preferred_sampling_params = {}
        manager.auto_create_handle_loop = Mock()
        http_file = self.srt / "entrypoints/http_server.py"
        module = ast.parse(http_file.read_bytes(), filename=str(http_file))
        handler = next(node for node in module.body if isinstance(node, ast.AsyncFunctionDef)
                       and node.name == "generate_request")
        self.assertTrue(any(isinstance(node, ast.Constant) and node.value == "/generate"
                            for decorator in handler.decorator_list for node in ast.walk(decorator)))
        handler.decorator_list = []
        module.body = [ast.parse("from __future__ import annotations").body[0], handler]
        bindings = {"_global_state": NS(tokenizer_manager=manager), "logger": Mock(),
                    "_create_error_response": lambda exc: (400, str(exc))}
        exec(compile(module, str(http_file), "exec"), bindings)
        for stream in (True, False):
            with self.subTest(stream=stream):
                obj = NS(stream=stream, received_time=None,
                         sampling_params={"is_deterministic": True, "temperature": 0.7})
                code, detail = asyncio.run(bindings["generate_request"](obj, NS(state=NS())))
                self.assertEqual(code, 400)
                self.assertIn("greedy", detail)

        source = (self.srt / "managers/scheduler.py").read_bytes()
        scheduler = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
        init = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef) and n.name == "init_model_worker")
        call = next(n for n in ast.walk(init) if isinstance(n, ast.Call) and ast.unparse(n.func) == "LLM42Worker")
        signature = inspect.signature(self.engine.LLM42Worker)
        bound = signature.bind(*[ast.unparse(node) for node in call.args],
                               **{k.arg: ast.unparse(k.value) for k in call.keywords})
        self.assertEqual(bound.arguments["target_worker"], "self.model_worker")
        self.assertIn("self.model_worker = self.tp_worker", ast.unparse(init))
        self.assertEqual(bound.arguments["group_policy"], "self.server_args.llm42_group_policy")
        self.assertEqual(bound.arguments["fixed_requests_per_verify"], "self.server_args.llm42_verify_batch_size")
        fa3 = ast.parse((self.srt / "layers/attention/flashattention_backend.py").read_bytes())
        page = next(n for n in ast.walk(fa3) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id == "verification_page_table")
        self.assertEqual(len(page.args), len(inspect.signature(self.contract.verification_page_table).parameters))

    def test_group_selection_order_and_zero_forward(self):
        pool, allocator, worker, target = self.rig()
        ordinary = self.request(pool, allocator, [4, 5, 6], strict=False)
        partial = self.request(pool, allocator, [4])
        empty = self.request(pool, allocator, [])
        self.assertEqual(worker.check_and_verify_deterministic_requests(
            self.batch([ordinary, partial, empty], pool, allocator)), [])
        self.assertEqual(target.steps, [])
        ready = [self.request(pool, allocator, [4, 5, 6]) for _ in range(3)]
        tail = self.request(pool, allocator, [1])
        tail.check_finished()
        retired = self.request(pool, allocator, [4, 5, 6])
        retired.is_retracted = True
        select = self.contract.select_groups
        for n, expected in ((0, []), (1, [[ready[0]]]), (2, [ready[:2]]), (3, [ready[:2], ready[2:]])):
            mixed = [partial, ordinary, empty, retired, *ready[:n]]
            self.assertEqual(select(mixed, 3, 2, "ready-only"), expected)
        self.assertEqual(select([partial, *ready], 3, 2, "upstream-fill"), [ready[:2], [ready[2], partial]])
        self.assertEqual(select([ordinary, partial, tail], 3, 2, "ready-only"), [[tail]])

    def test_tokenizer_drains_pending_events_before_final_response(self):
        manager = scheduler_methods(
            self.srt / "managers/tokenizer_manager.py", "TokenizerManager", ["_wait_one_response"],
            asyncio=asyncio, time=time, _REQUEST_STATE_WAIT_TIMEOUT=1, HTTPStatus=HTTPStatus,
        )()
        manager.request_logger = Mock()
        manager.model_config = NS(is_multimodal_gen=False)
        manager.request_metrics_exporter_manager = NS(exporter_enabled=lambda: False)
        obj = NS(stream=True)

        async def read(incremental):
            manager.server_args = NS(stream_output=incremental)
            pending = [
                {"text": "a", "output_ids": [7], "meta_info": {"finish_reason": None}},
                {"text": "abc", "output_ids": [8, 9] if incremental else [7, 8, 9],
                 "meta_info": {"finish_reason": {"type": "length"}}},
            ]
            state = NS(event=asyncio.Event(), out_list=pending, finished=True, response_sent_to_client_ts=0)
            state.event.set()
            output = [item async for item in manager._wait_one_response(obj, state)]
            self.assertEqual(state.out_list, [])
            return output

        for incremental in (True, False):
            with self.subTest(incremental=incremental):
                output = asyncio.run(read(incremental))
                self.assertEqual(len(output), 1)
                self.assertEqual(output[0]["output_ids"], [7, 8, 9])
                self.assertEqual(output[0]["text"], "abc")
                self.assertEqual(output[0]["meta_info"]["finish_reason"], {"type": "length"})

    def test_multiple_full_groups_and_partial_policy_share_forward_path(self):
        for policy in ("upstream-fill", "ready-only"):
            with self.subTest(policy=policy):
                pool, allocator, worker, target = self.rig([8, 9, 10] * 2, policy=policy)
                full = [self.request(pool, allocator, [8, 9, 10]) for _ in range(3)]
                partial = self.request(pool, allocator, [8])
                ordinary = self.request(pool, allocator, [8, 9, 10], strict=False)
                worker.check_and_verify_deterministic_requests(
                    self.batch([partial, full[0], ordinary, *full[1:]], pool, allocator))
                fill = policy == "upstream-fill"
                self.assertEqual([len(step[0]) for step in target.steps], [6, 6])
                self.assertEqual([r.llm42_verified_tokens for r in full], [4, 4, 4])
                self.assertEqual(partial.llm42_verified_tokens, 1 + int(fill))
                self.assertEqual(ordinary.llm42_num_verification_windows, 0)
                self.assertEqual(worker.stats["verify_total_reqs"], 3 + int(fill))
                self.assertEqual(worker.stats["verify_ready_rows"], 3)
                self.assertEqual(worker.stats["verify_partial_rows"], int(fill))
                self.assertEqual(worker.stats["verify_full_groups"], 1 + int(fill))
                self.assertEqual(worker.stats["verify_padding_tokens"], 2 if fill else 0)
                self.assertEqual(worker.stats["verify_dummy_rows"], 0 if fill else 1)

    def test_worker_replay_correction_and_physical_slots(self):
        cases = (
            ([8, 9, 10], [8, 9, 10], [7, 8, 9, 10], 0, 0),
            ([8, 9, 10], [41, 9, 10], [7, 41], 3, 2),
            ([8, 9, 10], [8, 1, 10], [7, 8, 1], 2, 1),
            ([8, 9, 1], [8, 9, 41], [7, 8, 9, 41], 1, 0),
            ([8, 9, 10, 11, 12], [8, 41, 10], [7, 8, 41], 4, 3),
            ([8, 9, 10, 11, 12], [8, 9, 10], [7, 8, 9, 10, 11, 12], 0, 0),
        )
        for old, verified, new, discarded, released in cases:
            with self.subTest(old=old, prediction=verified):
                pool, allocator, worker, target = self.rig([*verified, 0, 0, 0])
                req = self.request(pool, allocator, old)
                req.check_finished()
                batch = self.batch([req], pool, allocator)
                prior = pool.req_to_token.clone()
                real_slots = prior[req.req_pool_idx, 2:5].long()
                result = worker.check_and_verify_deterministic_requests(batch)
                self.assertEqual(req.output_ids, new)
                self.assertEqual(req.llm42_verified_tokens, len(new) if discarded else 4)
                self.assertEqual(req.llm42_discarded_candidates, discarded)
                self.assertEqual(req.llm42_tokens_rolled_back, released)
                self.assertEqual(req.llm42_num_rollbacks, int(discarded > 0))
                self.assertEqual(result, [(req, released)] if discarded else [])
                self.assertEqual(batch.output_ids.item(), new[-1])
                self.assertEqual(batch.seq_lens.item(), 2 + len(new) - 1)
                self.assertEqual(batch.seq_lens_cpu.item(), batch.seq_lens.item())
                if discarded:
                    self.assertIsNone(req.finished_len)
                    req.check_finished()
                    self.assertEqual(req.finished(), new[-1] == 1)
                self.assertEqual(target.steps[0][0][:3], [7, 8, 9])
                self.assertEqual(allocator.values[real_slots].tolist(), [2] * 3)
                self.assertTrue(torch.equal(prior, pool.req_to_token))
                self.assertEqual(worker.stats["verify_total_tokens"], 3)
                self.assertEqual(worker.stats["verify_dummy_rows"], 1)

    def test_tail_padding_outside_context_and_pool_reuse(self):
        pool, allocator, worker, target = self.rig([1, 111, 222, 4, 5, 6], context=5)
        reserved = set(allocator.live)
        self.assertEqual(len(reserved), 2 * 3 + 2 * (3 - 1))
        for _ in range(3):
            req = self.request(pool, allocator, [1], prompt=(3, 4, 5, 6))
            req.check_finished()
            row = req.req_pool_idx
            original = pool.req_to_token[row].clone()
            worker.check_and_verify_deterministic_requests(self.batch([req], pool, allocator))
            self.assertEqual(req.output_ids, [7, 1])
            self.assertEqual(req.llm42_verified_tokens, 2)
            ids, writes, _ = target.steps[-1]
            self.assertEqual(len(ids), 6)
            self.assertEqual(writes[0], original[4].item())
            self.assertTrue(set(writes[1:]) <= reserved)
            self.assertTrue(torch.equal(original, pool.req_to_token[row]))
            allocator.free(original.long())
            pool.free_slots.append(row)
            self.assertEqual(allocator.live, reserved)
        self.assertEqual(worker.stats["verify_padding_tokens"], 6)
        self.assertEqual(worker.stats["verify_total_tokens"], 3)
        worker.fixed_pool.free(allocator)
        self.assertEqual(allocator.live, set())
        self.assertEqual(sorted(pool.free_slots), list(range(1, 13)))

    def test_failed_pool_allocation_returns_all_ownership(self):
        for rows, slots in ((4, 3), (1, 20), (4, 7)):
            with self.subTest(rows=rows, slots=slots):
                pool, allocator = ReqPool(rows), Allocator(slots)
                with self.assertRaises(RuntimeError):
                    self.engine.LLM42Worker(Target([]), fixed_requests_per_verify=2, window_size=3,
                                             req_to_token_pool=pool, token_to_kv_pool_allocator=allocator)
                self.assertEqual(sorted(pool.free_slots), list(range(1, rows + 1)))
                self.assertEqual(allocator.live, set())

    def test_idle_flush_rebuilds_pool_before_next_request(self):
        pool, allocator, worker, target = self.rig([8, 9, 10, 4, 5, 6])
        expected_slots = len(allocator.live)
        scheduler = scheduler_methods(
            self.srt / "managers/scheduler.py", "Scheduler", ["flush_cache", "_reserve_llm42_pool"],
        )()
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator = pool, allocator
        scheduler.model_worker = worker
        scheduler.server_args = NS(enable_llm42=3, llm42_window_size=3, llm42_verify_batch_size=2)
        scheduler.device = "cpu"
        scheduler._is_no_request = lambda: True
        scheduler.tree_cache = scheduler.grammar_manager = Mock()
        scheduler.reset_metrics = Mock()
        scheduler.draft_worker = None
        previous = worker.fixed_pool
        with patch.object(torch.cuda, "empty_cache"):
            self.assertTrue(scheduler.flush_cache())
        self.assertIsNot(previous, worker.fixed_pool)
        self.assertEqual(scheduler.reserved_kv_slots, expected_slots)
        self.assertEqual(scheduler.reserved_req_pool_slots, 2)
        self.assertEqual(len(allocator.live), expected_slots)
        reserved = set(allocator.live)
        req = self.request(pool, allocator, [8, 9, 10])
        self.assertNotIn(req.req_pool_idx, worker.fixed_pool.dummy_req_pool_indices.tolist())
        self.assertFalse(set(pool.req_to_token[req.req_pool_idx, :req.kv_committed_len].tolist()) & reserved)
        worker.check_and_verify_deterministic_requests(self.batch([req], pool, allocator))
        self.assertEqual(req.llm42_verified_tokens, 4)
        self.assertEqual(len(target.steps), 1)

    def test_opt_in_kv_probe_records_physical_reference_and_next_input(self):
        pool, allocator = ReqPool(), Allocator(64)
        target = Target([8, 41, 10, 0, 0, 0])
        target.tp_rank = 0
        target.model_runner = NS(token_to_kv_pool=NS(
            start_layer=0, layer_num=2,
            get_kv_buffer=lambda layer: (allocator.values + layer, allocator.values + layer + 8),
        ))
        with tempfile.TemporaryDirectory(prefix="infra42-cpu-kv-") as directory:
            worker = self.engine.LLM42Worker(target, fixed_requests_per_verify=2, window_size=3,
                                             req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
                                             audit_kv_dir=directory)
            req = self.request(pool, allocator, [8, 9, 10])
            worker.check_and_verify_deterministic_requests(self.batch([req], pool, allocator))
            record = json.loads((Path(directory) / "kv-rank-0.jsonl").read_text("utf8"))
        self.assertEqual(len(target.steps), 2)
        self.assertEqual(worker.stats["verify_forward_passes"], 1)
        self.assertEqual(record["retained"], 2)
        self.assertTrue(record["slots_match"] and record["retained_kv_match"] and record["reference_ids_match"])
        self.assertTrue(record["next_input_match"])
        self.assertEqual(record["next_input"], 41)
        self.assertEqual(set(record["layers"]), {"0", "1"})
        for layer in record["layers"].values():
            self.assertNotEqual(layer["before"], layer["verified"])
            self.assertEqual(layer["verified"], layer["replayed"])

    def exercise_independent_probe(self, folder, fault, corrupt=None):
        from fixtures.engine.audit import AuditTarget
        from fixtures.engine.cpu import ForwardMode

        prompt, expected = [3, 6], [7, 8, 9, 10, 11, 12, 1]
        pos = {"none": None, "first": 1, "middle": 2, "last": 3, "false-eos": 2, "true-eos": 6}[fault]
        rid = "infra42-audit-" + fault
        plan = Path(folder) / "cases.json"
        plan.write_text(json.dumps({"cases": [dict(rid=rid, fault=fault, prompt_ids=prompt,
                                                    reference_ids=expected, position=pos, eos_ids=[1])]}))
        pool, allocator = ReqPool(context=32), Allocator(128)
        target = AuditTarget(pool, allocator, corrupt)
        worker = self.engine.LLM42Worker(target, fixed_requests_per_verify=2, window_size=3,
                                         req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
                                         audit_plan=plan, audit_kv_dir=folder)
        req = self.request(pool, allocator, [], prompt=prompt)
        req.rid = rid
        req.output_ids.clear()
        req.sampling_params.stop_token_ids = []
        real_slots = pool.req_to_token[req.req_pool_idx, :len(prompt)].long()
        prefill = Batch(reqs=[req], forward_mode=ForwardMode.EXTEND, input_ids=torch.tensor(prompt),
                        req_pool_indices=torch.tensor([req.req_pool_idx]), out_cache_loc=real_slots,
                        seq_lens=torch.tensor([len(prompt)]), extend_prefix_lens=[0])
        result = worker.forward_batch_generation(prefill)
        req.output_ids = result.next_token_ids.tolist()
        processor = self.output_processor(pool, allocator, worker)
        for _ in range(24):
            index = len(prompt) + len(req.output_ids) - 1
            slot = allocator.alloc(1)
            pool.req_to_token[req.req_pool_idx, index] = slot.item()
            req.kv_committed_len += 1
            req.kv_allocated_len += 1
            req.decode_batch_idx += 1
            batch = self.batch([req], pool, allocator)
            batch.seq_lens += 1
            batch.seq_lens_cpu = batch.seq_lens.clone()
            batch.forward_mode, batch.input_ids = ForwardMode.DECODE, batch.output_ids
            batch.out_cache_loc, batch.req_pool_indices = slot, torch.tensor([req.req_pool_idx])
            result = worker.forward_batch_generation(batch)
            batch.output_ids = result.next_token_ids
            processor.process_batch_result_decode(batch, result)
            if req.finished():
                break
        self.assertTrue(req.finished())
        self.assertEqual(req.output_ids, expected)
        self.assertEqual(len(allocator.live), 10)  # two rows of width three plus right-padding pool
        return [json.loads(line) for line in (Path(folder) / "kv-independent-rank-0.jsonl").read_text().splitlines()]

    def test_independent_probe_rebuilds_on_fresh_slots_through_actual_rollback(self):
        for fault in ("none", "first", "middle", "last", "false-eos", "true-eos"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                events = self.exercise_independent_probe(folder, fault)
                self.assertTrue(all(item["passed"] for item in events))
                self.assertEqual(events[-1]["kind"], "finish")
                windows = [item for item in events if item["kind"] == "window"]
                for event in windows:
                    self.assertNotEqual(event["request_row"], event["reference_row"])
                    self.assertTrue(set(event["actual_slots"]).isdisjoint(event["reference_slots"]))
                    self.assertEqual(set(event["layers"]), {"0", "1", "2"})
                self.assertEqual(sum(item["kind"] == "injection" for item in events), int(fault != "none"))
                if fault != "none":
                    release, = [item for item in events if item["kind"] == "release"]
                    self.assertEqual(release["released_slots"], release["observed_slots"])
                    self.assertTrue(release["reusable"])
                    self.assertEqual(release["released_count"], {"first": 2, "middle": 1}.get(fault, 0))
                    self.assertEqual(any(item["kind"] == "next" for item in events), fault != "true-eos")

    def test_independent_probe_rejects_middle_layer_kv_and_next_logits_corruption(self):
        for corrupt, kind in (("middle-layer", "window"), ("next-logits", "next")):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(RuntimeError, "audit failed"):
                    self.exercise_independent_probe(folder, "first", corrupt)
                failure = json.loads((Path(folder) / "kv-independent-rank-0.jsonl").read_text().splitlines()[-1])
                self.assertEqual(failure["kind"], kind)
                self.assertFalse(failure["passed"])
                if kind == "window":
                    self.assertTrue(failure["verified_match"])
                    self.assertFalse(failure["retained_kv_match"])
                else:
                    self.assertEqual(failure["actual_id"], failure["reference_id"])
                    self.assertNotEqual(failure["logits_sha256"], failure["reference_logits_sha256"])

    def output_processor(self, pool, allocator, worker):
        def release(req, tree_cache):
            row = req.req_pool_idx
            allocator.free(pool.req_to_token[row, :req.kv_allocated_len].long())
            pool.free_slots.append(row)
            req.req_pool_idx = None

        processor = scheduler_methods(
            self.srt / "managers/scheduler_output_processor_mixin.py", "SchedulerOutputProcessorMixin",
            ["process_batch_result_decode", "stream_output_generation"],
            BatchTokenIDOutput=NS, FINISH_ABORT=Abort, release_kv_cache=release, time=time,
        )()
        processor.model_worker = worker
        processor.token_to_kv_pool_allocator = allocator
        processor.model_config = NS(is_multimodal_gen=False)
        processor.server_args = NS(enable_llm42=3, enable_request_time_stats_logging=False,
                                   disaggregation_decode_enable_offload_kvcache=False)
        processor.enable_overlap = processor.enable_metrics = processor.current_scheduler_metrics_enabled = False
        processor.num_generated_tokens = processor.forward_ct_decode = processor.attn_tp_rank = 0
        processor._mamba_prefix_cache_update = processor.maybe_collect_routed_experts = Mock()
        processor.maybe_collect_customized_info = processor._get_cached_tokens_details = Mock(return_value=None)
        processor.get_load = Mock(return_value=0)
        processor.spec_algorithm = NS(is_none=lambda: True)
        processor.tree_cache = None
        processor.stream_interval = 1
        processor.send_to_detokenizer = Mock()
        processor.stream_output = processor.stream_output_generation
        return processor

    def test_scheduler_commit_stream_release_and_cancel(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                pool, allocator, worker, target = self.rig([8, 1, 9, 32, 32, 32])
                reserved = set(allocator.live)
                processor = self.output_processor(pool, allocator, worker)
                req = self.request(pool, allocator, [8, 9, 10])
                batch = self.batch([req], pool, allocator)
                last = req.output_ids.pop()  # Scheduler appends the fast-path result itself.
                processor.stream_output_generation([req], False)
                first = processor.send_to_detokenizer.send_output.call_args.args[0]
                self.assertEqual(first.output_ids, [[7]])
                self.assertEqual(first.decode_ids, [[3, 5, 7]])
                self.assertEqual(first.finished_reasons, [None])
                if cancel:
                    req.to_finish = Abort(type="abort")
                result = NS(next_token_ids=torch.tensor([last]), logits_output=None, copy_done=None,
                            can_run_cuda_graph=False)
                processor.process_batch_result_decode(batch, result)
                terminal = processor.send_to_detokenizer.send_output.call_args.args[0]
                expected = [] if cancel else [8, 1]
                self.assertEqual(terminal.output_ids, [expected])
                self.assertEqual(terminal.decode_ids, [expected])
                self.assertEqual(terminal.completion_tokens, [1 + len(expected)])
                self.assertEqual(terminal.finished_reasons, [{"type": "abort"}] if cancel else [{"matched": 1}])
                self.assertEqual(req.send_token_offset, req.llm42_verified_tokens)
                self.assertEqual(len(target.steps), int(not cancel))
                self.assertEqual(allocator.live, reserved)
                self.assertEqual(batch.output_ids.item(), last if cancel else 1)
                if not cancel:
                    self.assertEqual(req.kv_allocated_len, 4)
                    self.assertEqual(req.kv_committed_len, 4)
                    self.assertEqual(req.decode_batch_idx, 2)
                processor.stream_output_generation([req], False)
                self.assertEqual(processor.send_to_detokenizer.send_output.call_args.args[0].rids, [])

    def test_one_token_budget_sends_once(self):
        pool, allocator, worker, target = self.rig()
        req = self.request(pool, allocator, [], budget=1)
        req.check_finished()
        processor = self.output_processor(pool, allocator, worker)
        processor.stream_output_generation([req], False)
        event = processor.send_to_detokenizer.send_output.call_args.args[0]
        self.assertEqual(event.output_ids, [[7]])
        self.assertEqual(event.finished_reasons, [{"length": 1}])
        self.assertEqual(target.steps, [])
        processor.stream_output_generation([req], False)
        self.assertEqual(processor.send_to_detokenizer.send_output.call_args.args[0].rids, [])

    def test_corrected_eos_stream_continues_from_replacement(self):
        pool, allocator, worker, target = self.rig([8, 9, 41, 32, 32, 32])
        processor = self.output_processor(pool, allocator, worker)
        req = self.request(pool, allocator, [8, 9, 1])
        batch = self.batch([req], pool, allocator)
        req.output_ids.pop()
        before = set(allocator.live)
        processor.stream_output_generation([req], False)
        result = NS(next_token_ids=torch.tensor([1]), logits_output=None, copy_done=None, can_run_cuda_graph=False)
        processor.process_batch_result_decode(batch, result)
        chunk = processor.send_to_detokenizer.send_output.call_args.args[0]
        self.assertEqual(chunk.output_ids, [[8, 9, 41]])
        self.assertEqual(chunk.finished_reasons, [None])
        self.assertIsNone(req.finished_len)
        self.assertEqual(batch.output_ids.item(), 41)
        self.assertEqual(allocator.live, before)
        self.assertEqual((req.llm42_num_rollbacks, req.llm42_corrected_tokens, req.llm42_tokens_rolled_back),
                         (1, 1, 0))

        # One more decode allocation supplies the prediction from the corrected anchor.
        pos = req.kv_allocated_len
        pool.req_to_token[req.req_pool_idx, pos] = allocator.alloc(1).item()
        req.kv_allocated_len += 1
        req.kv_committed_len += 1
        req.decode_batch_idx += 1
        batch.output_ids = torch.tensor([1])
        batch.seq_lens += 1
        batch.seq_lens_cpu += 1
        target.predictions = [1, 32, 32, 32, 32, 32]
        processor.process_batch_result_decode(batch, result)
        self.assertEqual(target.steps[-1][0][0], 41)
        chunks = [call.args[0] for call in processor.send_to_detokenizer.send_output.call_args_list]
        self.assertEqual([c.output_ids for c in chunks], [[[7]], [[8, 9, 41]], [[1]]])
        self.assertEqual(chunks[-1].finished_reasons, [{"matched": 1}])
        self.assertEqual(req.send_token_offset, 5)

    def test_kv_pressure_releases_last_row_and_reports_resource_error(self):
        pool, allocator, worker, _ = self.rig()
        reserved = set(allocator.live)
        req = self.request(pool, allocator, [8, 9])
        req.send_token_offset = 1

        def release(item, tree, is_insert):
            self.assertFalse(is_insert)
            allocator.free(pool.req_to_token[item.req_pool_idx, :item.kv_committed_len].long())
            pool.free_slots.append(item.req_pool_idx)
            item.req_pool_idx = None

        batch = scheduler_methods(
            self.srt / "managers/schedule_batch.py", "ScheduleBatch",
            ["retract_decode", "release_req", "filter_batch", "batch_size", "is_empty"],
            Req=self.Req, release_kv_cache=release, evict_from_tree_cache=Mock(),
            envs=NS(SGLANG_RETRACT_DECODE_STEPS=Mock(get=lambda: 1)),
        )()
        batch.reqs = [req]
        batch.maybe_wait_verify_done = Mock()
        batch.check_decode_mem = Mock(return_value=False)
        batch.tree_cache = None
        scheduler = scheduler_methods(
            self.srt / "managers/scheduler.py", "Scheduler", ["update_running_batch", "_add_request_to_queue"],
            HTTPStatus=HTTPStatus, AbortReq=NS,
            FINISH_ABORT=lambda message, status, kind: Finish(message=message, status_code=status, err_type=kind),
        )()
        scheduler.server_args = NS(enable_llm42=3, disaggregation_mode="null", speculative_algorithm=None)
        scheduler.send_to_tokenizer = Mock()
        scheduler.new_token_ratio = 1
        scheduler.enable_metrics = False
        scheduler.waiting_queue = []
        scheduler.token_to_kv_pool_allocator = NS(available_size=lambda: len(allocator.available))
        self.assertTrue(scheduler.update_running_batch(batch).is_empty())
        self.assertEqual(scheduler.waiting_queue, [])
        self.assertEqual(req.send_token_offset, 1)
        self.assertTrue(req.is_retracted)
        self.assertEqual(allocator.live, reserved)
        self.assertEqual(scheduler.send_to_tokenizer.send_output.call_count, 1)
        failure, owner = scheduler.send_to_tokenizer.send_output.call_args.args
        self.assertIs(owner, req)
        self.assertEqual((failure.rid, failure.finished_reason["status_code"]), (req.rid, 503))

    def test_isolated_prefill_uses_scheduler_queue(self):
        class Adder:
            def __init__(self, *args, **kwargs):
                self.can_run_list, self.preempt_list = [], []
                self.new_chunked_req = None
                self.log_input_tokens = self.log_hit_tokens = self.new_token_ratio = 0

            def add_one_req(self, req, **kwargs):
                self.can_run_list.append(req)
                return "continue"

        method = scheduler_methods(
            self.srt / "managers/scheduler.py", "Scheduler", ["_get_new_batch_prefill_raw"],
            AddReqResult=NS(CONTINUE="continue"), PrefillAdder=Adder, DisaggregationMode=NS(PREFILL="prefill"),
            ScheduleBatch=NS(init_new=lambda requests, *args, **kwargs: NS(reqs=requests, prepare_for_extend=Mock())),
            PrefillStats=NS, TEST_RETRACT=False, time=time,
        )._get_new_batch_prefill_raw
        pool, allocator, _, _ = self.rig()
        reqs = [self.request(pool, allocator, [], strict=strict) for strict in (False, True, False)]
        for req in reqs:
            req.init_next_round_input = Mock()
        scheduler = Mock(
            waiting_queue=reqs.copy(), running_batch=NS(batch_is_full=False, reqs=[]), chunked_req=None,
            try_preemption=False, enable_hierarchical_cache=False, enable_hicache_storage=False,
            is_mixed_chunk=False, enable_lora=False, enable_metrics=False, disaggregation_mode="null",
        )
        scheduler.server_args = NS(enable_llm42=3, prefill_max_requests=16)
        scheduler.get_num_allocatable_reqs.return_value = 16
        scheduler.grammar_manager.has_waiting_grammars.return_value = False
        self.assertEqual(method(scheduler, None).reqs, [reqs[0], reqs[2]])
        self.assertEqual(method(scheduler, None).reqs, [reqs[1]])
        self.assertEqual(scheduler.waiting_queue, [])
