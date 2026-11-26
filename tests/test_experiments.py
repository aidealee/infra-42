import argparse
import asyncio
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixdet import client, experiments
from mixdet import qwen_experiments as qwen
from mixdet.metrics import check_responses, compare, summarize
from mixdet.trace import encoded, read_json, schedule


def event(ids, count, finish=None, rid="probe", text=""):
    return {
        "output_ids": ids,
        "text": text,
        "meta_info": {"id": rid, "completion_tokens": count, "finish_reason": finish},
    }


class Content:
    def __init__(self, lines):
        self.lines = lines

    def __aiter__(self):
        async def iterate():
            for line in self.lines:
                if isinstance(line, Exception):
                    raise line
                yield line

        return iterate()

    async def read(self, _limit):
        return b"fixture error"


class Response:
    def __init__(self, lines=(), status=200):
        self.content, self.status = Content(lines), status


class ProtocolTests(unittest.TestCase):
    def test_sse_native_blocks_delta_and_cumulative(self):
        reason = {"type": "length", "length": 3}
        for delta, payload in [(True, [2, 3]), (False, [1, 2, 3])]:
            records = [event([], 0), event([1], 1, text="a"), event(payload, 3, reason, text="abc")]
            response = Response([b"data: " + encoded(record) for record in records] + [b"data: [DONE]"])
            result = client.Output("probe", delta)
            asyncio.run(client.read_response(response, result, True, iter([0.1, 0.2, 0.7]).__next__))
            self.assertEqual(result.finish()["ids"], [1, 2, 3])
            self.assertEqual(result.chunks, [[0.2, 1], [0.7, 2]])
            with self.assertRaises(ValueError):
                result.feed(records[-1], 0.8)

    def test_missing_ids_changed_prefix_unknown_id_terminal_and_http(self):
        final = event([1], 1, {"type": "stop"})
        invalid = [
            dict(meta_info=final["meta_info"]),
            event([1], 0),
            event([], 0, rid="wrong"),
            event([], 0, text="uncommitted"),
            event([1], 1, {"type": "abort"}),
        ]
        for record in invalid:
            with self.subTest(record=record), self.assertRaises(ValueError):
                client.Output("probe").feed(record, 0)
        result = client.Output("probe", False)
        result.feed(event([1, 2], 2), 0)
        with self.assertRaises(ValueError):
            result.feed(event([1, 3], 2), 1)
        with self.assertRaises(ValueError):
            result.finish()
        for response, error in [
            (Response([b"data: " + encoded(final)]), ValueError),
            (Response(status=503), RuntimeError),
            (Response([TimeoutError("fixture timeout")]), TimeoutError),
        ]:
            with self.assertRaises(error):
                asyncio.run(client.read_response(response, client.Output("probe"), True, lambda: 0))

    def test_exact_comparison_in_both_length_directions(self):
        rec = {"id": "probe", "status": "ok", "ids": [1, 2], "finish": {"type": "stop"}}
        for actual in ([1], [1, 2, 3], [2, 2]):
            self.assertTrue(compare([rec], [{**rec, "ids": actual}])["errors"])
        self.assertTrue(compare([rec], [{**rec, "finish": {"type": "length"}}])["errors"])
        self.assertTrue(compare([rec], [])["errors"])
        with self.assertRaises(ValueError):
            compare([rec], [rec, rec])
        with self.assertRaises(ValueError):
            check_responses([], [rec])

    def test_frozen_arrivals_and_nested_labels(self):
        rows = [{"id": f"r{i}", "budget": 8} for i in range(40)]
        a, b = [schedule(rows, 42, p, 3.0, natural=True) for p in (0.1, 0.5)]
        self.assertTrue({x["id"] for x in a if x["det"]} <= {x["id"] for x in b if x["det"]})
        self.assertEqual([x["arrival_s"] for x in a], [x["arrival_s"] for x in b])
        self.assertEqual(a, schedule(rows, 42, 0.1, 3.0, natural=True))
        self.assertEqual(sum(x["det"] for x in a), 4)
        self.assertFalse(any(x["ignore_eos"] for x in b))


def fixture_replay(_url, rows, specs, *, save=None, **options):
    events = []
    for s in specs:
        row = next(r for r in rows if r["id"] == s["id"])
        ids = [10] * s["budget"]
        r = {
            "id": s["id"],
            "status": "ok",
            "ids": ids,
            "det": s["det"],
            "budget": s["budget"],
            "input_tokens": len(row["input_ids"]),
            "finish": {"type": "length", "length": len(ids)},
            "chunks": [[0.25, 1], [1.0, len(ids) - 1]],
            "sent_s": 0.1,
            "end_s": 1.1,
            "target_s": 0.0,
            "meta": {
                "llm42_num_verification_windows": 1 if s["det"] else 0,
                "llm42_num_rollbacks": 0,
                "llm42_corrected_tokens": 0,
                "llm42_discarded_candidates": 0,
                "llm42_tokens_rolled_back": 0,
                "llm42_decode_tokens": len(ids) - 1,
            },
        }
        events.append(r)
        if save:
            save.write(encoded(r))
    return events


class MeasurementTests(unittest.TestCase):
    def test_online_queue_samples_survive_a_timed_out_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = {"t": 1.25, "running": 8, "waiting": 2}
            with (
                patch.object(qwen, "read_load", return_value=snapshot),
                patch.object(experiments, "measure", side_effect=ValueError("one request timed out")),
            ):
                with self.assertRaisesRegex(ValueError, "timed out"):
                    qwen.monitored("fixture", [], [], root, online=True)
            self.assertEqual(read_json(root / "loads.json"), [snapshot])
            self.assertEqual(read_json(root / "monitor-status.json")["samples"], 1)

    def test_qwen_resume_and_report_reject_swapped_launch_evidence(self):
        from types import SimpleNamespace
        from mixdet.profiles import QWEN_MODEL, write_json

        rows = [{"id": "r", "input_ids": [99], "budget": 3}]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(model=QWEN_MODEL, suite="qwen-main", runs=root, seed=42, resume=None)
            planned = [
                c
                for c in qwen.cells("qwen-main", 1, [1.0])
                if c["mode"] in ("fast", "global") and c["dataset"] == "mixed" and c["ratio"] == 0.0
            ]
            meta = {"sha256": {"mixed": "fixture"}}
            env = dict(model=QWEN_MODEL, suite=args.suite, trace=meta)

            @contextlib.contextmanager
            def server(args, mode, boot, *rest, **kwargs):
                self.assertEqual(kwargs["admission"], 8)
                write_json(boot / "server-launch.json", {"mode": mode, "fixture": True})
                write_json(boot / "server-capacity.json", {"fixture": True})
                yield "fixture"

            with (
                patch.object(experiments, "service", side_effect=server) as service,
                patch.object(client, "replay", side_effect=fixture_replay),
                patch.object(qwen, "read_load", return_value={"t": 1.0, "running": 1, "waiting": 0}),
            ):
                experiments.run_bench(args, {"mixed": rows}, meta, env, planned)
                directory = next(root.glob("qwen-main-*"))
                args.resume = str(directory)
                experiments.run_bench(args, {"mixed": rows}, meta, env, planned)
                self.assertEqual(service.call_count, 2)
                experiments.report_command(args)
                rebuilt = read_json(root / "report.json")[0]
                self.assertEqual([c["pairs"]["global"]["ratio"] for c in rebuilt["cells"]], [1.0, 1.0])
                self.assertEqual(rebuilt["cells"][0]["metrics"]["server_load"]["max_active"], 1)
                p = next(directory.rglob("server-capacity.json"))
                write_json(p, {"fixture": "changed"})
                with self.assertRaises(RuntimeError):
                    experiments.report_command(args)
                experiments.run_bench(args, {"mixed": rows}, meta, env, planned)
                self.assertEqual(service.call_count, 3)

    def test_latest_config_specific_gate_respects_failed_rerun(self):
        from types import SimpleNamespace
        from mixdet.profiles import write_json

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(qwen, "gate_identity", return_value="env"),
        ):
            root = Path(temp)
            args = SimpleNamespace(runs=root)
            config = ("global", 32, 8, 8)
            key = qwen.config_key(*config)
            plan = dict(kind="qwen-correctness", gate_identity="env", configs=[key])
            passed = dict(
                status="ok",
                gate_identity="env",
                config=key,
                summary={"observed_variation": True, "restarts": 3},
            )
            write_json(root / "a" / "plan.json", plan)
            write_json(root / "a" / key / "gate.json", passed)
            self.assertTrue(qwen.require_gates(args, [config], ("correctness",)))
            write_json(root / "b" / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                qwen.require_gates(args, [config], ("correctness",))
            write_json(root / "b" / key / "gate.json", {**passed, "status": "failed"})
            with self.assertRaisesRegex(ValueError, "failed"):
                qwen.require_gates(args, [config], ("correctness",))

    def test_qwen_matrix_and_closed_loop_group_capacity(self):
        main = list(qwen.cells("qwen-main", 3, [1.0, 2.0, 3.0]))
        self.assertEqual(len(main), 315)
        self.assertEqual(len({experiments.cell_id(c) for c in main}), len(main))
        self.assertEqual({c["admission"] for c in main}, {8})
        self.assertEqual({c["dataset"] for c in main if c["qps"]}, {"mixed"})
        trials = list(qwen.cells("qwen-grouping", 1, []))
        self.assertEqual(len(trials), 20)
        self.assertEqual(
            {(c["w"], c["g"], c["pattern"]) for c in trials if c["admission"] == 16},
            {(w, g, s) for w, g in ((32, 16), (64, 8)) for s in ("aligned", "staggered")},
        )
        cli = argparse.ArgumentParser()
        experiments.register_experiments(cli.add_subparsers())
        args = cli.parse_args(
            ["bench", "--model", "qwen3-235b-thinking-2507", "--suite", "main", "--dry-run"]
        )
        with self.assertRaisesRegex(ValueError, "suite"):
            args.func(args)

    def test_qwen_rejects_wrong_pair_and_preserves_shape_free_baseline(self):
        row = dict(
            comparison_identity="sha",
            repeat=1,
            dataset="sharegpt",
            ratio=0.1,
            qps=None,
            admission=8,
            pattern="closed",
            trace_sha256="trace",
            metrics={"output_tok_s": 6},
            status="ok",
            run="grouping",
            mode="ready-only",
            w=64,
            g=8,
        )
        ref = {**row, "run": "main", "mode": "global", "w": 32, "metrics": {"output_tok_s": 3}}
        references = {(qwen.pair_key(ref), "global"): [ref]}
        self.assertEqual(qwen.paired_ratio(row, references, "global")["ratio"], 2)
        for key, value in (
            ("repeat", 2),
            ("trace_sha256", "other"),
            ("admission", 16),
            ("comparison_identity", "other"),
        ):
            self.assertEqual(
                qwen.paired_ratio({**row, key: value}, references, "global")["status"], "unmatched"
            )
        references[(qwen.pair_key(ref), "global")].append({**ref, "run": "duplicate"})
        self.assertEqual(qwen.paired_ratio(row, references, "global")["status"], "ambiguous")

    def test_qwen_audit_missing_rank_or_independent_page(self):
        case = {"rid": "test", "fault": "none", "reference_ids": [5, 7]}
        native = [{"id": "test", "finish": {"type": "length"}}]
        digest = "a" * 64
        window = dict(
            kind="window",
            cursor=1,
            retained=1,
            request_row=2,
            reference_row=3,
            actual_slots=[10],
            reference_slots=[11],
            actual_ids=[7],
            reference_ids=[7],
            corrected=False,
            logits_sha256=digest,
            reference_logits_sha256=digest,
            layers={"0": {"k": [digest, digest], "v": [digest, digest]}},
        )
        records = [
            dict(kind="isolation"),
            dict(kind="prefill"),
            window,
            dict(kind="finish", output_ids=[5, 7], finish_reason={"type": "length"}),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def save(rank):
                p = root / f"kv-independent-rank-{rank}.jsonl"
                p.write_bytes(
                    b"".join(
                        encoded(dict(rank=rank, rid="test", fault="none", passed=True, **r))
                        for r in records
                    )
                )

            for rank in range(7):
                save(rank)
            with self.assertRaises(FileNotFoundError):
                qwen.validate_audit(root, [case], native, 1)
            save(7)
            self.assertEqual(qwen.validate_audit(root, [case], native, 1), {"test": 1})
            window["reference_slots"] = [10]
            save(2)
            with self.assertRaisesRegex(ValueError, "KV reference"):
                qwen.validate_audit(root, [case], native, 1)

    def test_missing_terminal_and_clamped_budget_and_disjoint_pilot(self):
        s = dict(id="probe", budget=3, ignore_eos=True)
        with self.assertRaisesRegex(ValueError, "budget"):
            check_responses([dict(id="probe", status="ok", ids=[5, 7], finish={"type": "length"})], [s])
        stats = {"actual_submission_qps": 10, "request_s": 9.9}
        loads = [{"t": i, "waiting": 0} for i in range(40)]
        self.assertTrue(qwen.sustainable(stats, loads, 10))
        self.assertFalse(qwen.sustainable(stats, [{**l, "waiting": l["t"]} for l in loads], 10))
        self.assertFalse(qwen.sustainable({**stats, "actual_submission_qps": 8}, loads, 10))

    def test_four_rank_kv_audit(self):
        with tempfile.TemporaryDirectory(prefix="mixdet-fixture-") as temp:
            root = Path(temp)
            layers = {
                layer: {
                    phase: {"k": "0" * 64, "v": "1" * 64} for phase in ("before", "verified", "replayed")
                }
                for layer in ("0", "31")
            }
            for rank in range(4):
                rec = {
                    "rank": rank,
                    "rid": "probe",
                    "retained": 3,
                    "write_slots": [1, 2, 3],
                    "physical_slots_before": [1, 2, 3],
                    "physical_slots_after": [1, 2, 3],
                    "layers": layers,
                    "slots_match": True,
                    "retained_kv_match": True,
                    "reference_ids_match": True,
                    "next_input_match": True,
                    "next_input": 9,
                    "expected_next_input": 9,
                }
                (root / f"kv-rank-{rank}.jsonl").write_bytes(
                    b"".join(encoded({**rec, "window": w}) for w in (1, 2))
                )
            self.assertEqual(experiments.audit_ranks(root, "probe", 2), {rank: 2 for rank in range(4)})
            layers["0"]["replayed"]["k"] = "f" * 64
            (root / "kv-rank-3.jsonl").write_bytes(encoded({**rec, "window": 1}))
            with self.assertRaises(ValueError):
                experiments.audit_ranks(root, "probe", 2)

    def test_failed_and_zero_traffic_counters(self):
        rows = [{"id": "r0", "input_ids": [2, 3], "budget": 4}]
        specs = schedule(rows, 42, 0)
        records = fixture_replay(None, rows, specs)
        counters = {
            "verify_forward_passes": 0,
            "verify_total_tokens": 0,
            "verify_padding_tokens": 0,
            "verify_dummy_rows": 0,
        }
        result = summarize(records, specs, "ready-only", counters, 8, 64)
        self.assertEqual(result["output_tok_s"], 4)
        self.assertEqual(result["latency"]["all"]["ttft_s"]["p50"], 0.15)
        self.assertIsNone(result["real_position_fraction"])
        with self.assertRaises(ValueError):
            summarize(records, specs, "ready-only", {**counters, "verify_forward_passes": 1}, 8, 64)
        records[0]["meta"].pop("llm42_corrected_tokens")
        with self.assertRaises(ValueError):
            summarize(records, specs, "ready-only", counters, 8, 64)
        # A short final correction has zero net rewind; mismatch still counts.
        specs = schedule(rows, 42, 1)
        records = fixture_replay(None, rows, specs)
        records[0]["meta"].update(
            llm42_num_rollbacks=1, llm42_corrected_tokens=1, llm42_discarded_candidates=1
        )
        counters.update(
            verify_forward_passes=1, verify_total_tokens=3, verify_padding_tokens=61, verify_dummy_rows=7
        )
        result = summarize(records, specs, "ready-only", counters, 8, 64)
        self.assertEqual(result["rollback"]["mismatch_fraction"], 1)
        self.assertEqual(result["rollback"]["net_per_committed"], 0)
        self.assertEqual(result["real_position_fraction"], 3 / 512)

    def test_report_replay_and_resume_with_fixture(self):
        parser = argparse.ArgumentParser()
        experiments.register_experiments(parser.add_subparsers())
        with tempfile.TemporaryDirectory(prefix="mixdet-fixture-") as temp:
            root = Path(temp)
            args = parser.parse_args(
                [
                    "bench",
                    "--model",
                    "llama31-8b",
                    "--suite",
                    "main",
                    "--runs",
                    str(root),
                    "--repeats",
                    "1",
                ]
            )
            rows = [{"id": "r", "input_ids": [2], "budget": 3}]
            cell = {
                "dataset": "synthetic",
                "mode": "fast",
                "repeat": 1,
                "ratio": 0.0,
                "qps": None,
                "g": 8,
                "w": 64,
            }
            meta = {"sha256": {"synthetic": "fixture"}}
            with contextlib.ExitStack() as stack:
                for symbol, retval in [
                    ("open_trace", (root, meta)),
                    ("corpus", rows),
                    ("identity", {"model": args.model}),
                    ("cells", [cell]),
                ]:
                    stack.enter_context(patch.object(experiments, symbol, return_value=retval))
                run = stack.enter_context(
                    patch.object(
                        experiments, "service", side_effect=lambda *a: contextlib.nullcontext("fixture")
                    )
                )
                stack.enter_context(patch.object(client, "replay", side_effect=fixture_replay))
                args.func(args)
                args.resume = str(next(root.glob("main-*")))
                args.func(args)
                self.assertEqual(run.call_count, 1)
                report = parser.parse_args(["report", "--runs", str(root)])
                report.func(report)
                rebuilt = read_json(root / "report.json")
                self.assertEqual(rebuilt[0]["aggregates"][0]["median_output_tok_s"], 3.0)
                raw = next(Path(args.resume).rglob("events.jsonl"))
                raw.write_text("{}", encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    report.func(report)
                self.assertEqual(read_json(root / "report.json")[0]["cells"][0]["status"], "failed")
                args.func(args)
                self.assertEqual(run.call_count, 2)
