import argparse
import asyncio
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixdet import client, experiments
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
    def test_four_rank_kv_audit(self):
        with tempfile.TemporaryDirectory(prefix="mixdet-fixture-") as temp:
            root = Path(temp)
            layers = {
                layer: {
                    phase: {"k": "0" * 64, "v": "1" * 64} for phase in ("before", "verified", "replayed")
                } for layer in ("0", "31")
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
