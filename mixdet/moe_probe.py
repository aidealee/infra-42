"""Compare Qwen's actual Top-8 routing and reduction at a common causal position."""
import argparse
from pathlib import Path

from .client import replay
from .metrics import check_responses
from .profiles import MODES, QWEN_MODEL, write_json
from .trace import schedule


def marker_ids(length):
    return list(range(910, 910 + length))


def find_prefill_marker(ids, lengths):
    offset = 0
    for row, length in enumerate(lengths):
        if length in (31, 32, 33) and ids[offset:offset + length].tolist() == marker_ids(length):
            return f"prefill-{length}", offset + 30, row, length
        offset += length
    return None


def compare_rank(reference, observed):
    if (reference["rank"], reference["position"], reference["token"]) != (
            observed["rank"], observed["position"], observed["token"]):
        raise ValueError("MoE observations describe different logical tokens")
    for layer in range(94):
        a, b = (entry["layers"][str(layer)] for entry in (reference, observed))
        for field in ("input", "gate", "top8", "weights", "local_experts", "post_tp"):
            if a[field] != b[field]:
                return {"layer": layer, "field": field, "reference": a[field], "observed": b[field],
                        "margin_8_9": [a["margin_8_9"], b["margin_8_9"]]}
    for field in ("final_hidden", "one_row_logit_shard", "native_logits"):
        if reference.get(field) != observed.get(field):
            return {"field": field}
    return None


def read_run(directory, dvr, w, g, cohort="solo"):
    import json
    expected = {f"prefill-{n}" for n in (31, 32, 33)}
    if dvr:
        expected.add("verify")
    ranks = {}
    for rank in range(8):
        with (directory / f"moe-rank-{rank}.jsonl").open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        by_phase = {r["phase"]: r for r in records}
        if len(by_phase) != len(records) or set(by_phase) != expected:
            raise ValueError(f"Missing or duplicate real model forward on rank {rank}: {list(by_phase)}")
        for name, r in by_phase.items():
            combine = "moe_sum_reduce_torch_compile" if r["tokens"] <= 32 else "moe_sum_reduce"
            if (r["rank"] != rank or set(r["layers"]) != {str(i) for i in range(94)}
                    or set(r["kernel"]) != {"gemm", "combine"}
                    or any(len(set(layer["top8"])) != 8 or len(layer["weights"]) != 8
                           or not layer.get("gemm", {}).get("up") or layer.get("combine") != combine
                           for layer in r["layers"].values())):
                raise ValueError(f"Incomplete native MoE observations on rank {rank}/{name}")
            if name == "verify":
                if r["width"] != w or r["tokens"] != w * g:
                    raise ValueError("Verifier geometry differs from the requested fixed shape")
                if not r.get("native_logits") or len(r.get("prefix_lengths", [])) != g:
                    raise ValueError("Missing native verifier logits or row composition")
            else:
                length = int(name.split("-")[1])
                isolated = cohort == "solo" or length != 31
                if (r["width"] != length or (r["position"], r["token"]) != (30, marker_ids(31)[-1])
                        or r["tokens"] < length or (isolated and (r["tokens"] != length or r["row"] != 0))):
                    raise ValueError(f"Wrong marker or prefill geometry on rank {rank}/{name}")
        ranks[rank] = by_phase
    return ranks


def run(args):
    from .engine import running_server
    from .experiments import run_id
    dvr = args.mode not in ("fast", "global")
    root = Path(args.runs) / run_id("moe")
    observations = []
    for label in (["solo", "mixed"] if dvr else ["solo"]):
        directory = (root / label).resolve()
        directory.mkdir(parents=True)
        traces = directory / "operators"
        first_generated = None
        with running_server(QWEN_MODEL, args.mode, "h100-tp8", directory,
                            moe_probe_dir=traces, window_size=args.window_size,
                            group_size=args.group_size, cumulative=True) as url:
            for length in (31, 32, 33):
                rows = [dict(id=f"qwen-marker-{length}", input_ids=marker_ids(length),
                             budget=args.window_size * 2 + 1 if length == 31 and dvr else 1)]
                if label == "mixed" and length == 31:
                    rows += [dict(id=f"peer-{i}", input_ids=[1700 + i] * 128,
                                  budget=args.window_size * 2 + 1) for i in range(7)]
                specs = schedule(rows, 42, 1.0)
                with (directory / f"responses-{length}.jsonl").open("xb") as f:
                    results = replay(url, rows, specs, concurrency=8, save=f)
                    check_responses(results, specs)
                    if length == 31:
                        first_generated = next(r["ids"][0] for r in results if r["id"] == rows[0]["id"])
                write_json(directory / f"inputs-{length}.json", {"rows": rows, "schedule": specs})
        ranks = read_run(traces, dvr, args.window_size, args.group_size, label)
        if dvr:
            for rank, phases in ranks.items():
                first = phases["verify"]
                if (first["position"] != 31 or first["prefix_lengths"][first["row"]] != 31
                        or first["token"] != first_generated):
                    raise ValueError(f"Rank {rank}: first verifier row differs from the native marker request")
        observations.append(ranks)
    report = {}
    for rank, solo in observations[0].items():
        diffs = {name: compare_rank(solo["prefill-31"], solo[name]) for name in ("prefill-32", "prefill-33")}
        if dvr:
            a, b = solo["verify"], observations[1][rank]["verify"]
            changed = (a["prefix_lengths"], a["row"]) != (b["prefix_lengths"], b["row"])
            difference = (compare_rank(a, b) if a["token"] == b["token"]
                          else {"field": "first_generated_token", "reference": a["token"], "observed": b["token"]})
            diffs["verify-solo-mixed"] = {
                "first_difference": difference,
                "observed_rows": [a["row"], b["row"]],
                "observed_prefix_lengths": [a["prefix_lengths"], b["prefix_lengths"]],
                "changed_companions_or_row": changed,
                "coverage": "different composition observed" if changed else "inconclusive: identical composition",
            }
        report[rank] = diffs
    write_json(root / "comparisons.json", report)
    print(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="global")
    parser.add_argument("--window-size", type=int, choices=(32, 64), default=32)
    parser.add_argument("--group-size", type=int, choices=(8, 16), default=8)
    parser.add_argument("--runs", default="runs/gpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"{QWEN_MODEL} {args.mode} TP8; causal position 30; prefill M=31,32,33; "
              f"DVR verify M={args.window_size * args.group_size} in DVR modes")
    else:
        run(args)


if __name__ == "__main__":
    main()
