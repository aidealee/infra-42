"""Generate matched experiment cells, run native services, and persist raw measurements."""

import itertools
import json
import random
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from . import client
from .metrics import check_responses, compare, server_load, summarize
from .profiles import MODES, MODELS, QWEN_MODEL, ROOT, load_profile, write_json
from .trace import (
    SIZES,
    corpus,
    file_hash,
    fingerprint,
    load_tokenizer,
    normal_ids,
    open_trace,
    read_json,
    schedule,
    trace_command,
    trace_path,
)


def run_id(prefix):
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"


def hardware(args):
    path = ROOT / ".cache" / "gpu" / f"{args.profile}-{args.model}.json"
    if not path.exists():
        raise ValueError(f"Run gpu-prepare first; missing {path}")
    return read_json(path)


def identity(args):
    return {
        "environment": hardware(args),
        "model_profile": load_profile(args.model, args.profile),
        "runner": {p.name: file_hash(p) for p in sorted((ROOT / "mixdet").glob("*.py"))},
        "seed": args.seed,
        "model": args.model,
        "hardware_profile": args.profile,
    }


def service(args, mode, directory, w=64, g=8, profiling=False, audit=False, **extra):
    from .engine import running_server

    directory.mkdir(parents=True, exist_ok=True)
    options = {"audit_kv": True} if audit else {}
    return running_server(
        args.model,
        mode,
        args.profile,
        directory,
        window_size=w,
        group_size=g,
        profile_verification=profiling,
        cumulative=True,
        **options,
        **extra,
    )


def measure(base, rows, specs, directory, *, online=False, concurrency=64, stream=True):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "events.jsonl").open("xb") as f:
        results = client.replay(
            base, rows, specs, online=online, concurrency=concurrency, stream=stream, save=f
        )
    check_responses(results, specs)
    return results


def warmup(base, rows, context_limit=None):
    samples = [
        {
            **row,
            "id": "warm-" + row["id"],
            "budget": min(67, context_limit - len(row["input_ids"])) if context_limit else 67,
        }
        for row in rows[:4]
    ]
    specs = schedule(samples, 42, 0.5)
    check_responses(client.replay(base, samples, specs), specs)


def calibrate(args, rows, ident):
    """Estimate capacity, then qualify an offered rate in a separate open-loop run."""
    key = fingerprint(ident)
    root = Path(args.runs) / "calibrations" / key
    saved = root / "rates.json"
    if saved.exists():
        record = read_json(saved)
        if record["key"] != key or len(record["qps"]) != 3:
            raise ValueError("invalid saved calibration")
        return record["qps"]
    attempt = root / run_id("pilot")
    pilot = rows[: min(256, len(rows))]
    with service(args, "fast", attempt / "server") as base:
        warmup(base, pilot)
        burst = schedule(pilot, args.seed, 0, natural=True)
        results = measure(base, pilot, burst, attempt / "saturation")
        baseline = summarize(results, burst, "fast", {}, 8, 64)["request_s"]
        # A bounded search accommodates the finite-trace warm-in/drain and burstiness.
        for trial, fraction in enumerate((1.0, 0.85, 0.70, 0.55, 0.40)):
            target = baseline * fraction
            specs = schedule(pilot, args.seed, 0, target, natural=True)
            rec = measure(base, pilot, specs, attempt / f"open-{trial}", online=True)
            stats = summarize(rec, specs, "fast", {}, 8, 64, target)
            write_json(attempt / f"open-{trial}" / "result.json", stats)
            if stats["request_s"] >= 0.95 * stats["actual_submission_qps"]:
                rates = [float(f"{target * f:.6g}") for f in (0.5, 0.75, 0.9)]
                write_json(
                    saved,
                    {
                        "key": key,
                        "identity": ident,
                        "attempt": attempt.name,
                        "qps": rates,
                        "qualified_rate": target,
                        "burst_qps": baseline,
                    },
                )
                return rates
    raise RuntimeError(f"Unable to qualify sustainable fast rate; see {attempt}")


def cells(suite, repeats, rates):
    modes = list(MODES[:3] if suite == "upstream" else MODES)
    shapes = [(8, 64)]
    if suite in ("ablation", "profile"):
        modes = ["upstream-fill", "ready-only"]
        shapes = [(1, 64), (8, 64), (8, 32)] if suite == "ablation" else shapes
    ratios = (0.02, 0.05, 0.2) if suite == "extended" else (0.0, 0.1, 0.5, 1.0)
    for rep in range(repeats):
        for mode in modes[rep % len(modes) :] + modes[: rep % len(modes)]:
            for g, w in shapes:
                if suite in ("ablation", "profile"):
                    loads = [("sharegpt", 0.1, None)]
                else:
                    loads = [
                        (*dsr, None) for dsr in itertools.product(("sharegpt", "synthetic"), ratios)
                    ]
                    if suite in ("main", "upstream"):
                        loads += [
                            ("sharegpt", p, q) for p, q in itertools.product((0.0, 0.1, 1.0), rates)
                        ]
                for ds, ratio, qps in loads:
                    yield {
                        "mode": mode,
                        "g": g,
                        "w": w,
                        "repeat": rep + 1,
                        "dataset": ds,
                        "ratio": ratio,
                        "qps": qps,
                    }


def env_check(args):
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    if args.model not in MODELS:
        raise ValueError("unknown model")


def cell_id(c):
    return (
        f"r{c['repeat']}-{c['mode']}-g{c['g']}w{c['w']}-{c['dataset']}"
        f"-p{c['ratio']:g}-q{c['qps'] if c['qps'] is not None else 'offline'}"
        + (f"-c{c['admission']}-{c['pattern']}" if "admission" in c else "")
    )


def counter_diff(before, after):
    if before.keys() != after.keys():
        raise ValueError("scheduler counters changed keys in one measurement")
    delta = {k: v - before[k] for k, v in after.items()}
    if any(v < 0 for v in delta.values()):
        raise ValueError("scheduler counters decreased during measurement")
    return delta


def server_evidence_matches(cell_dir, record):
    hashes = record.get("server_hashes", {})
    if set(hashes) != {"server-capacity.json", "server-launch.json"}:
        return False
    root = cell_dir.parent / record["server"]
    return all(
        (root / name).is_file() and file_hash(root / name) == digest for name, digest in hashes.items()
    )


def complete_cell(path, key, require_server=False, require_queue=False):
    if not path.is_file():
        return False
    rec = read_json(path)
    if rec.get("status") != "ok" or rec.get("identity") != key:
        return False
    raw_dir = path.parent / rec["attempt"]
    if (require_server or "server_hashes" in rec) and not server_evidence_matches(path.parent, rec):
        return False
    if require_queue or "loads_sha256" in rec:
        if not (raw_dir / "loads.json").is_file() or file_hash(raw_dir / "loads.json") != rec.get(
            "loads_sha256"
        ):
            return False
    return all(
        (raw_dir / name).is_file() and file_hash(raw_dir / name) == rec.get(field)
        for name, field in (
            ("events.jsonl", "events_sha256"),
            ("schedule.json", "schedule_sha256"),
            ("counters.json", "counters_sha256"),
        )
    )


def bench_command(args):
    env_check(args)
    if args.model == QWEN_MODEL:
        from . import qwen_experiments as q

        return q.bench(args)
    llama_rates = [12.0, 14.0, 16.0, 18.0]
    rates = llama_rates if args.model == "llama31-8b" else ["0.50×fast", "0.75×fast", "0.90×fast"]
    if args.dry_run:
        plan = list(cells(args.suite, args.repeats, rates))
        print(
            json.dumps(
                {
                    "command": "bench",
                    "suite": args.suite,
                    "size": SIZES[args.size],
                    "profile": args.profile,
                    "model": args.model,
                    "trace": str(trace_path(args)),
                    "cell_count": len(plan),
                    "modes": sorted({c["mode"] for c in plan}),
                    "windows": sorted({(c["g"], c["w"]) for c in plan}),
                    "offline_ratios": sorted({c["ratio"] for c in plan if c["qps"] is None}),
                    "online_qps": list(dict.fromkeys(c["qps"] for c in plan if c["qps"] is not None)),
                    "repeats": args.repeats,
                },
                ensure_ascii=False,
            )
        )
        return
    root, meta = open_trace(args)
    ident = {**identity(args), "trace": meta, "suite": args.suite, "repeats": args.repeats}
    data = {ds: corpus(root, ds) for ds in ("sharegpt", "synthetic")}
    if args.model != "llama31-8b" and args.suite in ("main", "upstream"):
        rates = calibrate(
            args, data["sharegpt"], {k: v for k, v in ident.items() if k not in ("repeats", "suite")}
        )
    planned = list(cells(args.suite, args.repeats, rates))
    return run_bench(args, data, meta, ident, planned)


def run_bench(args, data, meta, ident, planned):
    manifest = {"kind": "gpu-benchmark", "identity": ident, "cells": planned}
    key = fingerprint(manifest)
    directory = Path(args.resume) if args.resume else Path(args.runs) / run_id(args.suite)
    manifest_file = directory / "plan.json"
    if args.resume:
        if read_json(manifest_file) != manifest:
            raise ValueError("resume plan, trace, runner or hardware fingerprint differs")
    else:
        write_json(manifest_file, manifest)
    print(directory, flush=True)
    failed = 0
    for (rep, mode, g, w, admission), group in itertools.groupby(
        planned, key=lambda c: (c["repeat"], c["mode"], c["g"], c["w"], c.get("admission"))
    ):
        pending = [
            c
            for c in group
            if not complete_cell(
                directory / cell_id(c) / "result.json",
                key,
                require_server=bool(admission),
                require_queue=bool(admission and c["qps"] is not None),
            )
        ]
        if not pending:
            continue
        blocked = ident.get("blocked", {}).get(f"{mode}-w{w}g{g}c{admission}")
        if blocked:
            for cell in pending:
                write_json(
                    directory / cell_id(cell) / "result.json",
                    {"status": "blocked", "identity": key, "error": blocked},
                )
            failed += len(pending)
            continue
        boot = directory / "servers" / run_id(f"r{rep}-{mode}-g{g}w{w}")
        try:
            extra = {"admission": admission} if admission else {}
            with service(
                args, mode, boot, w, g, args.suite in ("profile", "qwen-profile"), **extra
            ) as base:
                evidence = {}
                if admission:
                    evidence["server_hashes"] = {
                        f: file_hash(boot / f) for f in ("server-capacity.json", "server-launch.json")
                    }
                for c in pending:
                    cell_dir = directory / cell_id(c)
                    attempt = cell_dir / run_id("attempt")
                    ds, qps = c["dataset"], c["qps"]
                    rows = data[ds]
                    specs = schedule(rows, args.seed, c["ratio"], qps, natural=qps is not None)
                    if c.get("pattern") == "staggered":
                        for index, spec in enumerate(specs):
                            spec["arrival_s"] = index * 0.02
                    meta_info = {
                        "identity": key,
                        "attempt": attempt.name,
                        "server": str(boot.relative_to(directory)),
                        **evidence,
                        "trace_sha256": fingerprint({"inputs": meta["sha256"][ds], "schedule": specs}),
                    }
                    try:
                        write_json(attempt / "schedule.json", specs)
                        warmup(base, rows, meta.get("context_limit") if admission else None)
                        dvr = mode not in ("fast", "global")
                        before = client.stats(base) if dvr else {}
                        samples = None
                        if admission and qps is not None:
                            from .qwen_experiments import monitored

                            events, samples = monitored(
                                base, rows, specs, attempt, interval=1.0, online=True
                            )
                            meta_info["loads_sha256"] = file_hash(attempt / "loads.json")
                        else:
                            events = measure(
                                base,
                                rows,
                                specs,
                                attempt,
                                online=qps is not None,
                                concurrency=admission or 64,
                            )
                        after = client.stats(base) if dvr else {}
                        diff = counter_diff(before, after)
                        write_json(attempt / "counters.json", {"before": before, "after": after})
                        metrics = summarize(events, specs, mode, diff, g, w, qps)
                        if samples is not None:
                            metrics["server_load"] = server_load(samples)
                        if admission and mode in ("ready-only", "upstream-fill"):
                            for field in (
                                "verify_ready_rows",
                                "verify_partial_rows",
                                "verify_full_groups",
                            ):
                                if field not in diff:
                                    raise ValueError(f"missing group counter {field}")
                            if args.suite == "qwen-profile" and diff.get("verify_elapsed_ms", 0) <= 0:
                                raise ValueError("no verification CUDA timing in profile run")
                        write_json(
                            cell_dir / "result.json",
                            {
                                **meta_info,
                                "status": "ok",
                                "metrics": metrics,
                                "events_sha256": file_hash(attempt / "events.jsonl"),
                                "schedule_sha256": file_hash(attempt / "schedule.json"),
                                "counters_sha256": file_hash(attempt / "counters.json"),
                            },
                        )
                    except (RuntimeError, ValueError, OSError, KeyError) as exc:
                        write_json(
                            cell_dir / "result.json",
                            {**meta_info, "status": "failed", "error": str(exc)},
                        )
                        failed += 1
        except (RuntimeError, ValueError, OSError) as exc:
            # Persist boot failures even when no request reached the server.
            for c in pending:
                path = directory / cell_id(c) / "result.json"
                if path.is_file() and read_json(path).get("server") == str(boot.relative_to(directory)):
                    continue
                if not complete_cell(path, key):
                    write_json(
                        path,
                        {
                            "status": "failed",
                            "identity": key,
                            "server": str(boot.relative_to(directory)),
                            "error": str(exc),
                        },
                    )
            failed += 1
    if failed:
        raise RuntimeError(f"benchmark contains failed cells: {directory}")


def probe_inputs(rows):
    # Alternating stop and fixed-length probes; room for at least two 64-token windows.
    eligible = [r for r in rows if len(r["input_ids"]) <= 8192 - 160]
    if len(eligible) < 32:
        raise ValueError("trace has too few eligible correctness probes")
    probes = [
        {**r, "id": f"probe-{i}", "budget": 160 if i % 2 else min(512, 8192 - len(r["input_ids"]))}
        for i, r in enumerate(eligible[:32])
    ]
    return probes


def probe_specs(probes, seed):
    spec = schedule(probes, seed, 1)
    for item in spec:
        item["ignore_eos"] = int(item["id"].split("-")[1]) % 2 == 1
    return spec


def save_probe_set(root, rows, specs):
    write_json(root / "requests.json", rows)
    write_json(root / "schedule.json", specs)


def audit_ranks(directory, rid, n_windows):
    expected = min(8, n_windows)
    if expected < 2:
        raise ValueError("short audit probe did not cross two verifier windows")
    windows = None
    counts = {}
    for rank in range(4):
        records = read_events(directory / f"kv-rank-{rank}.jsonl")
        seen = []
        for r in records:
            if r["rank"] != rank or r["rid"] != rid or not r["layers"] or r["retained"] < 1:
                raise ValueError(f"incomplete KV audit on rank {rank}")
            flags = ("slots_match", "retained_kv_match", "reference_ids_match", "next_input_match")
            if (
                not all(r.get(name) is True for name in flags)
                or r["next_input"] != r["expected_next_input"]
            ):
                raise ValueError(f"KV audit mismatch: rank {rank}, window {r['window']}")
            slots = r["write_slots"]
            if (
                len(slots) != r["retained"]
                or slots != r["physical_slots_before"]
                or slots != r["physical_slots_after"]
                or len(r["layers"]) != 2
            ):
                raise ValueError(f"rank {rank} retained-slot/layer sample is inconsistent")
            for layer in r["layers"].values():
                for kv in ("k", "v"):
                    digests = [layer[phase][kv] for phase in ("before", "verified", "replayed")]
                    if any(len(h) != 64 for h in digests) or digests[1] != digests[2]:
                        raise ValueError(f"rank {rank} KV digest mismatch")
            seen.append(r["window"])
        if seen != list(range(1, expected + 1)) or (windows is not None and seen != windows):
            raise ValueError(f"missing or inconsistent KV audit windows on rank {rank}")
        windows = seen
        counts[rank] = len(records)
    return counts


def audit_command(args):
    if args.dry_run:
        print(f"KV audit: {args.model}, TP4, ready-only G=8 W=16, single request, 40 fixed output IDs")
        return
    root = Path(args.runs) / run_id("audit-kv")
    write_json(root / "plan.json", {"kind": "gpu-audit-kv", "identity": identity(args), "g": 8, "w": 16})
    tokenizer = load_tokenizer(args.model)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Count upward from one."}],
        tokenize=True,
        add_generation_prompt=True,
    )
    rows = [{"id": "audit-sequence", "input_ids": list(prompt), "budget": 40}]
    specs = schedule(rows, args.seed, 1.0)
    save_probe_set(root, rows, specs)
    try:
        with service(args, "ready-only", root / "server", w=16, g=8, audit=True) as base:
            rec = measure(base, rows, specs, root / "measurement", concurrency=1)
        n = rec[0]["meta"]["llm42_num_verification_windows"]
        counts = audit_ranks(root / "server" / "kv-audit", rows[0]["id"], n)
        write_json(root / "result.json", {"status": "ok", "windows_by_rank": counts})
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        write_json(root / "result.json", {"status": "failed", "error": str(exc)})
        raise
    print(root)


def verify_command(args):
    env_check(args)
    if args.model == QWEN_MODEL:
        from . import qwen_experiments as q

        return q.verify(args)
    if args.audit_kv:
        return audit_command(args)
    if args.dry_run:
        print(
            f"verify {args.model} {args.profile}: {len(MODES)} modes, 32 probes, "
            f"{args.repeats} fresh-server replays, shuffled+mixed background and concurrent streaming"
        )
        return
    trace_root, meta = open_trace(args)
    rows = corpus(trace_root, "sharegpt")
    probes = probe_inputs(rows)
    ordinary = sorted(rows, key=lambda r: len(r["input_ids"]))
    ordinary = ordinary[:8] + ordinary[-8:]
    backgrounds = [
        {**r, "id": f"bg-{i}", "budget": min(8192 - len(r["input_ids"]), 192)}
        for i, r in enumerate(ordinary)
    ]
    root = Path(args.runs) / run_id("verify")
    base_spec = probe_specs(probes, args.seed)
    save_probe_set(root / "probes", probes, base_spec)
    write_json(
        root / "plan.json",
        {
            "kind": "gpu-verify",
            "identity": identity(args),
            "trace": meta,
            "modes": list(MODES),
            "repeats": args.repeats,
        },
    )
    print(root, flush=True)
    baselines, failures, observations = {}, [], []
    for mode in MODES:
        dest = root / mode
        try:
            with service(args, mode, dest / "reference-server") as base:
                reference = measure(
                    base, probes, base_spec, dest / "reference", concurrency=1, stream=False
                )
            baselines[mode] = reference
            for rep in range(args.repeats):
                attempt = dest / f"replay-{rep + 1}"
                with service(args, mode, attempt / "server") as base:
                    checks = {}
                    for name, concurrency, add_bg in [
                        ("reordered", 1, False),
                        ("mixed-low", 4, True),
                        ("mixed-high", 32, True),
                    ]:
                        subset = probes + (backgrounds if add_bg else [])
                        specs = base_spec[:] + (schedule(backgrounds, args.seed, 0) if add_bg else [])
                        random.Random(args.seed + rep * 7 + concurrency).shuffle(specs)
                        p = attempt / name
                        save_probe_set(p, subset, specs)
                        got = measure(base, subset, specs, p, concurrency=concurrency)
                        compare_result = compare(
                            reference, [r for r in got if r["id"].startswith("probe-")]
                        )
                        checks[name] = compare_result
                        if compare_result["errors"]:
                            bucket = observations if mode in ("fast", "upstream-dvr") else failures
                            bucket.append(
                                f"{mode}/r{rep + 1}/{name}: {len(compare_result['errors'])} differences"
                            )
                    write_json(attempt / "comparisons.json", checks)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            failures.append(f"{mode}: {exc}")
            write_json(dest / "failure.json", {"error": str(exc)})
    cross = {
        f"{a} / {b}": compare(baselines[a], baselines[b])
        for a, b in itertools.combinations(baselines, 2)
    }
    write_json(
        root / "result.json",
        {
            "status": "failed" if failures else "ok",
            "errors": failures,
            "observed_variation": observations,
            "cross_mode": cross,
        },
    )
    if failures:
        raise RuntimeError(f"verification failed; see {root}/result.json")


def compat_command(args):
    if args.model == QWEN_MODEL:
        from . import qwen_experiments as q

        return q.compat(args)
    if args.dry_run:
        print(
            f"compat {args.model}: TP4 load, one token, natural EOS, mixed cross-window, 4K/8K; "
            "fast/global/upstream-dvr/ready-only"
        )
        return
    root = Path(args.runs) / run_id("compat")
    write_json(root / "plan.json", {"kind": "gpu-compat", "identity": identity(args)})
    tokenizer = load_tokenizer(args.model)
    short = list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Give the integer sum of 1 and 1."}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    vocab = normal_ids(tokenizer)
    rng = random.Random(args.seed)
    rows = [
        {"id": "short", "input_ids": short, "budget": 1},
        {"id": "natural", "input_ids": short, "budget": min(4096, 8192 - len(short))},
        {"id": "multi", "input_ids": short, "budget": 160},
        {"id": "background", "input_ids": rng.choices(vocab, k=96), "budget": 160},
        {"id": "ctx4096", "input_ids": rng.choices(vocab, k=4096 - 160), "budget": 160},
        {"id": "ctx8192", "input_ids": rng.choices(vocab, k=8192 - 160), "budget": 160},
    ]
    specs = schedule(rows, args.seed, 1)
    for s in specs:
        s["det"] = s["id"] != "background"
        s["ignore_eos"] = s["id"] != "natural"
    save_probe_set(root, rows, specs)
    statuses, failures = {}, []
    for mode in ("fast", "global", "upstream-dvr", "ready-only"):
        dest = root / mode
        try:
            with service(args, mode, dest / "server") as base:
                for stage, names in (
                    ("short", {"short"}),
                    ("eos", {"natural"}),
                    ("multi", {"multi", "background"}),
                    ("4k", {"ctx4096"}),
                    ("8k", {"ctx8192"}),
                ):
                    subset = [s for s in specs if s["id"] in names]
                    events = measure(base, rows, subset, dest / stage)
                    if stage == "eos" and events[0]["finish"]["type"] != "stop":
                        raise ValueError("natural EOS not observed within budget")
                    if mode.endswith("dvr") or mode == "ready-only":
                        if stage == "multi":
                            data = {r["id"]: r for r in events}
                            if (
                                data["multi"]["meta"]["llm42_num_verification_windows"] < 2
                                or data["background"]["meta"]["llm42_num_verification_windows"]
                            ):
                                raise ValueError("unexpected multi-window counts")
                # Same deterministic probes in consecutive homogeneous vs mixed executions.
                if mode in ("global", "upstream-dvr", "ready-only"):
                    solo = [s for s in specs if s["id"] == "multi"]
                    reference = measure(base, rows, solo, dest / "single", stream=False)
                    mixed = measure(
                        base,
                        rows,
                        [s for s in specs if s["id"] in ("multi", "background")],
                        dest / "mixed",
                    )
                    comparison = compare(reference, [r for r in mixed if r["id"] == "multi"])
                    if comparison["errors"]:
                        raise ValueError(f"mixed probe differs: {comparison['errors']}")
            statuses[mode] = {"status": "ok"}
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            statuses[mode] = {"status": "failed", "error": str(exc)}
            failures.append(mode)
    write_json(root / "result.json", {"status": "failed" if failures else "ok", "modes": statuses})
    print(root)
    if failures:
        raise RuntimeError(f"compatibility failed for {failures}; see {root}")


def read_events(path):
    with path.open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def rebuild_cell(path, cell, key, meta):
    result = read_json(path / "result.json")
    if result.get("status") != "ok":
        raise ValueError(result.get("error", "incomplete cell"))
    if result.get("identity") != key:
        raise ValueError("result belongs to a different plan")
    if "admission" in cell and not server_evidence_matches(path, result):
        raise ValueError("effective server configuration or raw evidence missing or changed")
    attempt = path / result["attempt"]
    specs = read_json(attempt / "schedule.json")
    trace_hash = fingerprint({"inputs": meta["sha256"][cell["dataset"]], "schedule": specs})
    if (
        trace_hash != result["trace_sha256"]
        or file_hash(attempt / "events.jsonl") != result["events_sha256"]
    ):
        raise ValueError("schedule or events no longer match saved fingerprints")
    if file_hash(attempt / "counters.json") != result["counters_sha256"]:
        raise ValueError("scheduler counters no longer match saved fingerprints")
    counts = read_json(attempt / "counters.json")
    metrics = summarize(
        read_events(attempt / "events.jsonl"),
        specs,
        cell["mode"],
        counter_diff(counts["before"], counts["after"]),
        cell["g"],
        cell["w"],
        cell["qps"],
    )
    if "admission" in cell and cell["qps"] is not None:
        if file_hash(attempt / "loads.json") != result.get("loads_sha256"):
            raise ValueError("server queue timeline missing or changed")
        metrics["server_load"] = server_load(read_json(attempt / "loads.json"))
    return metrics, trace_hash


def median_metric(entries, *keys):
    measured = []
    for row in entries:
        if row["status"] != "ok":
            return None
        value = row["metrics"]
        for k in keys:
            value = value.get(k) if isinstance(value, dict) else None
        if value is None:
            return None
        measured.append(value)
    return median(measured)


def display(value):
    return "—" if value is None else f"{value:.4g}"


def report_command(args):
    runs = Path(args.runs)
    plans = sorted(runs.glob("*/plan.json"))
    if not plans:
        raise ValueError(f"no GPU runs under {runs}")
    full, lines = (
        [],
        [
            "# H100 experiment results",
            "",
            "Per-repeat latency distributions, counters and failure details are in report.json.",
            "",
        ],
    )
    failed = False
    from . import qwen_experiments as q

    qwen_plans = {
        p.parent: plan
        for p in plans
        if (plan := read_json(p)).get("identity", {}).get("model") == QWEN_MODEL
    }
    qwen_sections = q.report_runs(qwen_plans)
    for path in plans:
        plan = read_json(path)
        root = path.parent
        if root in qwen_sections:
            record, section, is_failed = qwen_sections[root]
            full.append(record)
            lines += section
            failed |= is_failed
            continue
        if plan["kind"] != "gpu-benchmark":
            if plan["kind"] not in ("gpu-compat", "gpu-verify", "gpu-audit-kv"):
                continue
            result = (
                read_json(root / "result.json")
                if (root / "result.json").exists()
                else {"status": "incomplete"}
            )
            lines.append(f"- {root.name}: {result['status']}")
            for detail in result.get("errors", []) + result.get("observed_variation", []):
                lines.append(f"  - {detail}")
            if plan["kind"] == "gpu-verify":
                for pair, values in result.get("cross_mode", {}).items():
                    lines.append(
                        f"  - {pair}: {values['matches']}/{values['expected']} exact reference outputs"
                    )
            full.append({"run": root.name, "kind": plan["kind"], **result})
            failed |= result["status"] != "ok"
            continue
        key = fingerprint(plan)
        ident = plan["identity"]
        cells_out, groups = [], defaultdict(list)
        lines += [
            "",
            f"## {root.name} · {ident['model']}",
            "",
            "| Workload | Ratio | QPS | Mode | G/W | OK / planned | Median output tok/s | vs global |",
            "|---|---:|---:|---|---|---:|---:|---:|",
        ]
        for cell in plan["cells"]:
            p = root / cell_id(cell)
            try:
                metrics, trace_sha = rebuild_cell(p, cell, key, ident["trace"])
                row = {**cell, "status": "ok", "metrics": metrics, "trace_sha256": trace_sha}
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                row = {**cell, "status": "failed", "error": str(exc)}
                failed = True
            cells_out.append(row)
            name = (cell["dataset"], cell["ratio"], cell["qps"], cell["mode"], cell["g"], cell["w"])
            groups[name].append(row)
        medians = {}
        aggregates = []
        for name, entries in groups.items():
            ok = [r for r in entries if r["status"] == "ok"]
            matching = len(ok) == len(entries) and len({r["trace_sha256"] for r in ok}) == 1
            if matching:
                medians[name] = (median(r["metrics"]["output_tok_s"] for r in ok), ok[0]["trace_sha256"])
        for name, entries in groups.items():
            ds, ratio, qps, mode, g, w = name
            ok = sum(e["status"] == "ok" for e in entries)
            val, sha = medians.get(name, (None, None))
            ref, ref_sha = medians.get((ds, ratio, qps, "global", g, w), (None, None))
            gain = 100 * (val / ref - 1) if ref and val and ref_sha == sha else None
            aggregates.append(
                {
                    "dataset": ds,
                    "ratio": ratio,
                    "qps": qps,
                    "mode": mode,
                    "g": g,
                    "w": w,
                    "ok": ok,
                    "planned": len(entries),
                    "median_output_tok_s": val,
                    "gain_vs_global_pct": gain,
                }
            )
            lines.append(
                f"| {ds} | {ratio:g} | {qps or 'offline'} | {mode} | {g}/{w} | {ok}/{len(entries)} | "
                + (f"{val:.2f}" if val is not None else "incomplete")
                + " | "
                + (f"{gain:+.2f}%" if gain is not None else "—")
                + " |"
            )
        lines += [
            "",
            "Latency and DVR measurements (median across complete repeats).",
            "",
            "| Workload | Ratio | QPS | Mode | G/W | TTFT p50 / p99 (s) | E2E p50 / p99 (s) | Net rewind / output | Real verifier positions |",
            "|---|---:|---:|---|---|---|---|---:|---:|",
        ]
        for name, entries in groups.items():
            ds, ratio, qps, mode, g, w = name
            values = [
                median_metric(entries, "latency", "all", key, q)
                for key in ("ttft_s", "e2e_s")
                for q in ("p50", "p99")
            ]
            net = median_metric(entries, "rollback", "net_per_committed")
            real = median_metric(entries, "real_position_fraction")
            lines.append(
                f"| {ds} | {ratio:g} | {qps or 'offline'} | {mode} | {g}/{w} | "
                f"{display(values[0])} / {display(values[1])} | {display(values[2])} / "
                f"{display(values[3])} | {display(net)} | {display(real)} |"
            )
        full.append(
            {
                "run": root.name,
                "kind": plan["kind"],
                "identity_sha256": key,
                "cells": cells_out,
                "aggregates": aggregates,
            }
        )
    write_json(runs / "report.json", full)
    (runs / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(runs / "report.md")
    if failed:
        raise RuntimeError(f"incomplete or failed runs; see {runs / 'report.json'}")


def dispatch(args, fn):
    args.profile = load_profile(args.model, args.profile)["profile"]
    qwen = args.model == QWEN_MODEL
    if args.command in ("trace", "verify", "bench"):
        defaults = {"trace": "main", "verify": "correctness", "bench": "main"}
        if args.suite is None:
            args.suite = ("qwen-" if qwen else "") + defaults[args.command]
        if args.suite.startswith("qwen-") != qwen:
            raise ValueError("suite does not match model/profile")
    if not qwen and (
        getattr(args, "stage", None)
        or getattr(args, "window_size", None)
        or getattr(args, "group_size", None)
    ):
        raise ValueError("--stage and focused verification shapes apply to the Qwen profile")
    return fn(args)


def register_experiments(subparsers):
    commands = {}
    for name, fn in (
        ("trace", trace_command),
        ("bench", bench_command),
        ("verify", verify_command),
        ("compat", compat_command),
        ("report", report_command),
    ):
        p = subparsers.add_parser(name)
        p.set_defaults(command=name, func=(fn if name == "report" else lambda a, fn=fn: dispatch(a, fn)))
        commands[name] = p
        if name != "report":
            p.add_argument("--model", choices=MODELS, required=True)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--profile", choices=("h100-tp4", "h100-tp8"))
        if name not in ("report", "trace"):
            p.add_argument("--dry-run", action="store_true")
        if name != "trace":
            p.add_argument("--runs", default="runs/gpu")
        if name in ("trace", "bench", "verify"):
            p.add_argument("--trace-root", default="runs/traces")
            p.add_argument("--size", choices=SIZES, default="full")
        if name in ("bench", "verify"):
            p.add_argument("--repeats", type=int, default=3)
    commands["trace"].add_argument("--suite", choices=("main", "qwen-main"))
    commands["verify"].add_argument("--suite", choices=("correctness", "qwen-correctness"))
    commands["verify"].add_argument("--window-size", type=int, choices=(32, 64))
    commands["verify"].add_argument("--group-size", type=int, choices=(8, 16))
    commands["compat"].add_argument("--stage", choices=("load",))
    commands["verify"].add_argument(
        "--audit-kv", action="store_true", help="separate per-rank KV replay audit"
    )
    commands["trace"].add_argument("--dataset-file", help="local fixed ShareGPT cleaned split")
    commands["bench"].add_argument(
        "--suite",
        choices=(
            "upstream",
            "main",
            "extended",
            "ablation",
            "profile",
            "qwen-main",
            "qwen-grouping",
            "qwen-profile",
        ),
    )
    commands["bench"].add_argument(
        "--resume", metavar="RUN_DIR", help="resume matching complete cells only"
    )
