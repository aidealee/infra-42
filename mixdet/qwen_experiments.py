"""Eight-H100 Qwen experiments. GPU gates and performance are separate runs."""

import itertools
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from statistics import median
from urllib.request import urlopen

from . import client, experiments as ex
from .metrics import compare, latencies, server_load, summarize
from .profiles import MODES, model_path, write_json
from .trace import (
    corpus,
    fingerprint,
    open_trace,
    read_json,
    sample_count,
    schedule,
    trace_path,
)

PROJECT = ("upstream-fill", "ready-only")
# (window, group, actual admission)
MAIN = (32, 8, 8)
SHAPES = (MAIN, (64, 8, 8), (32, 16, 8), (32, 16, 16), (64, 8, 16))
FAULTS = ("none", "first", "middle", "last", "false-eos", "true-eos")


def config_key(mode, w, g, admission):
    return f"{mode}-w{w}g{g}c{admission}"


def configurations(args, audit=False):
    for mode in PROJECT if audit else MODES:
        for w, g, admission in SHAPES if mode in PROJECT else (MAIN,):
            if args.window_size is not None and args.window_size != w:
                continue
            if args.group_size is not None and args.group_size != g:
                continue
            yield mode, w, g, admission


def cells(suite, repeats, rates):
    modes = MODES if suite == "qwen-main" else PROJECT
    for repeat in range(repeats):
        rotation = repeat % len(modes)
        for mode in modes[rotation:] + modes[:rotation]:
            shapes = SHAPES if suite == "qwen-grouping" else (MAIN,)
            for w, g, admission in shapes:
                if suite == "qwen-main":
                    loads = [
                        (ds, p, None, "closed")
                        for ds, p in itertools.product(
                            ("sharegpt", "synthetic_1024_256", "synthetic_4096_1024"),
                            (0.0, 0.1, 0.5, 1.0),
                        )
                    ]
                    loads += [
                        ("mixed", p, q, "poisson") for p, q in itertools.product((0.0, 0.1, 1.0), rates)
                    ]
                elif suite == "qwen-profile":
                    loads = [("short_group", 1.0, None, "closed")]
                elif admission == 16:
                    loads = [("short_group", 1.0, None, s) for s in ("aligned", "staggered")]
                else:
                    loads = [("sharegpt", p, None, "closed") for p in (0.1, 1.0)]
                for ds, ratio, qps, pattern in loads:
                    yield dict(
                        mode=mode,
                        w=w,
                        g=g,
                        admission=admission,
                        dataset=ds,
                        ratio=ratio,
                        repeat=repeat + 1,
                        qps=qps,
                        pattern=pattern,
                    )


def preview(args, configs, **extra):
    from .engine import launch_spec

    commands = {}
    for mode, w, g, n in configs:
        spec = launch_spec(
            args.model,
            mode,
            args.profile,
            window_size=w,
            group_size=g,
            admission=n,
            profile_verification=getattr(args, "suite", None) == "qwen-profile",
        )
        # All native measurements use cumulative SSE.
        argv = [s for s in spec["argv"] if s != "--stream-output"]
        if getattr(args, "audit_kv", False):
            argv += ["--llm42-audit-kv-dir", "<run>/kv-audit", "--llm42-audit-plan", "<plan.json>"]
        commands[config_key(mode, w, g, n)] = {"source": spec["cwd"], "argv": argv}
    print(
        json.dumps(
            dict(
                command=args.command, model=args.model, profile=args.profile, commands=commands, **extra
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


def read_load(base):
    with urlopen(base + "/get_load", timeout=30) as resp:
        loads = json.load(resp)
    if len(loads) != 1:
        raise ValueError("expected one DP load record")
    r = loads[0]
    waiting = r["num_waiting_reqs"]
    return {"t": time.monotonic(), "running": r["num_reqs"] - waiting, "waiting": waiting}


def monitored(base, rows, specs, dest, interval=0.2, **kwargs):
    """Sample the same live scheduler that serves requests and persist raw samples."""
    samples = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(ex.measure, base, rows, specs, dest, **kwargs)
        try:
            while True:
                samples.append(read_load(base))
                if wait([job], timeout=interval).done:
                    break
            records = job.result()
        except (RuntimeError, ValueError, OSError, KeyError) as exc:
            write_json(dest / "monitor-status.json", {"error": str(exc), "samples": len(samples)})
            raise
        finally:
            write_json(dest / "loads.json", samples)
    return records, samples


def sustainable(stats, samples, target):
    # Compare medians over successive equal-duration slices of the active steady interval.
    # A persistent strictly growing queue fails qualification even if the final drain succeeds.
    if len(samples) < 8 or not stats["actual_submission_qps"]:
        return False
    start, end = samples[0]["t"], samples[-1]["t"]
    groups = [[] for _ in range(4)]
    for s in samples:
        x = (s["t"] - start) / (end - start) if end > start else 0
        if 0.1 <= x < 0.9:
            groups[min(3, int((x - 0.1) / 0.2))].append(s["waiting"])
    if not all(groups):
        return False
    queue = [median(values) for values in groups]
    growing = all(a <= b for a, b in zip(queue, queue[1:])) and queue[-1] > queue[0]
    return (
        abs(stats["actual_submission_qps"] / target - 1) <= 0.05
        and stats["request_s"] >= 0.95 * target
        and not growing
    )


def calibrate(args, rows, ident):
    key = fingerprint(ident)
    root = Path(args.runs) / "calibrations" / ("qwen-" + key)
    saved = root / "rates.json"
    if saved.exists():
        previous = read_json(saved)
        if previous["key"] != key or len(previous["rates"]) != 3:
            raise ValueError("invalid saved Qwen calibration")
        return previous["rates"]
    attempt = root / ex.run_id("pilot")
    with ex.service(args, "fast", attempt / "server", *MAIN[:2], admission=8) as base:
        ex.warmup(base, rows, ident["trace"]["context_limit"])
        sat = schedule(rows, args.seed, 0, natural=True)
        records = ex.measure(base, rows, sat, attempt / "saturation", concurrency=8)
        burst = summarize(records, sat, "fast", {}, 8, 32)["request_s"]
        for i, fraction in enumerate((1.0, 0.85, 0.70, 0.55, 0.40)):
            target = burst * fraction
            specs = schedule(rows, args.seed + i, 0, target, natural=True)
            dest = attempt / f"open-{i}"
            write_json(dest / "schedule.json", specs)
            events, samples = monitored(base, rows, specs, dest, online=True)
            result = summarize(events, specs, "fast", {}, 8, 32, target)
            passed = sustainable(result, samples, target)
            write_json(dest / "result.json", {"qualified": passed, "metrics": result})
            if passed:
                rates = [target * f for f in (0.5, 0.75, 0.9)]
                write_json(
                    saved,
                    dict(
                        key=key,
                        rates=rates,
                        qualified_rate=target,
                        attempt=attempt.name,
                        trial=i,
                        pilot_sha256=fingerprint(rows),
                    ),
                )
                return rates
    raise RuntimeError(f"no sustainable fast pilot qualified, see {attempt}")


def gate_identity(args, trace=None):
    base = ex.identity(args)
    if trace is not None:
        base["trace"] = trace
    return fingerprint(base)


def require_gates(args, configs, kinds, trace=None):
    """Choose the newest applicable attempt per configuration, including failed attempts."""
    files = sorted(Path(args.runs).glob("*/plan.json"), key=lambda p: p.parent.name, reverse=True)
    evidence, missing = {}, []
    keys = {k: gate_identity(args, None if k == "load" else trace) for k in kinds}
    for mode, w, g, n in configs:
        cfg = config_key(mode, w, g, n)
        for kind in kinds:
            if kind == "audit" and mode not in PROJECT:
                continue
            lookup = config_key(mode, *MAIN) if kind == "load" else cfg
            for path in files:
                plan = read_json(path)
                if plan.get("kind") != "qwen-" + kind or plan.get("gate_identity") != keys[kind]:
                    continue
                if lookup not in plan["configs"]:
                    continue
                result = path.parent / lookup / "gate.json"
                rec = read_json(result) if result.is_file() else {}
                if (
                    rec.get("status") == "ok"
                    and rec.get("config") == lookup
                    and rec.get("gate_identity") == keys[kind]
                    and (kind != "correctness" or rec["summary"]["restarts"] >= 3)
                ):
                    evidence[f"{cfg}/{kind}"] = {
                        "run": path.parent.name,
                        "config": lookup,
                        "status": "ok",
                        "summary": rec.get("summary", {}),
                    }
                else:
                    missing.append(f"{cfg}/{kind}: {path.parent.name} {rec.get('status', 'incomplete')}")
                break
            else:
                missing.append(f"{cfg}/{kind}: not run")
    if missing:
        raise ValueError("GPU acceptance missing or failed: " + ", ".join(missing))
    return evidence


def bench(args):
    placeholders = ["0.5×fast", "0.75×fast", "0.9×fast"]
    planned = list(cells(args.suite, args.repeats, placeholders))
    configs = list(dict.fromkeys((c["mode"], c["w"], c["g"], c["admission"]) for c in planned))
    if args.dry_run:
        return preview(
            args,
            configs,
            suite=args.suite,
            size=sample_count(args.model, args.size),
            trace=str(trace_path(args)),
            cell_count=len(planned),
            cells=planned,
        )
    root, meta = open_trace(args)
    env = ex.identity(args)
    gates, blocked = {}, {}
    for config in configs:
        try:
            gates.update(require_gates(args, [config], ("load", "correctness", "audit"), meta))
        except ValueError as exc:
            blocked[config_key(*config)] = str(exc)
    if len(blocked) == len(configs):
        raise ValueError("no configuration passed GPU acceptance: " + "; ".join(blocked.values()))
    rates = []
    if args.suite == "qwen-main":
        # The calibrated load must belong to the same prepared fast instance.
        require_gates(args, [("fast", *MAIN)], ("load",))
        rates = calibrate(args, corpus(root, "pilot"), {**env, "trace": meta})
    planned = list(cells(args.suite, args.repeats, rates))
    data = {name: corpus(root, name) for name in {c["dataset"] for c in planned}}
    ident = {
        **env,
        "trace": meta,
        "suite": args.suite,
        "repeats": args.repeats,
        "gates": gates,
        "blocked": blocked,
    }
    return ex.run_bench(args, data, meta, ident, planned)


def gate_run(args, kind, configs, run_config, trace=None):
    root = Path(args.runs) / ex.run_id("qwen-" + kind)
    key = gate_identity(args, trace)
    write_json(
        root / "plan.json",
        dict(
            kind="qwen-" + kind,
            identity=ex.identity(args),
            gate_identity=key,
            trace=trace,
            configs=[config_key(*c) for c in configs],
        ),
    )
    statuses = {}
    print(root, flush=True)
    for config in configs:
        cfg = config_key(*config)
        dest = root / cfg
        try:
            prerequisites = {"load": (), "correctness": ("load",), "audit": ("load", "correctness")}
            if prerequisites[kind]:
                require_gates(args, [config], prerequisites[kind], trace)
            summary = run_config(config, dest)
            record = dict(status="ok", summary=summary)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            record = dict(status="failed", error=str(exc))
        record.update(gate_identity=key, config=cfg)
        write_json(dest / "gate.json", record)
        statuses[cfg] = record
    ok = all(rec["status"] == "ok" for rec in statuses.values())
    write_json(root / "result.json", dict(status="ok" if ok else "failed", configs=statuses))
    if not ok:
        raise RuntimeError(f"Qwen {kind} failed; see {root}/result.json")
    return root


def eos_prompts(tokenizer):
    # Supply an assistant continuation as a short, reproducible natural EOS probe.
    # No stop token, forced token, or API stop sequence is inserted.
    prompts = []
    for question, prefill in (
        ("What is 2+2? Give only the answer.", "2+2=4.\n</think>\n\n"),
        ("Reply with the word Paris.", "The user asks for Paris.\n</think>\n\n"),
        ("Finish the sequence: one, two, ...", "The next number is three.\n</think>\n\n"),
    ):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        if not text.endswith("<think>\n"):
            raise ValueError("pinned Qwen template did not supply the expected thinking prefix")
        prompts.append(tokenizer.encode(text + prefill, add_special_tokens=False))
    return prompts


def stop_ids(args):

    values = read_json(model_path(args.model) / "generation_config.json")["eos_token_id"]
    return set(values if isinstance(values, list) else [values])


def request(row_id, ids, budget):
    return dict(id=row_id, input_ids=ids, budget=budget)


def natural_reference(base, prompts, eos, dest, seed, width=0):
    for i, prompt in enumerate(prompts):
        rows = [request(f"infra42-natural-{i}", prompt, 384)]
        specs = schedule(rows, seed, 1, natural=True)
        ex.save_probe_set(dest / str(i), rows, specs)
        record = ex.measure(base, rows, specs, dest / str(i), concurrency=1)[0]
        ids = record["ids"]
        if (
            record["finish"]["type"] == "stop"
            and 3 <= len(ids) <= 384 - width
            and any(t not in eos for t in ids[1:-1])
            and ids[-1] in eos
        ):
            return prompt, record
    raise ValueError("natural EOS at a non-prefill position not observed in fixed prompts")


def compat(args):
    configs = [(mode, *MAIN) for mode in MODES]
    if args.dry_run:
        return preview(
            args,
            configs,
            stage="load",
            probes=[
                "one-token",
                "natural-eos",
                "multi-window",
                "8 near-limit requests + ninth queued",
                "oversized budget",
            ],
        )
    tok = ex.load_tokenizer(args.model)
    prompts = eos_prompts(tok)
    eos = stop_ids(args)
    rng = random.Random(args.seed)
    vocab = ex.normal_ids(tok)
    limit = ex.load_profile(args.model, args.profile)["settings"]["context_length"] - 2
    budget = 129
    # Unique long prefixes avoid prefix-cache hits if a configuration ever enables reuse.
    rows = [request(f"near-limit-{i}", rng.choices(vocab, k=limit - budget), budget) for i in range(9)]

    def one(config, dest):
        mode, w, g, n = config
        with ex.service(args, mode, dest / "server", w, g, admission=n, monitor_memory=True) as base:
            probes = [
                request("single", prompts[0], 1),
                request("multi", prompts[1], 2 * w + 1),
                request("ordinary", prompts[2], 2 * w + 1),
            ]
            specs = schedule(probes, args.seed, 1)
            specs[-1]["det"] = False
            ex.save_probe_set(dest / "short", probes, specs)
            short = ex.measure(base, probes, specs, dest / "short", concurrency=3)
            if mode not in ("fast", "global"):
                m = {r["id"]: r["meta"]["llm42_num_verification_windows"] for r in short}
                if m["multi"] < 2 or m["ordinary"] != 0:
                    raise ValueError("DVR multi-window or ordinary dispatch failed")
            _, e = natural_reference(base, prompts, eos, dest / "natural", args.seed)
            specs = schedule(rows, args.seed, 0)
            ex.save_probe_set(dest / "capacity", rows, specs)
            _, loads = monitored(base, rows, specs, dest / "capacity", concurrency=9)
            active = [s["running"] for s in loads]
            if (
                not active
                or max(active) != 8
                or not any(s["running"] == 8 and s["waiting"] >= 1 for s in loads)
            ):
                raise ValueError("failed to observe eight active requests and ninth waiting")
            # Pinned scheduler may clamp or reject one token beyond its effective ceiling.
            over = [request("too-long", rows[0]["input_ids"], budget + 1)]
            ospec = schedule(over, args.seed, 0)
            ex.save_probe_set(dest / "over-limit", over, ospec)
            with (dest / "over-limit" / "events.jsonl").open("xb") as raw:
                invalid = client.replay(base, over, ospec, save=raw)[0]
            error = invalid.get("error", "")
            rejected = "HTTP 400" in error and any(
                word in error.lower() for word in ("length", "context", "token", "exceed")
            )
            clamped = (
                len(invalid.get("ids", [])) == budget
                and invalid.get("finish", {}).get("type") == "length"
            )
            if not rejected and not clamped:
                raise ValueError(f"invalid or unclassified over-limit response: {error}")
            if not (dest / "server" / "server-capacity.json").is_file():
                raise ValueError("missing validated server capacity evidence")
        return dict(
            max_active=max(active),
            ninth_queued=True,
            eos_id=e["ids"][-1],
            effective_limit=limit,
            over_limit="rejected" if rejected else "clamped",
        )

    return gate_run(args, "load", configs, one)


def correctness(args, root, meta, configs):
    rows = ex.corpus(root, "sharegpt")
    eligible = [r for r in rows if len(r["input_ids"]) <= min(2048, meta["context_limit"] - 512)]
    if len(eligible) < 32:
        raise ValueError("fewer than 32 eligible correctness probes")
    probes = [
        {**r, "id": f"probe-{i}", "budget": 160 if i % 2 else 512} for i, r in enumerate(eligible[:32])
    ]
    probe_sources = {r["id"] for r in eligible[:32]}
    others = sorted(
        (
            r
            for r in rows
            if r["id"] not in probe_sources and len(r["input_ids"]) <= meta["context_limit"] - 193
        ),
        key=lambda r: len(r["input_ids"]),
    )
    bg = [
        {**r, "id": f"bg-{i}", "budget": 33 if i % 2 else 193}
        for i, r in enumerate(others[:8] + others[-8:])
    ]
    base_spec = ex.probe_specs(probes, args.seed)
    refs = {}
    run_root = None

    def one(config, dest):
        nonlocal run_root
        run_root = dest.parent
        mode, w, g, n = config
        ex.save_probe_set(dest / "reference", probes, base_spec)
        with ex.service(args, mode, dest / "reference-server", w, g, admission=n) as base:
            reference = ex.measure(base, probes, base_spec, dest / "reference", concurrency=1)
        refs[config_key(*config)] = reference
        observations, invalid = [], []
        for rep in range(args.repeats):
            attempt = dest / f"repeat-{rep + 1}"
            with ex.service(args, mode, attempt / "server", w, g, admission=n) as base:
                for concurrency in sorted({1, 4, 8, n}):
                    backgrounds = (bg[:8] if n == 16 else bg) if concurrency > 1 else []
                    subset = probes + backgrounds
                    specs = base_spec[:] + (schedule(backgrounds, args.seed, 0) if backgrounds else [])
                    random.Random(args.seed + rep * 37 + concurrency).shuffle(specs)
                    cell = attempt / f"c{concurrency}"
                    ex.save_probe_set(cell, subset, specs)
                    events, loads = monitored(base, subset, specs, cell, concurrency=concurrency)
                    peak = max((s["running"] for s in loads), default=0)
                    if peak != concurrency:
                        invalid.append(
                            f"{cell.name}: sampled active requests {peak}, expected {concurrency}"
                        )
                    comp = compare(reference, [r for r in events if r["id"].startswith("probe-")])
                    if mode not in ("fast", "global"):
                        for r in events:
                            windows = r["meta"]["llm42_num_verification_windows"]
                            if (not r["det"] and windows) or (
                                r["det"]
                                and r["id"].startswith("probe-")
                                and int(r["id"].split("-")[-1]) % 2
                                and windows < 2
                            ):
                                invalid.append(f"{cell.name}/{r['id']}: verifier windows={windows}")
                    write_json(cell / "comparison.json", comp)
                    observations.append(
                        dict(repeat=rep + 1, concurrency=concurrency, sampled_max_active=peak, **comp)
                    )
        total = sum(o["expected"] for o in observations)
        matches = sum(o["matches"] for o in observations)
        write_json(
            dest / "comparisons.json",
            dict(matches=matches, expected=total, observations=observations, dispatch_errors=invalid),
        )
        if invalid or mode in PROJECT and matches != total:
            raise ValueError(f"{matches}/{total} exact; {len(invalid)} dispatch violations")
        return dict(
            matches=matches, expected=total, restarts=args.repeats, observed_variation=matches != total
        )

    try:
        path = gate_run(args, "correctness", configs, one, meta)
    finally:
        # Each run keeps same-mode single-request references; cross-mode ID differences
        # describe actual outputs and do not count towards within-mode reproducibility.
        if refs:
            names = sorted(refs)
            result = {
                f"{a} / {b}": compare(refs[a], refs[b]) for a, b in itertools.combinations(names, 2)
            }
            write_json(run_root / "cross-mode.json", result)
    return path


def validate_audit(directory, cases, records, n_layers=94):
    by_id = {r["id"]: r for r in records}
    if set(by_id) != {c["rid"] for c in cases}:
        raise ValueError("missing native audit response")
    signatures = {}
    for rank in range(8):
        events = ex.read_events(directory / f"kv-independent-rank-{rank}.jsonl")
        group = defaultdict(list)
        for event in events:
            if event["rank"] != rank or event["passed"] is not True:
                raise ValueError(f"failed independent audit on rank {rank}: {event['kind']}")
            group[event["rid"]].append(event)
        if group.keys() != by_id.keys():
            raise ValueError(f"missing or unexpected audit case on rank {rank}")
        for c in cases:
            rid, fault, ids = c["rid"], c["fault"], c["reference_ids"]
            trace = group[rid]
            kinds = [r["kind"] for r in trace]
            if (
                kinds[:2] != ["isolation", "prefill"]
                or kinds[-1] != "finish"
                or kinds.count("finish") != 1
                or any(r["fault"] != fault for r in trace)
            ):
                raise ValueError(f"incomplete audit lifecycle {rank}/{rid}")
            windows = [r for r in trace if r["kind"] == "window"]
            if (
                not windows
                or trace[-1]["output_ids"] != ids
                or trace[-1]["finish_reason"] != by_id[rid]["finish"]
            ):
                raise ValueError(f"inconsistent auditor/native terminal {rank}/{rid}")
            pos = 1
            for r in windows:
                retain = r["retained"]
                if (
                    r["cursor"] != pos
                    or retain < 1
                    or r["request_row"] == r["reference_row"]
                    or set(r["actual_slots"]) & set(r["reference_slots"])
                    or r["actual_ids"] != ids[pos : pos + retain]
                    or r["reference_ids"] != r["actual_ids"]
                    or r["logits_sha256"] != r["reference_logits_sha256"]
                    or set(r["layers"]) != {str(i) for i in range(n_layers)}
                ):
                    raise ValueError(f"KV reference coverage differs at {rank}/{rid}/{pos}")
                for layer in r["layers"].values():
                    for t in ("k", "v"):
                        a, b = layer[t]
                        if len(a) != 64 or a != b:
                            raise ValueError(f"independent {t} digest differs on rank {rank}")
                pos += retain
            if pos != len(ids):
                raise ValueError("independent windows did not cover final output")
            injections = [r for r in trace if r["kind"] == "injection"]
            if fault != "none":
                at = c["position"]
                hit = [r for r in windows if r["cursor"] + r["retained"] - 1 == at and r["corrected"]]
                if (
                    len(injections) != 1
                    or injections[0]["position"] != at
                    or not hit
                    or not hit[0]["injected"]
                ):
                    raise ValueError("requested candidate fault was not corrected at its position")
                if fault in ("first", "middle", "last") and hit[0]["cursor"] != 1:
                    raise ValueError(
                        "fault did not hit its planned position in the first verifier window"
                    )
                if fault in ("first", "middle") and not hit[0]["released_slots"]:
                    raise ValueError("no net rewind in forced nonterminal rollback")
                if fault != "true-eos":
                    if not any(
                        r["kind"] == "next"
                        and r["cursor"] == at + 1
                        and r["next_input"] == ids[at]
                        and r["actual_id"] == r["reference_id"]
                        and r["logits_sha256"] == r["reference_logits_sha256"]
                        for r in trace
                    ):
                        raise ValueError("corrected next step was not independently verified")
                if (
                    fault in ("first", "middle", "last")
                    and len([r for r in windows if r["cursor"] > at]) < 2
                ):
                    raise ValueError("fewer than two follow-up windows after injection")
                if not any(
                    r["kind"] == "release"
                    and r["observed_slots"] == hit[0]["released_slots"]
                    and r["released_count"] == len(hit[0]["released_slots"])
                    and r["reusable"]
                    and not r["live_alias"]
                    for r in trace
                ):
                    raise ValueError("release/reuse record missing")
                if fault == "last" and hit[0]["released_slots"]:
                    raise ValueError("last-position probe did not exercise a zero-net correction")
            elif injections:
                raise ValueError("injected into unperturbed control")
            signature = [(r["cursor"], r["retained"], r["corrected"]) for r in windows]
            if rid in signatures and signatures[rid] != signature:
                raise ValueError("TP ranks disagree on decisions")
            signatures[rid] = signature
    return {rid: len(s) for rid, s in signatures.items()}


def audit(args, meta, configs):
    tokenizer = ex.load_tokenizer(args.model)
    prompts = eos_prompts(tokenizer)
    eos = stop_ids(args)
    fixed = tokenizer.apply_chat_template(
        [{"role": "user", "content": "List every integer from 1 to 500 in order, separated by commas."}],
        tokenize=True,
        add_generation_prompt=True,
    )

    def one(config, dest):
        mode, w, g, n = config
        cases, rows, specs, reference = [], [], [], []
        with ex.service(args, mode, dest / "reference-server", w, g, admission=n) as base:
            natural_prompt, natural = natural_reference(
                base, prompts, eos, dest / "choose-natural", args.seed, w
            )
            for fault in FAULTS:
                rid = "infra42-audit-" + fault
                natural_stop = fault in ("true-eos", "false-eos")
                row = request(
                    rid, natural_prompt if natural_stop else fixed, 384 if natural_stop else 3 * w + 2
                )
                spec = schedule([row], args.seed, 1, natural=natural_stop)
                directory = dest / "clean" / fault
                ex.save_probe_set(directory, [row], spec)
                result = ex.measure(base, [row], spec, directory, concurrency=1)[0]
                ids = result["ids"]
                if natural_stop and (ids != natural["ids"] or result["finish"] != natural["finish"]):
                    raise ValueError("natural EOS clean reference varied")
                if fault == "false-eos":
                    pos = next((i for i, x in enumerate(ids[1:-1], 1) if x not in eos), None)
                    if pos is None:
                        raise ValueError(
                            "natural reference needs a nonterminal decode token for false EOS"
                        )
                else:
                    pos = {
                        "first": 1,
                        "middle": 1 + w // 2,
                        "last": w,
                        "true-eos": len(ids) - 1,
                        "none": 0,
                    }[fault]
                cases.append(
                    dict(
                        rid=rid,
                        fault=fault,
                        prompt_ids=row["input_ids"],
                        reference_ids=ids,
                        position=pos,
                        eos_ids=sorted(eos),
                    )
                )
                rows.append(row)
                specs.extend(spec)
                reference.append(result)
        plan = dest / "cases.json"
        write_json(plan, {"cases": cases})
        ex.save_probe_set(dest / "injected", rows, specs)
        with ex.service(
            args, mode, dest / "server", w, g, admission=n, audit=True, audit_plan=plan.resolve()
        ) as base:
            measured = ex.measure(base, rows, specs, dest / "injected", concurrency=1)
        check = ex.compare(reference, measured)
        write_json(dest / "native-comparison.json", check)
        if check["errors"]:
            raise ValueError("native final output or reason differs from clean run")
        windows = validate_audit(dest / "server" / "kv-audit", cases, measured)
        return dict(
            ranks=list(range(8)), layers=94, windows=windows, source_plan_sha256=ex.file_hash(plan)
        )

    return gate_run(args, "audit", configs, one, meta)


def verify(args):
    configs = list(configurations(args, args.audit_kv))
    if not configs:
        raise ValueError("shape not included in the Qwen protocol")
    if args.dry_run:
        return preview(
            args,
            configs,
            suite=args.suite,
            stage="audit" if args.audit_kv else "correctness",
            repeats=args.repeats,
            probes=list(FAULTS) if args.audit_kv else 32,
        )
    root, meta = ex.open_trace(args)
    if args.audit_kv:
        return audit(args, meta, configs)
    return correctness(args, root, meta, configs)


def pair_key(row):
    # Shape-free fast/global baselines match only an identical workload and repeat.
    return (
        row["comparison_identity"],
        row["repeat"],
        row["dataset"],
        row["ratio"],
        row["qps"],
        row["admission"],
        row["pattern"],
        row.get("trace_sha256"),
    )


def paired_ratio(row, references, baseline_mode):
    candidates = references.get((pair_key(row), baseline_mode), [])
    if baseline_mode in ("upstream-dvr", "upstream-fill"):
        candidates = [c for c in candidates if c["w"] == row["w"] and c["g"] == row["g"]]
    own = [r for r in candidates if r["run"] == row["run"]]
    candidates = own or candidates
    if row["status"] != "ok" or not candidates:
        return {"status": "unmatched"}
    if len(candidates) != 1:
        return {"status": "ambiguous", "candidates": [r["run"] for r in candidates]}
    baseline = candidates[0]
    if baseline["status"] != "ok" or baseline["metrics"]["output_tok_s"] <= 0:
        return {"status": "baseline failed"}
    return dict(
        status="paired",
        run=baseline["run"],
        ratio=row["metrics"]["output_tok_s"] / baseline["metrics"]["output_tok_s"],
    )


def report_runs(plans):
    output, by_run, references = {}, {}, defaultdict(list)
    for root, plan in plans.items():
        ident = plan["identity"]
        if plan["kind"] != "gpu-benchmark":
            statuses = {}
            if plan["kind"] not in ("qwen-load", "qwen-correctness", "qwen-audit"):
                raise ValueError(f"unknown Qwen GPU plan {plan['kind']}")
            section = ["", f"## {root.name}", ""]
            for cfg in plan["configs"]:
                f = root / cfg / "gate.json"
                rec = ex.read_json(f) if f.is_file() else {"status": "not run"}
                if rec.get("status") == "ok" and (
                    rec.get("gate_identity") != plan["gate_identity"] or rec.get("config") != cfg
                ):
                    rec = {"status": "failed", "error": "gate identity differs"}
                statuses[cfg] = rec
                summary = rec.get("summary", {})
                matches = (
                    f", exact IDs and finish {summary['matches']}/{summary['expected']}"
                    if "matches" in summary
                    else ""
                )
                section.append(f"- {cfg}: {rec['status']}{matches} {rec.get('error', '')}")
            cross = root / "cross-mode.json"
            output[root] = (
                dict(
                    run=root.name,
                    kind=plan["kind"],
                    configs=statuses,
                    cross_mode=ex.read_json(cross) if cross.is_file() else None,
                ),
                section,
                any(r["status"] != "ok" for r in statuses.values()),
            )
            continue
        key = ex.fingerprint(plan)
        # CUDA-event runs have a different cost and cannot supply or consume primary baselines.
        comparison_identity = ex.fingerprint(
            {
                **{k: v for k, v in ident.items() if k not in ("gates", "blocked", "repeats", "suite")},
                "profile_events": ident["suite"] == "qwen-profile",
            }
        )
        rows = []
        for cell in plan["cells"]:
            directory = root / ex.cell_id(cell)
            row = {**cell, "run": root.name, "comparison_identity": comparison_identity}
            try:
                metrics, trace_hash = ex.rebuild_cell(directory, cell, key, ident["trace"])
                row.update(status="ok", metrics=metrics, trace_sha256=trace_hash)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                row.update(status="failed", error=str(exc))
                result_path = directory / "result.json"
                if result_path.exists():
                    raw = ex.read_json(result_path)
                    row["status"] = raw["status"] if raw.get("status") == "blocked" else "failed"
                    attempt = directory / raw.get("attempt", "")
                    if (attempt / "schedule.json").is_file():
                        row["planned_requests"] = len(ex.read_json(attempt / "schedule.json"))
                    if raw.get("status") == "failed" and (attempt / "events.jsonl").is_file():
                        rec = []
                        bad_records = []
                        with (attempt / "events.jsonl").open("rb") as fp:
                            for line_no, line in enumerate(fp, 1):
                                try:
                                    r = json.loads(line)
                                    if not isinstance(r, dict) or "status" not in r or "id" not in r:
                                        raise ValueError("missing status or ID")
                                    rec.append(r)
                                except (UnicodeError, ValueError):
                                    bad_records.append(line_no)
                        row["invalid_event_lines"] = bad_records
                        row["returned_requests"] = len(rec)
                        row["failed_requests"] = sum(r["status"] != "ok" for r in rec)
                        row["request_errors"] = [
                            {"id": r["id"], "error": r.get("error")} for r in rec if r["status"] != "ok"
                        ]
                        row["completed_latency"] = latencies([r for r in rec if r["status"] == "ok"])
                    if raw.get("status") == "failed" and (attempt / "loads.json").exists():
                        row["queue_evidence"] = str((attempt / "loads.json").relative_to(root))
                        row["server_load"] = server_load(ex.read_json(attempt / "loads.json"))
            rows.append(row)
            if cell["mode"] in ("fast", "global", "upstream-dvr", "upstream-fill"):
                references[(pair_key(row), cell["mode"])].append(row)
        by_run[root] = rows

    for root, rows in by_run.items():
        groups = defaultdict(list)
        for row in rows:
            row["pairs"] = {
                m: paired_ratio(row, references, m)
                for m in ("fast", "global", "upstream-dvr", "upstream-fill")
            }
            groups[
                tuple(
                    row[k] for k in ("dataset", "ratio", "qps", "admission", "pattern", "mode", "w", "g")
                )
            ].append(row)
        section = [
            "",
            f"## {root.name}",
            "",
            "Ratios are paired within each repeat. Fast and global use their matching shape-free baselines.",
            "",
            "| Workload | Deterministic | QPS | C | Arrival | Mode | W/G | OK / planned | Output tok/s | × fast | × global | Full groups |",
            "|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|",
        ]
        summaries = []
        for group, entries in groups.items():
            ds, frac, qps, n, pattern, mode, w, g = group
            ok = [r for r in entries if r["status"] == "ok"]
            summary = {
                k: entries[0][k]
                for k in ("dataset", "ratio", "qps", "admission", "pattern", "mode", "w", "g")
            }
            summary.update(
                planned=len(entries), ok=len(ok), output_tok_s=ex.median_metric(entries, "output_tok_s")
            )
            for m in ("fast", "global", "upstream-dvr", "upstream-fill"):
                ratios = [r["pairs"][m]["ratio"] for r in ok if r["pairs"][m]["status"] == "paired"]
                summary["ratio_vs_" + m] = median(ratios) if len(ratios) == len(entries) else None
            summary["full_groups"] = ex.median_metric(entries, "group", "verify_full_groups")
            for metric in (
                "total_tok_s",
                "request_s",
                "actual_submission_qps",
                "real_position_fraction",
            ):
                summary[metric] = ex.median_metric(entries, metric)
            summary["median_rollback"] = {
                key: ex.median_metric(entries, "rollback", key)
                for key in sorted({k for r in ok for k in r["metrics"].get("rollback", {})})
            }
            summary["median_group"] = {
                key: ex.median_metric(entries, "group", key)
                for key in sorted({k for r in ok for k in r["metrics"]["group"]})
            }
            summary["rollback_availability"] = (
                "not applicable"
                if mode in ("fast", "global")
                else "native counters only"
                if mode == "upstream-dvr"
                else "project counters"
            )
            summary["median_dispatch_lag_s"] = {
                q: ex.median_metric(entries, "client_dispatch_lag_s", q) for q in ("p50", "p95", "p99")
            }
            summary["full_group_coverage"] = (
                "unreachable"
                if n < g
                else "unobserved"
                if summary["full_groups"] is None
                else "observed"
                if any(r["metrics"]["group"].get("verify_full_groups", 0) > 0 for r in ok)
                else "no hits"
            )
            summary["median_latency"] = {
                cohort: {
                    measure: {
                        q: ex.median_metric(entries, "latency", cohort, measure, q)
                        for q in ("p50", "p95", "p99")
                    }
                    for measure in (
                        "ttft_s",
                        "e2e_s",
                        "visible_block_interval_s",
                        "tokens_per_block",
                        "server_queue_s",
                    )
                }
                for cohort in ("all", "deterministic", "ordinary")
            }
            summaries.append(summary)
            section.append(
                f"| {ds} | {frac:g} | {qps or 'offline'} | {n} | {pattern} | {mode} | {w}/{g} | "
                f"{len(ok)}/{len(entries)} | {ex.display(summary['output_tok_s'])} | "
                f"{ex.display(summary['ratio_vs_fast'])} | {ex.display(summary['ratio_vs_global'])} | "
                f"{ex.display(summary['full_groups'])} ({summary['full_group_coverage']}) |"
            )
        output[root] = (
            dict(
                run=root.name,
                kind="gpu-benchmark",
                suite=plans[root]["identity"]["suite"],
                gates=plans[root]["identity"].get("gates", {}),
                cells=rows,
                aggregates=summaries,
            ),
            section,
            any(row["status"] != "ok" for row in rows),
        )
    return output
