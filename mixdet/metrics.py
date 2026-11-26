"""Measurement from one final response per request and one scheduler per TP group."""

import math

NATIVE = ("llm42_num_verification_windows", "llm42_num_rollbacks", "llm42_tokens_rolled_back")
PROJECT = ("llm42_discarded_candidates", "llm42_corrected_tokens", "llm42_decode_tokens")


def quantiles(values):
    vals = sorted(values)
    if not vals:
        return None

    def interp(q):
        x = q * (len(vals) - 1)
        a, b = math.floor(x), math.ceil(x)
        return vals[a] + (vals[b] - vals[a]) * (x - a)

    return {f"p{q}": interp(q / 100) for q in (50, 95, 99)}


def distinct(records):
    indexed = {r["id"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate request ID in results")
    return indexed


def server_load(samples):
    return {
        "samples": len(samples),
        "max_active": max((s["running"] for s in samples), default=None),
        "max_waiting": max((s["waiting"] for s in samples), default=None),
        "waiting": quantiles(s["waiting"] for s in samples),
    }


def check_responses(records, specs):
    indexed = distinct(records)
    expected = distinct(specs)
    if indexed.keys() != expected.keys():
        raise ValueError(
            f"missing={sorted(expected.keys() - indexed.keys())[:8]}, unexpected={sorted(indexed.keys() - expected.keys())[:8]}"
        )
    failures = [r for r in records if r["status"] != "ok"]
    if failures:
        raise ValueError(
            f"{len(failures)} requests failed; {failures[0]['id']}: {failures[0].get('error')}"
        )
    for r in records:
        s = expected[r["id"]]
        if "budget" in s:
            n = len(r["ids"])
            kind = r["finish"]["type"]
            if (
                kind not in ("length", "stop")
                or not 0 < n <= s["budget"]
                or (kind == "length" and n != s["budget"])
                or (s["ignore_eos"] and kind != "length")
            ):
                raise ValueError(f"{r['id']}: final IDs or finish reason violate generation budget")


def compare(reference, observed):
    want, got = distinct(reference), distinct(observed)
    errors = []
    for rid in sorted(want.keys() | got.keys()):
        a, b = want.get(rid), got.get(rid)
        if not a or not b or a["status"] != "ok" or b["status"] != "ok":
            errors.append({"id": rid, "issue": "missing/failed request"})
            continue
        x, y = a["ids"], b["ids"]
        if x != y or a["finish"] != b["finish"]:
            index = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            errors.append(
                {
                    "id": rid,
                    "first_difference": index if x != y else None,
                    "length_difference": len(y) - len(x),
                    "finish_equal": a["finish"] == b["finish"],
                }
            )
    matches = len(want) - sum(e["id"] in want for e in errors)
    return {"expected": len(want), "matches": matches, "errors": errors}


def latencies(records):
    return {
        "count": len(records),
        "ttft_s": quantiles(r["chunks"][0][0] - r["sent_s"] for r in records),
        "e2e_s": quantiles(r["end_s"] - r["sent_s"] for r in records),
        "visible_block_interval_s": quantiles(
            b[0] - a[0] for r in records for a, b in zip(r["chunks"], r["chunks"][1:])
        ),
        "tokens_per_block": quantiles(n for r in records for _, n in r["chunks"]),
        "server_queue_s": quantiles(
            r["meta"]["queue_time"]
            for r in records
            if isinstance(r["meta"].get("queue_time"), (int, float))
        ),
    }


def summarize(records, specs, mode, counters, g, w, qps=None):
    check_responses(records, specs)
    span = max(r["end_s"] for r in records) - min(r["sent_s"] for r in records)
    if span <= 0:
        raise ValueError("nonpositive measurement interval")
    inputs = sum(r["input_tokens"] for r in records)
    outputs = sum(len(r["ids"]) for r in records)
    summaries = {
        name: latencies(sub)
        for name, sub in (
            ("all", records),
            ("deterministic", [r for r in records if r["det"]]),
            ("ordinary", [r for r in records if not r["det"]]),
        )
    }
    rate = len(records) / span
    det_records = [r for r in records if r["det"]]
    det_output = sum(len(r["ids"]) for r in det_records)
    send_span = max(r["sent_s"] for r in records) - min(r["sent_s"] for r in records)
    out = {
        "requests": len(records),
        "input_tokens": inputs,
        "output_tokens": outputs,
        "wall_s": span,
        "output_tok_s": outputs / span,
        "total_tok_s": (inputs + outputs) / span,
        "request_s": rate,
        "actual_submission_qps": (len(records) - 1) / send_span if send_span else None,
        "target_qps": qps,
        "below_95pct_offered_rate": rate < 0.95 * qps if qps else None,
        "client_dispatch_lag_s": quantiles(r["sent_s"] - r["target_s"] for r in records)
        if qps
        else None,
        "latency": summaries,
        "group": counters,
    }
    if mode in ("fast", "global"):
        return out
    project = mode in ("upstream-fill", "ready-only")
    keys = NATIVE + (PROJECT if project else ())
    totals = {}
    for key in keys:
        if any(type(r["meta"].get(key)) is not int or r["meta"][key] < 0 for r in records):
            raise ValueError(f"missing/invalid request counter {key}")
        totals[key] = sum(r["meta"][key] for r in records)
    if any(r["meta"][NATIVE[0]] for r in records if not r["det"]):
        raise ValueError("ordinary request entered verifier")
    net = totals[NATIVE[2]]
    out["rollback"] = {
        **totals,
        "net_per_committed": net / outputs,
        "det_requests": len(det_records),
        "det_output_tokens": det_output,
        "net_per_det_output": net / det_output if det_output else None,
        "rollbacks_per_det_request": totals[NATIVE[1]] / len(det_records) if det_records else None,
        "counted_rollback_window_fraction": totals[NATIVE[1]] / totals[NATIVE[0]]
        if totals[NATIVE[0]]
        else None,
        # The clean worker counts a correction only when at least one token is rewound.
        "mismatch_fraction": None,
        "extra_decode_tokens": None,
    }
    for key in ("verify_forward_passes", "verify_total_tokens"):
        if key not in counters:
            raise ValueError(f"missing instance counter {key}")
    passes = counters["verify_forward_passes"]
    if not any(r["det"] for r in records) and passes:
        raise ValueError("verifier ran at zero deterministic traffic")
    out["real_position_fraction"] = (
        counters["verify_total_tokens"] / (passes * g * w) if passes else None
    )
    if project:
        if "verify_full_groups" in counters:
            if (
                counters["verify_full_groups"] > passes
                or counters["verify_ready_rows"] + counters["verify_partial_rows"]
                != counters["verify_total_reqs"]
                or counters["verify_total_reqs"] + counters["verify_dummy_rows"] != passes * g
            ):
                raise ValueError("real, partial or full-group row counters do not balance")
        nwin, ncorrect, ndiscard, ndec = (
            totals[k] for k in (NATIVE[0], PROJECT[1], PROJECT[0], PROJECT[2])
        )
        if ndiscard - ncorrect != net or ncorrect != totals[NATIVE[1]]:
            raise ValueError("inconsistent correction or net rollback accounting")
        if (
            counters["verify_total_tokens"]
            + counters["verify_padding_tokens"]
            + w * counters["verify_dummy_rows"]
            != passes * g * w
        ):
            raise ValueError("verification shape accounting does not balance")
        out["rollback"].update(
            mismatch_fraction=ncorrect / nwin if nwin else None,
            net_per_decode=net / ndec if ndec else None,
        )
        eligible = [r for r in det_records if r["meta"].get("total_retractions") == 0]
        extra = sum(r["meta"][PROJECT[2]] - (len(r["ids"]) - 1) for r in eligible)
        if any(r["meta"][PROJECT[2]] < len(r["ids"]) - 1 for r in eligible):
            raise ValueError("decode-token accounting below irreducible generation work")
        retractions = [r["meta"].get("total_retractions") for r in det_records]
        out["rollback"].update(
            extra_decode_tokens=extra if eligible else None,
            extra_decode_eligible_requests=len(eligible),
            extra_decode_eligible_output_tokens=sum(len(r["ids"]) for r in eligible),
            deterministic_retractions=sum(retractions)
            if all(type(n) is int for n in retractions)
            else None,
        )
    return out
