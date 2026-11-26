"""Read native per-TP allocation logs and measure GPU memory during load probes."""
import csv
import json
import re
import subprocess
import threading
from contextlib import contextmanager

from .profiles import write_json


RANK = re.compile(r"\bTP(\d+)\]")
WEIGHT = re.compile(r"Load weight end\..*?type=(\w+), dtype=([\w.]+), avail mem=([\d.]+) GB, mem usage=([\d.]+) GB")
KV = re.compile(r"KV Cache is allocated\. #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB")
GRAPH = re.compile(r"Capture cuda graph end\..*?mem usage=([-\d.]+) GB\. avail mem=([\d.]+) GB")
POOL = re.compile(r"FixedSizeVerificationPool initialized: fixed_size=(\d+), window_size=(\d+), "
                  r"dummy_cache_slots=(\d+), padding_cache_slots=(\d+), dummy_pool_indices=(\[[\d, ]*\])")


def capacity_evidence(info, spec, lines):
    options = spec["settings"]
    ranks = {i: {} for i in range(options["tp_size"])}
    captured = []
    problems = []
    for line in lines:
        if "Falling back to variable-size batches" in line:
            problems.append("Upstream verifier fell back to a variable group")
        prefix = RANK.search(line)
        if not prefix or int(prefix[1]) not in ranks:
            continue
        rank = int(prefix[1])
        row = ranks[rank]
        if match := WEIGHT.search(line):
            row.update(model=match[1], dtype=match[2], free_after_load_gib=float(match[3]),
                       weight_load_delta_gib=float(match[4]))
        elif match := KV.search(line):
            row.update(token_capacity=int(match[1]), k_gib=float(match[2]), v_gib=float(match[3]))
        elif match := GRAPH.search(line):
            row.update(graph_gib=float(match[1]), free_after_capture_gib=float(match[2]))
        elif match := POOL.search(line):
            row.update(group=int(match[1]), window=int(match[2]), dummy_slots=int(match[3]),
                       padding_slots=int(match[4]), reserved_rows=json.loads(match[5]))
        elif match := re.search(r"Capture cuda graph bs (\[[\d, ]+\])", line):
            captured = json.loads(match[1])
    states = info.get("internal_states", [])
    state = states[0] if len(states) == 1 else {}
    physical = state.get("effective_max_running_requests_per_dp")
    cap = state.get("pp_max_micro_batch_size")
    target = options["max_total_tokens"]
    memory = state.get("memory_usage", {})
    if physical != options["max_running_requests"] or cap != options["pp_max_micro_batch_size"]:
        problems.append("Scheduler physical rows or PP admission differ from the launch")
    if memory.get("token_capacity") != target:
        problems.append(f"Scheduler allocation differs from {target} requested KV slots")
    if not captured or max(captured) != options["cuda_graph_max_bs"]:
        problems.append("Missing or inconsistent native CUDA graph capture sizes")
    group = options.get("llm42_verify_batch_size", 0)
    window = options.get("llm42_window_size", 0)
    for rank, row in ranks.items():
        if (row.get("model") != "Qwen3MoeForCausalLM" or row.get("dtype") != "torch.bfloat16"
                or row.get("token_capacity") != target or "graph_gib" not in row):
            problems.append(f"Rank {rank}: missing or incorrect weight, KV or graph allocation")
        reserved = row.get("reserved_rows", [])
        if group and (row.get("group") != group or row.get("window") != window
                      or row.get("dummy_slots") != group * window
                      or row.get("padding_slots") != group * (window - 1)
                      or len(set(reserved)) != group or len(reserved) != group
                      or any(i < 0 or i >= options["max_running_requests"] for i in reserved)):
            problems.append(f"Rank {rank}: fixed verification pool was not established as requested")
        if physical is not None:
            row["rows_after_reservation"] = physical - len(reserved)
        if "token_capacity" in row:
            row["kv_slots_after_reservation"] = row["token_capacity"] - row.get("dummy_slots", 0) - row.get("padding_slots", 0)
    return dict(status="failed" if problems else "passed", problems=problems, ranks=ranks,
                scheduler_memory=memory, physical_rows=physical, admission=cap, requested_kv_slots=target,
                verification_rows=group, window_size=window, captured_decode_batches=captured)


@contextmanager
def sample_memory(path, rank_map):
    """Collect board-wide sampled extrema during the dedicated compatibility run."""
    stopped = threading.Event()
    lock = threading.Lock()
    rank_by_uuid = {row["uuid"].lower(): row["rank"] for row in rank_map}
    samples = {"startup": {}, "serving": {}}
    phase = "startup"
    errors = []

    def sample():
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.free",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10)
        rows = list(csv.reader(raw.splitlines(), skipinitialspace=True))
        if len(rows) != len(rank_map) or {r[0].lower() for r in rows} != rank_by_uuid.keys():
            raise ValueError("GPU memory sample does not cover the prepared CUDA rank map")
        for uuid, used, free in rows:
            rank = rank_by_uuid[uuid.lower()]
            used, free = int(used), int(free)
            record = samples[phase].setdefault(rank, dict(uuid=uuid, samples=0, peak_used_mib=0, min_free_mib=free))
            record.update(samples=record["samples"] + 1, peak_used_mib=max(record["peak_used_mib"], used),
                          min_free_mib=min(record["min_free_mib"], free))

    def tick():
        while not stopped.wait(1):
            try:
                with lock:
                    sample()
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                errors.append(str(error))
                break

    def ready():
        nonlocal phase
        with lock:
            sample()
            phase = "serving"
            sample()

    sample()
    worker = threading.Thread(target=tick, daemon=True)
    worker.start()
    try:
        yield ready
    finally:
        stopped.set()
        worker.join()
        try:
            sample()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            errors.append(str(error))
        write_json(path, dict(interval_seconds=1, source="nvidia-smi board-wide memory (MiB)",
                              phases=samples, errors=errors))
    if errors:
        raise RuntimeError(f"GPU memory sampling failed: {errors[0]}")
