"""Frozen model-specific inputs and arrival schedules. No model is loaded."""

import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path
from .profiles import QWEN_MODEL, load_profile, write_json


DATASET = "anon8231489123/ShareGPT_Vicuna_unfiltered"
REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
FILE_HASH = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
SIZES = {"quick": 128, "full": 4096}
QWEN_CORPORA = ("sharegpt", "synthetic_1024_256", "synthetic_4096_1024", "mixed", "pilot", "short_group")


def sample_count(model, size):
    return 2048 if model == QWEN_MODEL and size == "full" else SIZES[size]


def encoded(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def fingerprint(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_tokenizer(model):
    from transformers import AutoTokenizer
    from .profiles import model_path

    return AutoTokenizer.from_pretrained(
        model_path(model), local_files_only=True, trust_remote_code=False
    )


def source_file(override):
    if override:
        path = Path(override)
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(DATASET, FILENAME, repo_type="dataset", revision=REVISION))
    if file_hash(path) != FILE_HASH:
        raise ValueError(f"ShareGPT file hash differs from {REVISION}/{FILENAME}")
    return path


def normal_ids(tokenizer):
    special = set(tokenizer.all_special_ids)
    return sorted(set(tokenizer.get_vocab().values()) - special)


def chat_rows(tokenizer, source, seed, context_limit, *, budget_cap=None, thinking=False):
    # A shuffled permutation filtered for eligibility is a sample without replacement.
    order = list(range(len(source)))
    random.Random(seed).shuffle(order)
    think_suffix = tokenizer.encode("<think>\n", add_special_tokens=False) if thinking else []
    for index in order:
        turns = source[index].get("conversations", [])
        if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
            continue
        question, answer = turns[0].get("value"), turns[1].get("value")
        if (
            not isinstance(question, str)
            or not isinstance(answer, str)
            or not question.strip()
            or not answer.strip()
        ):
            continue
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True
        )
        if thinking and (not think_suffix or list(ids[-len(think_suffix):]) != think_suffix):
            raise ValueError("Pinned Qwen generation template did not emit the thinking prefix")
        budget = len(tokenizer.encode(answer, add_special_tokens=False))
        if budget_cap is not None:
            budget = min(budget, budget_cap)
        if ids and budget and len(ids) + budget <= context_limit:
            yield {"id": f"chat-{index}", "source_index": index, "input_ids": list(ids), "budget": budget}


def make_inputs(tokenizer, source, count, seed):
    from itertools import islice
    selected = list(islice(chat_rows(tokenizer, source, seed, 8192), count))
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} eligible conversations, expected {count}")
    rng = random.Random(seed)
    vocab = normal_ids(tokenizer)
    synthetic = (
        {"id": f"synth-{i}", "input_ids": rng.choices(vocab, k=2048), "budget": 256}
        for i in range(count)
    )
    return {"sharegpt": selected, "synthetic": synthetic}


def qwen_inputs(tokenizer, source, count, seed, context_limit):
    """Calibrate on disjoint prompts with the same short/long mix as the online run."""
    offline, mixed, pilot = [], [], []
    pilot_count = min(count, 256)
    seen = set()
    counts = {"mixed": {"short": 0, "long": 0}, "pilot": {"short": 0, "long": 0}}
    for row in chat_rows(tokenizer, source, seed, context_limit, budget_cap=2048, thinking=True):
        digest = fingerprint(row["input_ids"])
        if digest in seen:
            continue
        if len(offline) < count:
            offline.append(row)
        else:
            length = len(row["input_ids"])
            if 512 < length < 1024:
                continue
            bucket = "short" if length <= 512 else "long"
            if counts["mixed"][bucket] < count // 2:
                cohort, target = "mixed", mixed
            elif counts["pilot"][bucket] < pilot_count // 2:
                cohort, target = "pilot", pilot
            else:
                continue
            counts[cohort][bucket] += 1
            target.append({**row, "stratum": bucket})
        seen.add(digest)
        if len(pilot) == pilot_count and len(mixed) == count:
            break
    if len(offline) != count or len(mixed) != count or len(pilot) != pilot_count:
        raise ValueError(f"Not enough unique eligible ShareGPT prompts: offline={len(offline)}, strata={counts}")
    random.Random(seed + 2).shuffle(mixed)
    random.Random(seed + 3).shuffle(pilot)
    vocab = normal_ids(tokenizer)

    def synthetic(name, num_rows, input_len, budget):
        rng = random.Random(f"{seed}:{name}")
        for index in range(num_rows):
            yield {"id": f"{name}-{index}", "input_ids": rng.choices(vocab, k=input_len), "budget": budget}

    return {
        "sharegpt": offline, "mixed": mixed, "pilot": pilot,
        "synthetic_1024_256": synthetic("synthetic_1024_256", count, 1024, 256),
        "synthetic_4096_1024": synthetic("synthetic_4096_1024", count, 4096, 1024),
        "short_group": synthetic("short_group", min(count // 4, 128), 128, 192),
    }


def trace_path(args):
    base = Path(args.trace_root) / args.model
    if args.model == QWEN_MODEL:
        base /= "v2"
    return base / f"s{args.seed}-n{sample_count(args.model, args.size)}"


def open_trace(args):
    dest = trace_path(args)
    meta = read_json(dest / "manifest.json")
    spec = load_profile(args.model, getattr(args, "profile", None))
    qwen = args.model == QWEN_MODEL
    expected = dict(version=2 if qwen else 1, model=args.model, revision=spec["revision"],
                    data_sha256=FILE_HASH, count=sample_count(args.model, args.size), seed=args.seed)
    if qwen:
        expected.update(profile=spec["profile"], dataset_revision=REVISION,
                        context_limit=spec["settings"]["context_length"] - 2)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"trace identity differs at {dest}")
    for name in QWEN_CORPORA if qwen else ("sharegpt", "synthetic"):
        if file_hash(dest / f"{name}.jsonl") != meta["sha256"][name]:
            raise ValueError(f"{name} trace checksum mismatch")
    return dest, meta


def trace_command(args):
    spec = load_profile(args.model, getattr(args, "profile", None))
    dest = trace_path(args)
    if dest.exists():
        open_trace(args)
        print(dest)
        return
    path = source_file(args.dataset_file)
    tokenizer = load_tokenizer(args.model)
    count = sample_count(args.model, args.size)
    qwen = args.model == QWEN_MODEL
    context_limit = spec["settings"]["context_length"] - 2
    if qwen:
        inputs = qwen_inputs(tokenizer, read_json(path), count, args.seed, context_limit)
    else:
        inputs = make_inputs(tokenizer, read_json(path), count, args.seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".trace-", dir=dest.parent))
    try:
        sums, lengths = {}, {}
        for name, records in inputs.items():
            corpus = tmp / f"{name}.jsonl"
            sizes = []
            with corpus.open("wb") as out:
                for row in records:
                    out.write(encoded(row))
                    if qwen:
                        sizes.append(len(row["input_ids"]))
            sums[name] = file_hash(corpus)
            if qwen:
                sizes.sort()
                lengths[name] = dict(count=len(sizes), min=sizes[0], median=sizes[len(sizes)//2],
                                     max=sizes[-1], mean=sum(sizes)/len(sizes))
        write_json(
            tmp / "manifest.json",
            {
                "version": 2 if qwen else 1,
                "model": args.model,
                "revision": spec["revision"],
                "template_sha256": fingerprint(tokenizer.get_chat_template()),
                "dataset": DATASET,
                "dataset_revision": REVISION,
                "data_sha256": FILE_HASH,
                "dataset_file": FILENAME,
                "count": count,
                "seed": args.seed,
                "sha256": sums,
                **({"profile": spec["profile"], "context_limit": context_limit, "input_lengths": lengths,
                    "online_strata": {"short_max": 512, "long_min": 1024, "each_count": count // 2},
                    "budget_cap": 2048} if qwen else {}),
            },
        )
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(dest)


def corpus(root, name):
    with (root / f"{name}.jsonl").open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def schedule(rows, seed, fraction, rate=None, natural=False):
    """Offsets and nested labels depend only on the frozen corpus and seed."""
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise ValueError("arrival rate must be finite and positive")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(rows) or not 0 <= fraction <= 1 or not rows:
        raise ValueError("invalid trace IDs, count or deterministic fraction")
    ordered = sorted(ids)
    random.Random(seed).shuffle(ordered)
    labels = set(ordered[: round(len(rows) * fraction)])
    arrivals = random.Random(seed + 1)
    t = 0.0
    result = []
    for i, row in enumerate(rows):
        if i and rate is not None:
            t += arrivals.expovariate(rate)
        result.append(
            {
                "id": row["id"],
                "arrival_s": t,
                "det": row["id"] in labels,
                "budget": row["budget"],
                "ignore_eos": not natural,
                "temperature": 0,
            }
        )
    return result
