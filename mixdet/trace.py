"""Frozen model-specific inputs and arrival schedules. No model is loaded."""

import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path
from .profiles import write_json


DATASET = "anon8231489123/ShareGPT_Vicuna_unfiltered"
REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
FILE_HASH = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
SIZES = {"quick": 128, "full": 4096}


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


def make_inputs(tokenizer, source, count, seed):
    # A shuffled permutation filtered for eligibility is a sample without replacement.
    order = list(range(len(source)))
    random.Random(seed).shuffle(order)
    selected = []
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
        budget = len(tokenizer.encode(answer, add_special_tokens=False))
        if ids and budget and len(ids) + budget <= 8192:
            selected.append(
                {"id": f"chat-{index}", "source_index": index, "input_ids": list(ids), "budget": budget}
            )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} eligible conversations, expected {count}")
    rng = random.Random(seed)
    vocab = normal_ids(tokenizer)
    synthetic = (
        {"id": f"synth-{i}", "input_ids": rng.choices(vocab, k=2048), "budget": 256}
        for i in range(count)
    )
    return {"sharegpt": selected, "synthetic": synthetic}


def trace_path(args):
    return Path(args.trace_root) / args.model / f"s{args.seed}-n{SIZES[args.size]}"


def open_trace(args):
    from .profiles import load_profile

    dest = trace_path(args)
    meta = read_json(dest / "manifest.json")
    if (meta["version"], meta["revision"], meta["data_sha256"], meta["count"], meta["seed"]) != (
        1,
        load_profile(args.model)["revision"],
        FILE_HASH,
        SIZES[args.size],
        args.seed,
    ):
        raise ValueError(f"trace identity differs at {dest}")
    for name in ("sharegpt", "synthetic"):
        if file_hash(dest / f"{name}.jsonl") != meta["sha256"][name]:
            raise ValueError(f"{name} trace checksum mismatch")
    return dest, meta


def trace_command(args):
    from .profiles import load_profile

    dest = trace_path(args)
    if dest.exists():
        open_trace(args)
        print(dest)
        return
    path = source_file(args.dataset_file)
    tokenizer = load_tokenizer(args.model)
    count = SIZES[args.size]
    inputs = make_inputs(tokenizer, read_json(path), count, args.seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".trace-", dir=dest.parent))
    try:
        sums = {}
        for name, records in inputs.items():
            corpus = tmp / f"{name}.jsonl"
            with corpus.open("wb") as out:
                out.writelines(encoded(row) for row in records)
            sums[name] = file_hash(corpus)
        write_json(
            tmp / "manifest.json",
            {
                "version": 1,
                "model": args.model,
                "revision": load_profile(args.model)["revision"],
                "template_sha256": fingerprint(tokenizer.get_chat_template()),
                "dataset": DATASET,
                "dataset_revision": REVISION,
                "data_sha256": FILE_HASH,
                "dataset_file": FILENAME,
                "count": count,
                "seed": args.seed,
                "sha256": sums,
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
