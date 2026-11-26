"""SGLang native /generate HTTP client and strict committed-ID event decoder."""

import asyncio
import json
import math
import time
from urllib.request import urlopen

from .trace import encoded


class Output:
    def __init__(self, rid, delta=True):
        self.rid = rid
        self.delta = delta
        self.ids = []
        self.text = ""
        self.chunks = []
        self.reason = None
        self.terminal_time = None
        self.meta = {}

    def feed(self, obj, at):
        if self.reason is not None:
            raise ValueError("duplicate terminal or data after terminal")
        if not isinstance(obj, dict) or not isinstance(obj.get("meta_info"), dict):
            raise ValueError("native response missing meta_info")
        m = obj.get("meta_info", {})
        if m.get("id") != self.rid:
            raise ValueError("missing or unexpected native request ID")
        reason = m.get("finish_reason")
        if reason is not None and (
            not isinstance(reason, dict) or reason.get("type") not in ("stop", "length")
        ):
            raise ValueError(f"unsuccessful finish: {reason!r}")
        ids = obj.get("output_ids")
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("missing or malformed native output_ids")
        prev = len(self.ids)
        if self.delta:
            self.ids.extend(ids)
        else:
            if ids[:prev] != self.ids:
                raise ValueError("committed cumulative prefix changed")
            self.ids = ids.copy()
        if m.get("completion_tokens") != len(self.ids):
            raise ValueError("completion_tokens does not match native ID sequence")
        if len(self.ids) > prev:
            self.chunks.append([at, len(self.ids) - prev])
        text = obj.get("text", "")
        if not isinstance(text, str) or not text.startswith(self.text):
            raise ValueError("previously emitted text changed")
        if text != self.text and not self.ids:
            raise ValueError("text before first committed token")
        self.text, self.reason, self.meta = text, reason, m
        if reason is not None:
            self.terminal_time = at

    def finish(self):
        if self.reason is None or not self.ids:
            raise ValueError("missing terminal or missing committed IDs")
        return {
            "ids": self.ids,
            "chunks": self.chunks,
            "finish": self.reason,
            "end_s": self.terminal_time,
            "meta": {k: v for k, v in self.meta.items()
                     if k.startswith("llm42_") or k in ("queue_time", "total_retractions")},
        }


async def read_response(response, out, stream, clock):
    if response.status != 200:
        raise RuntimeError(
            f"HTTP {response.status}: {(await response.content.read(512)).decode(errors='replace')}"
        )
    if not stream:
        data = await response.read()
        at = clock()
        out.feed(json.loads(data), at)
        return
    done = False
    # StreamReader iteration yields newline-delimited bytes, including split TCP frames.
    async for line in response.content:
        line = line.rstrip(b"\r\n")
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:") or done:
            raise ValueError("unexpected SSE record")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
        else:
            at = clock()
            out.feed(json.loads(data), at)
    if not done:
        raise ValueError("incomplete SSE stream")


async def replay_async(
    base,
    rows,
    specs,
    *,
    stream=True,
    delta=False,
    concurrency=64,
    online=False,
    timeout=600.0,
    save=None,
):
    import aiohttp

    by_id = {r["id"]: r for r in rows}
    unique = {s["id"] for s in specs}
    if len(unique) != len(specs) or not unique <= by_id.keys():
        raise ValueError("invalid trace request IDs")
    gate = asyncio.Semaphore(concurrency)
    start = time.perf_counter()

    def clock():
        return time.perf_counter() - start

    async def issue(session, spec):
        rid = spec["id"]
        row = by_id[rid]
        scheduled = spec["arrival_s"]
        if scheduled > 0:
            await asyncio.sleep(max(0.0, scheduled - clock()))
        await gate.acquire()
        sent = clock()
        record = {
            "id": rid,
            "sent_s": sent,
            "target_s": scheduled,
            "det": spec["det"],
            "input_tokens": len(row["input_ids"]),
            "budget": spec["budget"],
        }
        try:
            payload = {
                "rid": rid,
                "input_ids": row["input_ids"],
                "stream": stream,
                "sampling_params": {
                    "is_deterministic": spec["det"],
                    "temperature": spec["temperature"],
                    "top_k": -1,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "repetition_penalty": 1.0,
                    "max_new_tokens": spec["budget"],
                    "ignore_eos": spec["ignore_eos"],
                },
            }
            out = Output(rid, delta=delta and stream)
            async with session.post(base + "/generate", json=payload) as response:
                await read_response(response, out, stream, clock)
            record.update(out.finish())
            n = len(record["ids"])
            if n > spec["budget"] or (spec["ignore_eos"] and n != spec["budget"]):
                raise ValueError(f"output length {n} violates budget {spec['budget']}")
            if spec["ignore_eos"] and record["finish"]["type"] != "length":
                raise ValueError("unexpected stop during fixed-budget replay")
            record["status"] = "ok"
        except (aiohttp.ClientError, OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            if "end_s" not in record:
                record["end_s"] = clock()
            gate.release()
        if save is not None:
            save.write(encoded(record))
        return record

    # Open loop sends requests at recorded arrivals independently of earlier completions.
    if online:
        gate = asyncio.Semaphore(len(specs))
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        read_bufsize=1024 * 1024,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as session:
        return await asyncio.gather(*(issue(session, s) for s in specs))


def replay(base, rows, specs, **kwargs):
    return asyncio.run(replay_async(base, rows, specs, **kwargs))


def stats(base):
    with urlopen(base + "/llm42_stats", timeout=30) as response:
        result = json.load(response)
    # All profiles use one data-parallel replica, irrespective of TP size.
    if len(result) != 1:
        raise ValueError(f"expected one logical LLM-42 stats mapping, received {list(result)}")
    values = next(iter(result.values()))
    if not isinstance(values, dict):
        raise ValueError("invalid LLM-42 stats mapping")
    return {k: v for k, v in values.items() if type(v) in (int, float) and math.isfinite(v)}
