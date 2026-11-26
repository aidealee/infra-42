"""CPU boundaries for executing the prepared SGLang worker and scheduler methods.

The target model alone supplies scripted token predictions. The project builds
the replay batch, maps its tensor slots, compares predictions and mutates the
request and batch. No model files or CUDA libraries are loaded.
"""

import ast
import importlib
import logging
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch


class ForwardMode(Enum):
    TARGET_LLM42_VERIFY = 1
    DECODE = 2
    EXTEND = 3

    def is_extend(self):
        return self is self.EXTEND

    def is_decode(self):
        return self is self.DECODE

    def is_target_llm42_verify(self):
        return self is self.TARGET_LLM42_VERIFY


class Batch(SimpleNamespace):
    def get_model_worker_batch(self):
        return self


class SamplingBatch:
    @classmethod
    def from_schedule_batch(cls, batch, vocab_size):
        n = len(batch.reqs)
        return SimpleNamespace(
            temperatures=torch.zeros(n, 1),
            top_ks=torch.zeros(n, dtype=torch.int32),
            top_ps=torch.ones(n),
            min_ps=torch.zeros(n),
            sampling_seed=torch.zeros(n, dtype=torch.int32),
            deterministic_indices=torch.ones(n, 1, dtype=torch.int64),
        )


@contextmanager
def engine_modules(source):
    """Keep upstream imports isolated from any globally installed SGLang."""
    modules = {}
    for package in ("sglang", "sglang.srt", "sglang.srt.llm42",
                    "sglang.srt.model_executor", "sglang.srt.managers", "sglang.srt.sampling"):
        value = ModuleType(package)
        value.__path__ = [str(source / "python" / Path(*package.split(".")))]
        modules[package] = value
    dependencies = {
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.managers.utils": {"GenerationBatchResult": SimpleNamespace},
        "sglang.srt.managers.schedule_batch": {"ScheduleBatch": Batch},
        "sglang.srt.sampling.sampling_batch_info": {"SamplingBatchInfo": SamplingBatch},
    }
    for name, bindings in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(bindings)
        modules[name] = module
    with patch.dict(sys.modules, modules):
        worker = importlib.import_module("sglang.srt.llm42.llm42_worker")
        if not Path(worker.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"Wrong LLM-42 worker import: {worker.__file__}")
        yield worker


def scheduler_methods(path, class_name, names, **bindings):
    """Load complete production method bodies without importing the GPU server."""
    parsed = ast.parse(path.read_bytes(), filename=str(path))
    definition = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    methods = [fn for fn in definition.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
               and fn.name in names]
    if {fn.name for fn in methods} != set(names):
        raise ValueError(f"Missing {set(names) - {fn.name for fn in methods}} in {path}")
    definition.body = methods
    definition.bases = []
    definition.decorator_list = []
    parsed.body = [ast.parse("from __future__ import annotations").body[0], definition]
    namespace = {"torch": torch, "logger": logging.getLogger(__name__), **bindings}
    exec(compile(parsed, str(path), "exec"), namespace)
    return namespace[class_name]


class Allocator:
    """Single-page allocator that fails on duplicate releases and tracks ownership."""

    page_size = 1

    def __init__(self, size):
        self.available = set(range(1, size + 1))
        self.live = set()
        self.values = torch.full((size + 1,), -1, dtype=torch.long)

    def alloc(self, count):
        if count > len(self.available):
            return None
        slots = sorted(self.available)[:count]
        self.available.difference_update(slots)
        self.live.update(slots)
        return torch.tensor(slots, dtype=torch.long)

    def free(self, slots):
        ids = slots.tolist()
        if len(set(ids)) != len(ids) or not set(ids) <= self.live:
            raise AssertionError(f"Invalid physical slot release: {ids}")
        self.available.update(ids)
        self.live.difference_update(ids)

    def available_size(self):
        return len(self.available)

    def backup_state(self):
        return self.available.copy(), self.live.copy()

    def restore_state(self, state):
        self.available, self.live = state

    def free_group_begin(self):
        pass

    def free_group_end(self):
        pass

    def clear(self):
        self.available.update(self.live)
        self.live.clear()


class ReqPool:
    def __init__(self, rows=12, context=16):
        self.free_slots = list(range(1, rows + 1))
        self.req_to_token = torch.zeros((rows + 1, context), dtype=torch.int32)

    def alloc(self, reqs):
        if len(reqs) > len(self.free_slots):
            return None
        for req in reqs:
            req.req_pool_idx = self.free_slots.pop(0)
        return [req.req_pool_idx for req in reqs]

    def free(self, req):
        self.free_slots.append(req.req_pool_idx)
        req.req_pool_idx = None

    def clear(self):
        self.free_slots = list(range(1, self.req_to_token.shape[0]))


class Target:
    """Observe physical reads/writes before verify_batch releases its tensors."""

    device = "cpu"

    def __init__(self, predictions):
        self.predictions = predictions
        self.steps = []

    def forward_batch_generation(self, batch):
        inputs = batch.input_ids.tolist()
        slots = batch.out_cache_loc.long()
        from sglang.srt.llm42.service_contract import verification_page_table
        rows = batch.req_to_token_pool.req_to_token[batch.req_pool_indices]
        table = verification_page_table(rows, torch.tensor(batch.prefix_lens),
                                        slots.reshape(len(batch.extend_lens), -1), max(batch.seq_lens.tolist()))
        reads = [
            table[i, start : start + length].long().tolist()
            for i, (start, length) in enumerate(zip(batch.prefix_lens, batch.extend_lens))
        ]
        self.steps.append((inputs, slots.tolist(), reads))
        if len(inputs) != len(slots) or slots.tolist() != [slot for row in reads for slot in row]:
            raise AssertionError("Replay input count or attention slot map disagrees with KV writes")
        allocator = batch.token_to_kv_pool_allocator
        if not set(slots.tolist()) <= allocator.live:
            raise AssertionError("Replay wrote to an unowned slot")
        allocator.values[slots] = 2
        if len(self.predictions) != len(inputs):
            raise AssertionError("Target needs one prediction per replay token")
        return SimpleNamespace(next_token_ids=torch.tensor(self.predictions),
                               logits_output=SimpleNamespace(next_token_logprobs=None))
