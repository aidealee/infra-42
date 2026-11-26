"""Observe one logical position inside the pinned Qwen model during a dedicated run."""
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path

import torch
from sglang.srt.distributed import get_tensor_model_parallel_rank
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM as NativeModel

from mixdet.moe_probe import find_prefill_marker


def digest(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


@contextlib.contextmanager
def observe_kernel(module, name, callback):
    original = getattr(module, name)

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        callback(result)
        return result

    setattr(module, name, observed)
    try:
        yield
    finally:
        setattr(module, name, original)


class Qwen3MoeForCausalLM(NativeModel):
    """The upstream registry instantiates this subclass only in the diagnostic server."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_dir = Path(os.environ["INFRA42_MOE_PROBE_DIR"])
        self.probe_dir.mkdir(parents=True, exist_ok=True)
        self.rank = get_tensor_model_parallel_rank()
        self.trace_row = None
        self.sampled = set()

    def _target(self, ids, batch):
        # A fixed, recognizable prompt is submitted once per length by the probe driver.
        # Keep worker warmup and captured decode graphs outside the observation.
        if torch.cuda.is_current_stream_capturing() or not batch.forward_mode.is_extend():
            return None
        if batch.forward_mode.is_target_llm42_verify():
            if self.trace_row is None or "verify" in self.sampled:
                return None
            rows = batch.req_pool_indices.tolist()
            if self.trace_row not in rows:
                return None
            row = rows.index(self.trace_row)
            width = batch.extend_seq_lens_cpu[row]
            return "verify", sum(batch.extend_seq_lens_cpu[:row]), row, width
        target = find_prefill_marker(ids, batch.extend_seq_lens_cpu or [])
        if target and target[0] == "prefill-31":
            self.trace_row = int(batch.req_pool_indices[target[2]])
        return target

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        target = self._target(input_ids, forward_batch)
        if target is None or target[0] in self.sampled:
            return super().forward(input_ids, positions, forward_batch, *args, **kwargs)

        name, index, row, width = target
        self.sampled.add(name)
        layers = {}
        kernel_calls = {}
        backend = importlib.import_module("sglang.srt.layers.moe.fused_moe_triton.fused_moe")

        def routing(_module, args, output):
            logits = args[1][index]
            ranked = logits.float().topk(9).values
            current.update(gate=digest(logits), top8=output.topk_ids[index].tolist(),
                           weights=output.topk_weights[index].float().tolist(),
                           margin_8_9=float(ranked[7] - ranked[8]))

        def expert_result(_module, args, output):
            current["local_experts"] = digest(output[index])

        def reduced(_module, args, output):
            current["post_tp"] = digest(output[index])

        def select_layer(layer_id):
            def hook(_module, args):
                nonlocal current
                current = layers[layer_id] = {"input": digest(args[0][index])}
            return hook

        def observe_config(value):
            up, (down, _) = value
            kernel_calls["gemm"] = {"up": dict(up), "down": dict(down) if down else None}
            current["gemm"] = kernel_calls["gemm"]

        def combine(which):
            def record(_value):
                kernel_calls["combine"] = which
                current["combine"] = which
            return record

        projection = {}
        def final_hidden(_module, args):
            hidden = args[1][index:index + 1]
            projection["final_hidden"] = digest(hidden)
            # The *same one-row* native output projection on each rank provides a
            # comparable local vocabulary shard even when prefill prunes this position.
            projection["one_row_logit_shard"] = digest(
                self.logits_processor._compute_lm_head(hidden, self.lm_head)
            )

        current = {}
        with contextlib.ExitStack() as hooks:
            hooks.enter_context(observe_kernel(backend, "try_get_optimal_moe_config", observe_config))
            for fn in ("moe_sum_reduce", "moe_sum_reduce_torch_compile"):
                hooks.enter_context(observe_kernel(backend, fn, combine(fn)))
            for layer in self.model.layers:
                mlp = layer.mlp
                hooks.enter_context(mlp.register_forward_pre_hook(select_layer(mlp.layer_id)))
                hooks.enter_context(mlp.topk.register_forward_hook(routing))
                hooks.enter_context(mlp.experts.register_forward_hook(expert_result))
                hooks.enter_context(mlp.register_forward_hook(reduced))
            hooks.enter_context(self.logits_processor.register_forward_pre_hook(final_hidden))
            result = super().forward(input_ids, positions, forward_batch, *args, **kwargs)
        record = dict(rank=self.rank, phase=name, tokens=input_ids.numel(), row=row, width=width,
                      token=int(input_ids[index]), position=int(positions[index]),
                      layers=layers, kernel=kernel_calls, **projection)
        if name == "verify":
            record["native_logits"] = digest(result.next_token_logits[index])
            # Dummy rows have zero prefix. Save co-batch evidence for both runs.
            record["prefix_lengths"] = list(forward_batch.extend_prefix_lens_cpu)
        with (self.probe_dir / f"moe-rank-{self.rank}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        return result


EntryClass = Qwen3MoeForCausalLM
