"""CPU token-and-slot simulator for the production independent audit and scheduler."""

from types import SimpleNamespace as NS

import torch

from .cpu import ForwardMode


class AuditTarget:
    device, tp_rank = "cpu", 0

    def __init__(self, pool, allocator, corrupt=None):
        self.pool, self.corrupt = pool, corrupt
        self.buffers = torch.zeros(3, 2, len(allocator.available) + 1, dtype=torch.long)
        kv = NS(start_layer=0, layer_num=3, get_kv_buffer=lambda layer: self.buffers[layer].unbind())
        self.model_runner = NS(req_to_token_pool=pool, token_to_kv_pool_allocator=allocator, token_to_kv_pool=kv)

    def forward_batch_generation(self, batch, **kwargs):
        from sglang.srt.llm42.service_contract import verification_page_table

        verify = batch.forward_mode.is_target_llm42_verify()
        table = self.pool.req_to_token[batch.req_pool_indices]
        if verify:
            prefixes = getattr(batch, "extend_prefix_lens", None) or batch.prefix_lens
            lens = getattr(batch, "extend_seq_lens", None) or batch.extend_lens
            if hasattr(batch, "llm42_reference_page_table"):
                table = batch.llm42_reference_page_table
            else:
                table = verification_page_table(table, torch.tensor(prefixes),
                                                batch.out_cache_loc.reshape(len(lens), -1),
                                                max(batch.seq_lens.tolist()))
        elif batch.forward_mode is ForwardMode.DECODE:
            lens, prefixes = [1], [batch.seq_lens.item() - 1]
        else:
            lens, prefixes = [len(batch.input_ids)], [0]
        predictions, logits, cursor = [], [], 0
        for row, (length, prefix) in enumerate(zip(lens, prefixes)):
            for pos in range(prefix, prefix + length):
                token, write = batch.input_ids[cursor].item(), batch.out_cache_loc[cursor].item()
                # The bytes depend on the real input, logical position, and physical prefix values.
                prior = int(self.buffers[0, 0, table[row, pos - 1]]) if pos > 0 else 0
                self.buffers[:, :, write] = (prior + token + pos) % 257
                prediction = {0: 43, 12: 1}.get(token, (token + 1) % 256)
                predictions.append(prediction)
                logits.append([prediction, int(self.buffers[0, 0, table[row, pos]])])
                cursor += 1
        is_shadow = batch.reqs[0].rid.endswith("-reference")
        if verify and not is_shadow and self.corrupt == "middle-layer":
            self.buffers[1, 1, table[0, 0]] += 1
        if batch.forward_mode is ForwardMode.DECODE and is_shadow and self.corrupt == "next-logits":
            logits[0][1] += 1
        if batch.forward_mode is ForwardMode.EXTEND:
            predictions, logits = predictions[-1:], logits[-1:]
        return NS(next_token_ids=torch.tensor(predictions), copy_done=None, can_run_cuda_graph=False,
                  logits_output=NS(next_token_logits=torch.tensor(logits), next_token_logprobs=None))
