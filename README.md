# infra-42

**English** · [简体中文](README.zh-CN.md)

infra-42 serves ordinary and deterministic requests on the same SGLang server. Ordinary requests use dynamic batching. For a greedy request marked `is_deterministic`, the model drafts a window of tokens, then checks them in a fixed-shape verification pass. At the first mismatch, the server commits the matching prefix and the verifier’s correction, releases the KV cache slots for the discarded suffix, and resumes decoding from the corrected token. The native `/generate` endpoint streams committed tokens.

The target is **Qwen3-235B-A22B-Thinking-2507 on one node with 8 × NVIDIA H100 80GB GPUs connected by NVLink/NVSwitch**. The upstream and patched engines run in separate environments built from the same Microsoft LLM-42 commit. The CPU suite passed 44 tests. Model loading, cross-batch output consistency, KV correctness after rollback, and performance on eight GPUs still await measurement. [Eight-GPU reproduction guide (Chinese)](reproduce/README.md) · [SOSP paper](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf) · [Pinned upstream source](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2)

## Quick start

### Check the installation on CPU

From a clean directory, use Bash, Git, and Python 3.11 or 3.12. The commands below install CPU PyTorch and NumPy. Source preparation fetches the pinned upstream commit. To use a local mirror that already contains it, pass `--source /path/to/llm-42` to `scripts/cpu-check.sh`.

```bash
git clone https://github.com/aidealee/infra-42.git
cd infra-42
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
bash scripts/cpu-check.sh
python -m mixdet serve --model qwen3-235b-thinking-2507 --mode ready-only --dry-run
```

The checks use CPU tensors and test fixtures to exercise commit and rollback, KV slot addressing, streaming prefixes, trace digests, and metric calculations. The dry run prints the `sglang.launch_server` command for the selected mode.

### Serve a request on eight H100s

Follow the reproduction guide to download the pinned weights and tokenizer, prepare both engine environments, and complete the model-load check. Then start the patched server inside the prepared container. [Model and node configuration](configs/h100-tp8/) · [Installation and load check](reproduce/README.md)

```bash
python -m mixdet serve --model qwen3-235b-thinking-2507 --profile h100-tp8 --mode ready-only
```

Send a greedy text request from another terminal.

```bash
curl -sN http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"rid":"example-001","text":"What is 7 times 13?","stream":true,"sampling_params":{"temperature":0,"max_new_tokens":96,"is_deterministic":true}}'
```

For Qwen chat messages, use the pinned tokenizer’s `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` and pass the resulting `input_ids` to `/generate`. This preserves the model’s thinking prefix.

## Serving modes and experiments

| Mode | Engine | Request handling |
|---|---|---|
| `fast` | Upstream | All requests use standard dynamic batching. |
| `global` | Upstream | All requests use global deterministic mode (mode 2). The output check measures consistency across batches. |
| `upstream-dvr` | Upstream | Decode–verify–rollback (mode 3) verifies only marked requests. |
| `upstream-fill` | Patched | Schedule ready requests first, then fill spare verification rows with partial draft windows. |
| `ready-only` | Patched | Verify requests with a full window or a finished draft. Pad spare rows with dummy requests. |

The main configuration uses TP8, EP1, DP1, PP1, BF16 weights and KV cache, FlashAttention-3, and a 16K context. The server admits up to eight real requests and allocates 24 physical request rows. Each verification group has eight rows and a 32-token window per row (W32/G8). W64/G8 isolates the window-size change. W32/G16 isolates the group-size change. At concurrency eight, a 16-row group can hold at most eight real requests. The report records full groups, padding, and the fraction of verification positions occupied by real tokens.

1. **Load the model.** Check the Qwen snapshot, eight-rank startup, and serving capacity.
2. **Check output and rollback.** Compare mixed-batch outputs with a single-request reference for the same mode and shape. After an induced mismatch, compare the physical KV cache and next-step logits with an independent recomputation.
3. **Measure serving costs.** Replay the same workload across the five modes to compare throughput, latency, and rollback overhead. The main benchmarks count naturally occurring mismatches. Fault injection and per-layer diagnostics use dedicated runs.

Full runs retain the input and configuration identifiers, per-request events, and counters under `runs/gpu`. [Eight-GPU commands and metrics (Chinese)](reproduce/README.md) · [Historical four-GPU setup (Chinese)](reproduce/four-h100.md)

## Attribution and license

Decode–verify–rollback and grouped verification come from *LLM-42: Enabling Determinism in LLM Inference with Verified Speculation* by Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar (SOSP 2026). When reporting infra-42 results, include the repository commit, model revision, verification shape, and measured environment. [Paper](https://doi.org/10.1145/3830418.3843901) · [Official reproduction artifact](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact)

New code and documentation use Apache-2.0. Upstream files retain their original copyright notices and licenses. This repository distributes configurations, patches, and scripts. Obtain model weights and experimental data from their respective sources. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
