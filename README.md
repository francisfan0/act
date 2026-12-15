# Modeling Transformer Pipeline Performance in ACT

A tunable asynchronous dataflow model of **Qwen3-0.6B** (`Qwen3ForCausalLM`) in ACT, built to observe and tune inter-stage communication without rewriting the pipeline.

We break down Qwen3-0.6B—a 28-layer dense decoder—into one ACT process per core operation. Because `actsim` external functions accept and return only single integers, channels carry 32-bit artifact IDs (`0` reserved as invalid) rather than raw tensors. A C++/CPython shared-library bridge (`build/libqwen_bridge.dylib`) connects the ACT graph to an external Python runtime that executes the checkpoint's native PyTorch modules, stores tensors behind each ID, and enforces dataflow, join, KV-cache, and traffic rules.

## Setup

The C++/CPython bridge builds on macOS against Homebrew Python 3.12 (`/opt/homebrew/opt/python@3.12/bin/python3.12-config`). The first validation run compiles `build/libqwen_bridge.dylib` automatically.

### 1. Install the ACT toolchain

```sh
scripts/install_toolchain.sh
```

This clones `act`, `stdlib`, `annotate`, and `actsim` into `$HOME/async/src` and installs them under `$HOME/async`. To reproduce our exact environment, check out the commits pinned in `config/toolchain.json` and re-run the script.

### 2. Create the Python environment and cache the checkpoint

```sh
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv
.venv/bin/pip install torch==2.10.0 transformers==5.0.0 safetensors==0.7.0 numpy==1.26.4
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca')"
```

Runs load the Qwen3-0.6B revision in `config/model.json` strictly from the local Hugging Face cache, cast to FP32 on CPU with eager attention, use raw text prompts (no chat template), and select tokens greedily.

## Running the Checks

```sh
# capture reference intermediates via PyTorch forward hooks
.venv/bin/python reference/capture.py

# traffic formula and functional fault-injection tests (no actsim needed)
.venv/bin/python tests/test_traffic.py
.venv/bin/python tests/test_functional.py

# end-to-end actsim runs
scripts/validate_graph.sh layer 3
scripts/validate_graph.sh model counting
scripts/validate_graph.sh generate "Your prompt" 24

# standalone traffic queries (no checkpoint load)
.venv/bin/python scripts/query_traffic.py --seq 1 --cache 8192
.venv/bin/python scripts/query_traffic.py --prompt-len 5 --decode-steps 4
```

- `layer <L>` validates a single decomposed decoder block against the reference input for layer `L`.
- `model <case>` replays a named prompt from `config/prompts.json` (prefill plus 4 cached decode steps) and compares every stage of every layer against the reference.
- `generate "<prompt>" <steps>` tokenizes an arbitrary prompt and stops at the step limit or EOS (`151645`, `151643`) without numerical comparison, while enforcing the same identity, join, cache, and traffic checks.

Each `validate_graph.sh` invocation writes its generated `graph.act`, `actsim.log`, `report.json`, `journal.jsonl`, and `artifacts.jsonl` to `runs/<run_id>/`.

## Repository Layout

```text
graph/       CHP process library (qwen_lib.act), actsim extern config, run script
runtime/     C++/CPython bridge (bridge/bridge.cc), functional backend, traffic formulas
reference/   pinned reference runner (capture.py)
config/      model, prompts, stage IDs, timing, traffic, memory, toolchain revisions
scripts/     toolchain install, bridge build, graph generator, validation, traffic CLI
tests/       functional fault-injection tests and traffic formula tests
runs/        generated captures, reports, logs, and traces (gitignored)
```

## Architecture & Topology

The pipeline is defined as a library of CHP processes in `graph/qwen_lib.act`. `scripts/gen_graph.py` emits a self-contained ACT file unrolling all 28 blocks explicitly (since ACT template parameters are fixed per instance), simulated under `actsim` with external-function bindings in `graph/qwen_extern.conf`.

At the top level, a **generation controller**, an **embedding stage**, **28 decoder blocks**, a **final RMSNorm**, the **LM head**, and **greedy selection** make up one full pass. Selection feeds back into the controller through a transfer buffer: the controller issues the prompt as invocation `0` (prefill, positions `0..S-1`), then either stops on EOS / step limit or emits the next decode invocation (`S = 1`). Because the controller waits for each selected token before restarting the loop, tokens from a single request do not overlap in the graph.

Each decoder block consists of ten processes (component IDs are `layer * 16 + op` per `config/stage_map.json`; top-level stages use layer `28`):

| Op | Process | Inputs | Output |
| --- | --- | --- | --- |
| 0 | `input_norm` | hidden state | RMS-normalized activation |
| 1 | `qkv_projection` | normalized activation | new Q, K, and V |
| 2 | `qk_norm_rope` | Q, K, V and positions | normalized, rotated Q and K; V unchanged |
| 3 | `cache_update` | new K, V | Q descriptor; K and V appended to KV cache |
| 4 | `attention` | Q descriptor | grouped-query attention output |
| 5 | `attention_output_projection` | per-head output | hidden-sized attention result |
| 6 | `attention_residual_add` | attention result and block input | first residual sum |
| 7 | `post_attention_norm` | first residual sum | RMS-normalized activation |
| 8 | `mlp` | normalized activation | `down`, `SiLU`, `gate`, and `up`, fused |
| 9 | `mlp_residual_add` | MLP result and first residual | block output |

Two explicit `fork2` processes handle the residual connections, registering both consumers with the runtime before forwarding to either. The MLP stays a single fused process so its intermediates remain internal.

### Stage Protocol & Runtime Store

Every compute stage runs a `receive -> compute -> commit -> send` loop, with a `transfer_buffer` (configured link delay) and a single-slot `input_memory` reference buffer sitting in front of every compute input:

```text
loop:
  id_in  = recv(in_port)          // wait for incoming artifact ID
  h      = compute(comp_id, id_in) // run PyTorch module in external runtime
  id_out = commit(comp_id, h)     // store output tensor, get fresh ID
  send(out_port, id_out)          // forward ID to downstream buffer
```

- **Artifact store & journal:** Each 32-bit ID resolves to an immutable record (run, request, invocation, phase, start position, sequence length, producer, port, parent IDs, payload kind, and tensor handles). All receives, computes, commits, forks, transfers, KV reads, and failures are logged in an append-only journal. Because `actsim` logs failed CHP assertions without halting, the bridge records every failure and fails the final sink check if any occurred.
- **Join safety:** For the two residual-add joins, the runtime rejects any input pair whose `(run, request, invocation, start position, sequence length)` do not match.
- **Separate KV state:** KV state is keyed by `(run, request, layer)` and mutated only when `cache_update` commits, checking that the append starts at the cache's current valid length so each position is appended once. Although `cache_update` retains K and V snapshots on its artifact for reference checking, only Q travels on the channel to `attention`; `attention` verifies the cache version and length on its query token and reads K and V from KV state over the KV port. Model weights stay resident at their processes and are not retransmitted.

## Links & Modeled Traffic

To separate numerical verification from hardware modeling, payloads are priced independently of host FP32 storage. In `config/traffic.json`, floating-point payloads use 16-bit bfloat16 (matching the Qwen3 checkpoint) and token IDs use 64 bits. Forked activations count once per consumer.

| Payload | Modeled size (bits, batch 1, sequence length `S`) |
| --- | --- |
| Token ID | `S * 64` |
| Hidden state | `S * 1024 * 16` |
| QKV bundle (projection or head layout) | `S * (2048 + 1024 + 1024) * 16` |
| Attention Q descriptor (K, V in cache) | `16 * S * 128 * 16` |
| Logits (last position only) | `151936 * 16` |

KV cache reads are priced separately. After an invocation starting at position `P` with length `S`, attention reads a cache of length `T = P + S`, totaling `2 * 8 * T * 128 * 16` bits per layer for K and V combined.

In `config/timing.json`, all transfer buffers share one `(latency_ticks, bits_per_tick)` setting, and `kv_read` has its own. Delivering `B` bits takes `L + ceil(B / W)` ticks, rounded up to whole countdown steps of `2 * act_statement_delay` ticks. Retuning a link requires editing only `config/timing.json`, leaving the ACT graph untouched.

- **Default settings:** `act_statement_delay = 10` ticks (`20` ticks per countdown step), `64` bits/tick and `0` added latency on both the transfer links and the KV port, and 1 slot per input port with `byte_capacity: null` in `config/memory.json`.
- **Formula enforcement:** `scripts/query_traffic.py` evaluates these formulas without loading the checkpoint, and full `actsim` runs assert that every committed artifact's bit count, consumer count, and KV read length match.

## Validation Results

Both reference cases run prefill plus four cached decode steps through the full 28-layer ACT graph, matching the PyTorch reference at every stage and producing identical text:

| Case | Prompt | ACT output (= reference) |
| --- | --- | --- |
| `capital` | `The capital of France is` | ` Paris. The capital of` |
| `counting` | `One, two, three, four,` | ` five, six, seven` |

- **Numerical agreement:** Every intermediate tensor and KV cache snapshot is bitwise equal to the reference in both prefill and decode, and every layer's KV cache ends at length `prompt + 4`, version `5`. Prefill logits are within `2.6e-5` (the ACT LM head multiplies only the last position), and decode logits are bitwise equal to cached reference decode (and within `5e-5` of uncached full-prefix recomputation). Comparisons check elementwise `|act - ref| <= atol + rtol * |ref|` (`1e-5` for stages, `1e-4` for logits).
- **Host runtime:** A 24-step `generate` run takes ~4 seconds of CPU wall time.
- **Fault injection:** `tests/test_functional.py` verifies that a `1e-3` stage perturbation, duplicate cache append, excess delivery, mismatched join, stale cache version, uncharged KV read, missing token ID, and wrong-component commit are each rejected with context.

A single full invocation consists of `341` channel deliveries and `28` KV cache reads. During decode, channel traffic stays flat at `1.45 MB` per step while KV reads grow linearly with context length `T` (`917,504 * T` bits across 28 layers):

| Phase | `S` | `T` | Channel | KV read |
| --- | --- | --- | --- | --- |
| Decode | 1 | 1 | 1.45 MB | 0.11 MB |
| Decode | 1 | 6 | 1.45 MB | 0.69 MB |
| Decode | 1 | 8192 | 1.45 MB | 896 MiB |
| Prefill | 5 | 5 | 6.06 MB | 0.57 MB |
| Prefill | 8192 | 8192 | 9.43 GB | 896 MiB |

Under default link settings, each decode step takes ~`14,500` more simulation ticks than the one before (matching the `14,560` ticks predicted for one additional cached token across 28 layers).

## Limitations & Future Work

- **Uncalibrated ticks & weight reads:** `journal.jsonl` records host wall time and `actsim.log` records simulation ticks; neither is calibrated to real hardware time yet. Parameter weights stay resident at each process and are not yet charged on a dedicated weight port.
- **Single request, batch 1:** Runtime identity and join keys already include a request ID, but all verified runs use a single request at batch size `1` with short unpadded prompts. Interleaving multiple concurrent requests is needed to expose pipeline occupancy across dedicated stages.
- **No tensor reclamation:** All artifacts remain in memory for the full run (~10–16 MiB for a 5–8 token prefill); consumer counts are tracked and checked at completion.
- **Other widths and models:** The functional backend runs in FP32 on CPU while traffic is priced in bfloat16. Extending the topology to GPU/bfloat16 execution, larger batches, or mixture-of-experts models (router + active experts) is left as future work.
