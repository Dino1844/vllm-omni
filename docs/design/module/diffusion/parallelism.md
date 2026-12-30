---
title: Diffusion Parallelism
kind: module
status: draft
owners:
  - "@princepride"
  - "@yuanheng-zhao"
  - "@xuechendi"
  - "@Bounty-hunter"
primary_code_paths:
  - vllm_omni/diffusion/distributed/**
  - vllm_omni/diffusion/attention/parallel/**
related_code_paths:
  - vllm_omni/distributed/**
  - vllm_omni/config/composable_parallel/**
depends_on:
  - diffusion_runtime.md
  - ../vllm_omni_config.md
validation_paths:
  - tests/diffusion/distributed/**
  - tests/diffusion/attention/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-07-16
---

# Diffusion parallelism

Parallelism owns diffusion rank topology, process groups, tensor and sequence
sharding, collectives, and distributed execution.

## Independent requests

With `diffusion_dp_mode: cross_engine` each engine schedules one request
on a local MP worker. A group shares DiT weights or expert shards. Each request
owns its inputs, sampler, encoder and VAE work. For example, rank 0 can
encode a prompt while rank 1 is already denoising. Rank 0 still has to
contribute its weight or expert shard to rank 1's forward.

StageRuntime partitions local devices into independent groups, each
with a DiffusionCohort that owns the processes and rendezvous store.
After initialization, the optional `DiffusionCohortController` owns those
groups. It uses `StagePool` to release bindings and detach the failed
group's slots before yielding. The orchestrator deduplicates parent errors
and leaves requests in healthy groups running. See
[stage failure handling](../stage_runtime.md#coupled-diffusion-groups)
for the recovery sequence.

### Process groups

In wave mode, VAE tiles still span WORLD. For a shared KV input, the
leader fetches it once and distributes it to the other workers. In
cross-engine mode each request runs on one worker, which receives its
own KV input and decodes its own output locally.

Worker probes and lifecycle acknowledgements cover the workers owned by
the calling engine. A wave engine gathers once across WORLD. An independent
engine returns its one local result and can issue a different number of
probes from its peers. Neither path needs an additional replica group. Cancellation uses the same distinction. A wave
votes across WORLD before skipping a collective. Independent requests can
skip an unpublished call locally.

### Where ranks meet

Stage planning checks that the resolved role loads a DiT or decoder.
Before creating the executor, the engine resolves the selected pipeline
class, including custom classes and the Diffusers adapter. A known class
must declare the selected backend directly in `independent_dp_backends`.
A subclass can change collective order, so it must opt in separately.
For DLO with `step_cache`, the cache backend also checks its own enabler
registry. If the class is unknown at startup, the worker performs these
checks on the loaded pipeline.

The worker calls `bind_dp_forward` after the runner loads and wraps
the pipeline. It rechecks the actual class. A single `DPForwardBinding` owns the request hooks and
assistance functions. Only DLO supports multiple roots. Collective
encoders and parallel VAEs fail admission. Each implementation validates its installed ranks and
layout. The workers compare a digest of the backend, root path and
ordered layout over the existing Omni DP CPU group. The digest checks
the communication pattern. Deploy the same model revision on every rank.

Pipelines call `module(...)` normally. The binding prepends a PyTorch
forward pre-hook to the root so participation is settled **before** FSDP2
can gather its first parameter. `HookRegistry` wraps the forward body,
which runs later. The ordinary post-hook ends a successful call, including
a valid `None` result. The exception hook and request scope unwind a
failed call. The worker removes these hooks after progress stops.

| Backend | One real call | Work on a rank without local input |
| --- | --- | --- |
| [DLO AllGather](../../feature/offloader/distributed_layerwise_offload.md#independent-requests-on-local-dlo-engines) | One DiT forward | Advance the installed prefetch ring without block compute |
| HSDP | One sharded DiT forward | Run registered FSDP2 methods on the root and every sharded block |
| Expert parallelism | One decoder forward | Run the native MoE layers with zero local rows and process routed peer tokens |

### How each worker joins once

1. The model thread publishes that it is ready at the root. A progress
   thread runs even when the engine has no RPC. It calls
   `DataParallelGroupCoordinator.sync_dp_state` on the Omni DP CPU group.
   A single `MAX` reduction checks the lifecycle barriers and sets one
   demand bit per root. One requester and several requesters set the same bit.
   The coordinator selects the next requested root in round-robin order.
   Unselected requests keep their publication and assist the chosen root.
2. If any rank has work, each worker checks its local publication under
   a condition lock. A matching call that arrived during the exchange can
   still join. Once the worker commits to helping, a new local call waits
   until the next round. A published call must finish before cancellation
   can take effect.
3. Both paths submit work on the worker's shared CUDA stream. Stream waits
   and allocator records protect tensors crossing to or from the request
   stream. The next exchange can begin once the host has submitted the
   current work. Kernels can still be in flight.
4. A globally idle group sleeps on an epoch key in the bootstrap store.
   The worker checks again under the publication lock before sleeping.
   A publisher captures the epoch under that lock and signals the store
   after releasing it. The waiter uses a separate store connection. If a
   peer wakes it first, it waits for the local write to finish before the
   next reduction lets rank zero reclaim the key.

Between consecutive calls in a `denoise_loop()`, the model may be
updating its sampler locally. After the first real call, a worker in
this interval waits for its next local call or for loop exit before
committing to help. This avoids fetching the same weights twice when the
next input is already being prepared. The pipeline may mark this interval
only when it can reach the next call or exit using local work and
previously submitted operations. Qwen-Image marks its denoising loop.
HunyuanImage marks it when step callbacks and TeaCache are absent. A
worker in a private encoder, VAE or idle engine helps immediately.
Pipelines that skip entire predictions must disable this wait so a
local cache hit cannot delay peer assistance.

Warmup first runs a real request on rank zero while its peers help,
then reverses the roles. Every rank must exercise both paths on every root. A rank at
a warmup or shutdown barrier continues helping until the whole group
reaches that phase. A failed collective or lost worker invalidates the
whole sharing group.

### Worker progress metrics

Once both warmup phases finish, `DPProgress` counts each shared forward
when it commits to the local or assisting role. A round can cover many
layer collectives. Idle polls and lifecycle votes do not add rounds.
The counters use the `vllm_omni:` prefix and labels `model_name`, `stage`,
`backend`, `rank` (group-local) and `root` (one-based binding order).

| Counter | Meaning per rank and root |
| --- | --- |
| `dp_real_steps_total` | Forward grants for local requests |
| `dp_assist_steps_total` | Grants to perform the matching peer work |
| `dp_collective_rounds_total` | Sum of local and assisting grants |
| `dp_vote_wait_seconds_total` | Host time in the CPU vote that selected this root |
| `dp_assist_seconds_total` | Host time in the assistance call, including submission to the shared stream |

The watchdog publishes changed totals every ten seconds and the worker
flushes them at close. Timing uses the host clock without synchronizing
the GPU. Worker logs restart at zero on recovery. With Prometheus
multiprocess collection enabled, the registry sums deltas from workers
sharing these labels across groups and restarts. A hard process exit
can drop the unpublished interval.

### Native model collectives

HSDP requires one shard row in the installed mesh. Qwen-Image can skip
work inside a block on a cached CFG branch, so independent requests
shard the outer blocks and root. The normal wave layout remains available.

For expert parallelism, Omni DP, vLLM DP and EP have identical ordered
ranks. Hunyuan creates vLLM's process-wide forward context around its
decoder. The EP binding claims `forward_call` before that context is
installed and releases the grant after it is restored. The decoder hooks
still handle stream transfers. Both roles use the first MoE layer to
exchange actual row counts, including zeros,
on a separate vLLM DP CPU group. Later layers reuse those counts for
that decoder call. Attention and the router still run on the input owner.
The native `MoERunner` dispatches tokens, runs experts and combines results.
The child hooks check traversal and shapes locally. They issue no
per-layer participation vote. Both request modes use the same vLLM DP
group factory. vLLM chooses the reduction and scatter implementation.

## Candidate invariants

### PARALLEL-INV-001: Topology has one source of truth

**Rule:** Rank coordinates, group membership, and parallel dimensions MUST be
derived from validated configuration.

### PARALLEL-INV-002: Sharding contracts are explicit

**Rule:** Every distributed boundary MUST define tensor shape, sharded
dimension, placement, dtype, producer, and consumer.

### PARALLEL-INV-003: Collectives are symmetric

**Rule:** Process-group members MUST invoke compatible collectives in the same
logical order.

### PARALLEL-INV-004: Single-rank behavior remains valid

**Rule:** Distributed implementations SHOULD preserve a supported single-rank
path without distributed initialization.

## Safe-change guide

Test topology validation, single-rank execution, affected parallel modes,
combined modes, invalid shapes, and orderly teardown.
