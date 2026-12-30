# Parallelism Acceleration Guide

This guide covers the parallelism methods in vLLM-Omni for speeding up diffusion model inference and reducing per-device memory requirements.

## Supported Methods

| Method                                             | Description                                                                                                         |
|----------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| **[Tensor Parallelism](tensor_parallel.md)**       | Shards DiT weights across GPUs to reduce per-GPU memory                                                             |
| **[Sequence Parallelism](sequence_parallel.md)**   | Splits sequence dimension across GPUs (Ulysses-SP, Ring-Attention, or hybrid) for high-resolution images and videos |
| **[CFG-Parallel](cfg_parallel.md)**                | Runs CFG positive/negative branches on separate GPUs for ~1.8x speedup on guided generation                         |
| **[Pipeline Parallelism](pipeline_parallel.md)**   | Splits the denoising transformer block-wise across sequential GPU stages to reduce per-GPU model memory             |
| **[VAE Parallelism](vae_parallelism.md)**          | Distributes VAE decode spatially across GPUs to reduce peak VAE memory                                              |
| **[HSDP](hsdp.md)**                                | Shards full model weights via PyTorch FSDP2 to enable large-model inference on memory-constrained GPUs              |
| **[Expert Parallelism](expert_parallel.md)**       | Shards MoE expert blocks across GPUs for MoE models (e.g. HunyuanImage3.0)                                          |

## Independent requests on one host

By default, one engine runs compatible requests together in a wave.
Set `parallel_config.diffusion_dp_mode: cross_engine` to let one GPU
start the next request while another GPU is still denoising. The stage
pool routes each request to an engine with one worker. Only engines in the same
sharing group participate when a worker needs shared weights.

Use local multiprocessing on CUDA GPUs. NPU and `inline_diffusion` are
unsupported. Set `data_parallel_size > 1`, `enforce_eager: true`,
`step_execution: false` and `max_num_seqs: 1`. Allocate one GPU per rank
and keep the other parallel dimensions at one. Each stage replica
starts a separate group of `data_parallel_size` engines. For example,
`num_replicas: 2` and DP 2 require four distinct GPUs. Given
`devices: "0,1,2,3"`, engines 0 and 1 share weights, as do engines 2 and 3.
A per-group template such as `devices: "0,1"` expands to the same placement
when four devices are visible. Each logical ID must be within the
launcher's visible list and resolve to a distinct device across the stage.
Each group has its own store and local ranks 0 and 1. For a full model
copy per GPU, use ordinary replicas with DP 1.

Before starting or rebuilding a group, the launcher checks available host
memory once for the whole group. For a local checkpoint, the default estimate
is `1.25 × checkpoint size × workers in the group + 32 GiB`. DLO can fall
back to ordinary loading on every worker. The estimate therefore includes
one copy per worker even when the final weights will be sharded. The check
is skipped when the checkpoint size cannot be determined.

The encoder and VAE stay on each rank. Startup rejects encoder AllGather.
[Layerwise AllGather](../offloader/distributed_layerwise_offload.md#independent-requests-on-one-host)
supports Qwen-Image and Wan. Dual-DiT Wan requires separate rings and
warmup coverage of both DiTs. [HSDP](hsdp.md#independent-qwen-image-requests)
supports Qwen-Image. [Expert parallelism](expert_parallel.md#independent-hunyuanimage-requests)
supports the HunyuanImage 3.0 DiT. The last two require control of DiT
weights, so disable DiT offloading.

Each engine admits one request at a time, so the scheduler skips the
batching delay regardless of `request_batch_max_wait_ms`. Idle ranks
still participate in collective operations. Requests with different
step counts, resolutions or CFG settings can require extra transfers.

Keep the default `weight_backend: legacy`. Disable worker weight sharing,
live weight updates, sleep mode, `enable_mixfusion`, streaming output,
cross-request KV prefetch, paged KV, denoising caches and skip-layer
guidance. The one cache exception is opt-in whole-step `step_cache`
on non-DMD `Wan22Pipeline` with DLO. It reuses a previous prediction
and can change output quality. Wan StepCache requires
`pipeline_parallel_size: 1` even outside cross-engine mode. Intermediate
pipeline stages have no complete prediction to reuse. Omit both `diffusion_graph_warmup_profiles` and
`helios_vae_warmup_profiles` from `additional_config`.

Dynamic LoRA is unsupported. For expert parallelism, use unquantized
experts, leave `enable_moe_lora` disabled and omit the static `lora_path`.

A worker can help other engines while it runs its own request. GPU
memory counters cover both activities, so the runner leaves
`peak_memory_mb` at its default of `0.0` in cross-engine mode.
This value means that the per-request peak is unavailable.

A cancelled request finishes any shared call it has already joined.
An engine can remain idle indefinitely. During warmup, the watchdog uses
the remaining startup budget (`startup_timeout_s`). The stall timeout
after warmup defaults to 600 seconds for DLO, HSDP and EP. To change it,
set `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT` to a finite positive number of seconds
before starting the engine. The MP executor resolves the value once and
passes it to its workers. The watchdog checks each
shared round, outstanding GPU event and interval of local work, including
prompt encoding before the first shared call and VAE decoding after the
last one. The executor bounds queue publication separately. Once published,
a request renews the compute wait when its worker enters the pipeline or
starts or finishes a shared forward. Idle peer assistance does not renew it.
Explicit RPC deadlines remain absolute. The total request duration can
exceed the stall timeout.

### Group failure and recovery

A stall or unexpected worker exit takes that worker's entire group out
of service. Unfinished requests bound to the failed group receive HTTP
503 and are never replayed automatically. Other groups keep serving new
requests. If the stage loses its last group, it returns HTTP 503 until
a replacement group is ready.

After all old processes have exited, the controller starts a new
generation on the same devices and waits for every member to finish
warmup. The whole group returns to service together. If an exit cannot
be confirmed or the restart budget is exhausted, the group stays offline.
Check worker logs and restart the deployment to restore that capacity.

Set these environment variables on the process that starts the stages.

| Variable | Default | Effect |
| --- | ---: | --- |
| `VLLM_OMNI_COHORT_MAX_RESTARTS` | 2 | Maximum restart attempts per group. Set to 0 to disable recovery. |
| `VLLM_OMNI_COHORT_RECOVERY_BACKOFF_S` | 1 | Seconds before the first attempt. The delay doubles for each subsequent attempt. |
| `VLLM_OMNI_COHORT_RECOVERY_MAX_BACKOFF_S` | 30 | Maximum delay in seconds. |
| `VLLM_OMNI_COHORT_HEALTHY_RESET_S` | 600 | After this many healthy seconds, the next failure gets a fresh restart budget. Set to 0 to disable the reset. |

This isolation applies to independent async requests. A synchronous
`Omni.generate([...])` call is one fail-fast batch. When a request raises,
the caller cancels its remaining batch members, including work on other
groups. Use separate async requests when clients must fail independently.

See [Supported Models](../../diffusion_features.md#supported-models) for per-model compatibility.
