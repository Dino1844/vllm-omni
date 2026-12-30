# Expert Parallelism Guide

## Table of Content

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Independent HunyuanImage requests](#independent-hunyuanimage-requests)
- [Configuration Parameters](#configuration-parameters)
- [Best Practices](#best-practices)
- [Summary](#summary)

---

## Overview

Unlike Tensor Parallelism which shards every layer's weights, Expert Parallelism (EP) only shards the MoE expert MLP blocks. This significantly reduces the memory footprint of MoE models (e.g., HunyuanImage3.0) while maintaining constant dense-equivalent compute efficiency.

During the forward pass, a gating mechanism routes tokens to their designated experts, requiring all-to-all communication to dispatch tokens to the correct ranks and combine results.

See supported models list in [Supported Models](../../diffusion_features.md#supported-models).

!!! note "EP Size Constraint"
    The EP group size is `tp × sp × cfg × dp`. To shard experts across GPUs, at least one of these parallel sizes must exceed 1.

---

## Quick Start

### Basic Usage

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.diffusion.data import DiffusionParallelConfig

omni = Omni(
    model="tencent/HunyuanImage-3.0",
    parallel_config=DiffusionParallelConfig(
        tensor_parallel_size=8,
        enable_expert_parallel=True,
    ),
)

outputs = omni.generate(
    "A brown and white dog is running on the grass",
    OmniDiffusionSamplingParams(
        num_inference_steps=50,
        width=1024,
        height=1024,
    ),
)
```

---

## Independent HunyuanImage requests

Use this deployment for the HunyuanImage 3.0 Instruct DiT on four GPUs.
For reproducibility checks on NVIDIA GPUs, set `VLLM_BATCH_INVARIANT=1`
before starting **both** the reference and the cross-engine runs. It also
disables cuDNN autotuning in the HunyuanImage3 DiT projection blocks.
Leave `vae_cudnn_benchmark` at its default of `false`. This setting can
affect performance and generated pixels. A fixed seed alone does not
ensure pixel equality across different routing batches or convolution
algorithms.

Each engine owns one request and a shard of the experts. In `cross_engine`
mode, set `data_parallel_size` to the number of engines (at least 2) and
keep TP, SP and CFG at 1. The four engines below form one EP group of size 4.

```yaml
pipeline: hunyuan_image3_dit
async_chunk: false
stages:
  - stage_id: 0
    devices: "0,1,2,3"
    max_num_seqs: 1
    enforce_eager: true
    step_execution: false
    parallel_config:
      diffusion_dp_mode: cross_engine
      data_parallel_size: 4
      enable_expert_parallel: true
```

Use unquantized weights, no LoRA adapters and an even, static expert
partition with the `allgather_reducescatter` backend. Each engine enters
the shared decoder once per forward. vLLM routes tokens at each MoE
layer. An idle rank contributes zero tokens, runs its local experts on
peer tokens and returns the results through native combine.

Both modes use the same vLLM collectives and HunyuanImage convolution
settings. A request stays on its assigned engine until it finishes.
The next request may run on a different GPU depending on which engine
is free. Floating-point reduction order and cuDNN algorithm selection
can vary across GPUs and runs, so the same seed can yield different images.
See [shared restrictions](overview.md#independent-requests-on-one-host).

## Configuration Parameters

In `DiffusionParallelConfig`:

| Parameter                | Type | Default | Description                              |
| ------------------------ | ---- | ------- | ---------------------------------------- |
| `enable_expert_parallel` | bool | False   | Enable Expert Parallelism for MoE models |

The EP group size is derived automatically from `tensor_parallel_size`,
`sequence_parallel_size`, `cfg_parallel_size` and `data_parallel_size`.

---

## Best Practices

### When to Use

**Good for:**

- MoE models (e.g., HunyuanImage3.0) with numbers of experts
- Memory-constrained multi-GPU setups where only expert blocks need sharding

**Not for:**

- Dense models (no MoE layers) — EP has no effect
- Single GPU setups

---

## Summary

1. ✅ **Enable EP** - Set `enable_expert_parallel=True` in `DiffusionParallelConfig` for MoE models
2. ✅ **Set the EP group size** - In wave mode, increase at least one of TP, SP, CFG or DP above 1. In `cross_engine` mode, set only `data_parallel_size` above 1 and keep TP, SP and CFG at 1.
