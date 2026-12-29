# MAGI-2 Preview checks on December 29

The tested comparison is [5637f71e44cb](https://github.com/vllm-project/vllm-omni/commit/5637f71e44cb1d3514065507da66488c6fa20339) to [9723a9ae0900](https://github.com/Dino1844/vllm-omni/commit/9723a9ae0900a096b823757dd45415f1476ee85b). [Download the commands, test logs, JUnit results and individual rank records](current-checks.zip). Local paths and test hostnames have been redacted. The archive calls the final checkout `fix` and the comparison checkout `baseline`.

The machine used NVIDIA A800-SXM4-80GB GPUs, driver 595.58.03, Python 3.12.16, vLLM 0.36.0 (`g770a0d5ea`), PyTorch 2.14.0+cu130 and Transformers 5.22.2. The MagiCompiler checks used [f49fa3fa](https://github.com/SandAI-org/MagiCompiler/commit/f49fa3fa09656096d8235c5e414fb24d3822dd1f). The local editable install still reports vLLM-Omni 0.34.0.dev0. The metadata and logs record the source path and the actual Git checkout used. These are local runs, independent of hosted CI.

## Two regressions and their reproductions

1. [7ad513fd2729](https://github.com/Dino1844/vllm-omni/commit/7ad513fd2729dabfe338cdffcdaeb190132bf826) resolves the import conflict with upstream NPU configuration. On this intermediate revision, the base model's [two-rank weight placement test failed](gloo-before-fix.log) because it initializes PyTorch Gloo without Omni coordinators. [c0086a082118](https://github.com/Dino1844/vllm-omni/commit/c0086a082118b6ab81a8d5d7e836c11b2631fa27) restores the PyTorch WORLD rank and size for DP1 and rank-local fallback for DP greater than one. The final [Gloo run](candidate-gloo.log) includes this test and the four-rank conditioning test. Both passed. The latter exercises independent and coupled replicas, local and sharded encoders and error propagation across reachable control collectives.
2. A failed Qwen release may leave the encoder's device storage live. Trying to restore DiT at that point can hide the original release error and prevent future requests from cleaning up. The [before](recovery-before.json) and [after](recovery-after.json) records use the real pinned stager and two small 80 MiB modules under a process-local CUDA allocation limit of 128 MiB. The test injects a release synchronization error only on the first attempt and forces the low-memory branch. The ensuing CUDA allocation failures are real. All three attempts failed with OOM on `c0086a082118`. On `9723a9ae0900`, the original synchronization error surfaced and both later attempts succeeded. The reproduction is `recovery_probe.py.txt` in the archive. It covers the text path. A new request using another auxiliary component before Qwen loads again can still encounter pending encoder storage.

## TP1 placement on an A800

The [single-worker control](tp1-comparison.json) uses the released unsharded Qwen text encoder from [MAGI-2 Preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b) and one 1 GiB BF16 parameter standing in for the DiT shard. Both builds used physical GPU 3 sequentially. The two rounds each encoded a positive and a negative prompt. The probe records actual device changes in the stand-in's `to()` method and compares the raw embedding bytes.

| Build | Device of the stand-in during Qwen | Moves per round | Embeddings |
| --- | --- | ---: | --- |
| Baseline | CPU | 2 | Reference |
| Candidate | CUDA | 0 | Both hashes match in both rounds |

Free bytes before the two conditioning windows were 83,336,495,104 and 82,753,486,848 on each build. The candidate's estimated budget was 53,406,022,912 bytes. This probe measures the placement decision. It cannot predict transfer sizes or latency with the full DiT checkpoint. The video requests use Qwen TP4.

## Validation summary

| Selection | Passed | Skipped | Failed or errored |
| --- | ---: | ---: | ---: |
| CPU and Gloo on the comparison base | 880 | 11 | 0 |
| CPU and Gloo on the current head | 897 | 11 | 0 |
| Shared MAGI-2 example defaults | 20 | 0 | 0 |
| CUDA graphs, native compile and MoE selection | 77 | 0 | 0 |
| CUDA Ready selection for MAGI-2 models | 117 | 6 | 0 |
| Offloader plan and BF16 transfer tests | 6 | 0 | 0 |

The CUDA selections have 123 unique passing tests after removing 77 duplicate outcomes. The MAGI-2 Ready command selects single-card tests marked for L4. It ran on an A800 here. Six NPU-dependent modules were skipped during collection. The CPU comparison had 19 candidate-only test IDs and 2 baseline-only IDs. All common test outcomes matched.

The [22 focused tests](candidate-focused.log) and [two real Gloo tests](candidate-gloo.log) are subsets of the wider CPU run. The [per-test comparison](cpu-summary.json) records added cases, changes in outcome and skips. The [pre-commit run](candidate-lint.log) passed all applicable hooks. NPU configuration was exercised on CPU. Actual NPU execution was unavailable.

[Two-rank FULL CUDA graphs](graph-recovery.json) used tiny MAGI-2 and Qwen models, NCCL and the Gloo control group. The script calls `_encode_prompts()` and forces a high budget on rank 1. Both ranks dropped stale graphs and recaptured after asymmetric staging and after an injected Qwen output OOM. The recovery call retained the new graphs. Single-GPU tests separately exercised FULL and PIECEWISE recapture.

[Eight CPU cases](cache-results.json) cover sufficient free memory, successful cache reclamation, sustained pressure and unavailable telemetry on recheck, each with TP1 and TP4 placement settings. A [four-rank threaded run](candidate-threaded.log) uses [tiny fixtures](threaded_check.py.txt) and PyTorch's threaded process group for ten scenarios. The [raw PyTorch control](raw_replica_check.py.txt) reproduces the missing-coordinator failure at the [intermediate merge](replica-without-omni.log). A [separate coordinator check](replica_consumers.py.txt) compares the [original](baseline-replica.json) and [updated](candidate-replica.json) rank and size values across both consumers using stand-ins. These checks complement the real Gloo run.

## Commands and records

The example assumes the relevant runtime, compiler and checkpoint cache are available. Use the corresponding checkout for each comparison. The `*.py.txt` and `*.sh.txt` files in the archive contain the actual probe and launch code. Restore the original extensions and adapt local paths before running them. Keep the test GPU isolated for the capped allocation probe.

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo CUDA_DEVICE_ORDER=PCI_BUS_ID
args=(-o addopts='' -p no:cacheprovider -p pytest_mock.plugin -p pytest_asyncio.plugin -q --run-level=core_model --disable-warnings --tb=short -rs)
T=tests/diffusion/models/magi2
CUDA_VISIBLE_DEVICES= python -m pytest "${args[@]}" -m cpu tests/diffusion/models/magi2 tests/diffusion/offloader/test_module_residency.py tests/diffusion/distributed/test_text_encoder_tp.py tests/diffusion/test_multiproc_engine_concurrency.py
CUDA_VISIBLE_DEVICES= python -m pytest "${args[@]}" -m cpu tests/diffusion/models/magi2/test_pipeline_magi2.py tests/diffusion/models/magi2/test_magi_compiler_integration.py tests/diffusion/models/magi2/test_npu_overlap.py -k 'text_conditioning_placement_and_release_order or conditioning_recovers_without_restoring or unavailable_memory_keeps_default_placement or preload_cpu_guard_without_magi_compiler or npu_options_at_startup or overlap_flag_selects_two_chunks_and_validates_once'
CUDA_VISIBLE_DEVICES= python -m pytest "${args[@]}" -m cpu "$T/test_magi2_weights.py::test_distributed_weight_placement_and_merged_projections" "$T/test_pipeline_magi2.py::test_conditioning_real_process_groups"
CUDA_VISIBLE_DEVICES= python -m pytest "${args[@]}" tests/examples/offline_inference/test_magi2_shared_defaults.py -m 'core_model and cpu'
CUDA_VISIBLE_DEVICES=2 python -m pytest "${args[@]}" -m cuda "$T/test_magi_compiler_integration.py"
CUDA_VISIBLE_DEVICES=2 python -m pytest "${args[@]}" -m cuda "$T"/test_{bf16_moe_wiring,mh_moe_routing,mh_moe_kernel,moe_routing_parity,owned_weights}.py
CUDA_VISIBLE_DEVICES=2 python -m pytest "${args[@]}" -m cuda "$T/test_native_compile_cuda.py"
CUDA_VISIBLE_DEVICES=2 python -m pytest "${args[@]}" "$T/" -m 'core_model and cuda and L4 and cards_1'
CUDA_VISIBLE_DEVICES=2 python -m pytest "${args[@]}" tests/diffusion/offloader/test_backend_plan_contract.py tests/diffusion/offloader/test_bf16_transfer.py -m 'core_model and cuda'
pre-commit run --from-ref 5637f71e44cb1d3514065507da66488c6fa20339 --to-ref 9723a9ae0900a096b823757dd45415f1476ee85b --show-diff-on-failure
```

[Source comparison](../merge-comparison.json) records all five changed files and their Git blob IDs, compares the ordered zero-context additions and deletions against the December 24 diff, and shows the post-merge production changes. The [comparison script](compare_source.py.txt) expects a checkout named `candidate` and an output directory named `evidence` in the current directory.
