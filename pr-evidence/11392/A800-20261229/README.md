# MAGI-2 Preview on four A800s, December 29, 2026

[Baseline `5637f71e44cb`](https://github.com/vllm-project/vllm-omni/commit/5637f71e44cb1d3514065507da66488c6fa20339) and [candidate `9723a9ae0900`](https://github.com/Dino1844/vllm-omni/commit/9723a9ae0900a096b823757dd45415f1476ee85b) ran sequentially on the same four A800-SXM4-80GB GPUs. Each server received a one-step 272p warmup and one 100-step 540p request. The baseline server shut down before the candidate launched. The candidate then handled two additional one-step requests, one under pressure and one after the holder exited.

[Six requests](requests.tsv) · [Server records and scripts](run-records.zip) · [Per-device samples and digests](results.json) · [Decoded comparison](full.compare) · [Pressure log](pressure.log) · [Checksums](../SHA256SUMS)

## Paired 540p results

| 540p output | Request ID | Client (s) | Server (s) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: |
| [Baseline MP4](baseline/full.mp4) · [headers](baseline/full.headers) | `video_sync-ae9502943052602c` | 871.081190 | 871.062 | 77,510 |
| [Candidate MP4](candidate/full.mp4) · [headers](candidate/full.headers) | `video_sync-aaff255f2925cf65` | 871.129333 | 871.106 | 77,510 |

Both 540p responses are 6,187,342 bytes with SHA-256 `e123e8da04ec9d6534950ec5278bab4ae535d473f3aa3a7c6291a2905cb20749`. All 125 RGB24 frames at 896×512 and all 441,000 decoded audio samples per channel at 44.1 kHz matched exactly. Both requests returned HTTP 200. The measured server time difference was +0.044 s for this one pair. Peak reserved memory comes from the output worker's `x-peak-memory-mb` header. It is distinct from per-device memory sampled by `nvidia-smi`.

Both processes used [sand-ai/MAGI-2-preview at 2dea51b6](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b) and the same prompt and seed. The “540p” and “272p” names refer to the model presets. The actual frame dimensions are 896×512 and 448×256. Both use 10 seconds, 125 frames, 12.5 fps, stereo audio and seed 42.

> A red fox walks through fresh snow while wind moves the pine branches.

## Pressure and follow-up

| 272p response | Request ID | Server (s) | HTTP |
| --- | --- | ---: | ---: |
| [Baseline warmup](baseline/smoke.mp4) · [headers](baseline/smoke.headers) | `video_sync-ae09619b9bf01436` | 13.720 | 200 |
| [Candidate warmup](candidate/smoke.mp4) · [headers](candidate/smoke.headers) | `video_sync-ac819b0120f3c632` | 8.735 | 200 |
| [Candidate under pressure](candidate/pressure.mp4) · [headers](candidate/pressure.headers) | `video_sync-b9eb3edeff8a27f2` | 99.555 | 200 |
| [Candidate follow-up](candidate/recovery.mp4) · [headers](candidate/recovery.headers) | `video_sync-8b7be15472b56cad` | 5.449 | 200 |

The holder ran only on physical GPU 7, the last of the four devices assigned to the candidate server. Its process used 4,798 MiB including the CUDA context and left 694 MiB free before the request. On logical GPU 3, the worker used 75,606 MiB before the trial. Its first sample below 18,000 MiB was **4,598 MiB**. The pressure process released its buffer then. The same worker returned to 67,134 MiB by the time the request completed. The follow-up ran on the same server without the holder.

All four 272p responses match byte for byte and have identical decoded frame and audio digests. Each file is 1,143,214 bytes with SHA-256 `b3fcc14cc22ccb1395e8ee10fed0d1c1200a50d5ca743b1b7bd79bd8ff0e55f1`. The pressure observation is a candidate-only recovery check. It cannot establish a comparative memory saving. All end-to-end runs here use Qwen TP4. See the [separate TP1 placement probe](../merge-checks/README.md) for its method and limits.

## Reproduction and provenance

- Driver 595.58.03, Python 3.12.16, PyTorch 2.14.0+cu130, vLLM 0.36.0 (`g770a0d5ea`), Transformers 5.22.2, deterministic mode, FlashAttention 2 and eager execution. DiT TP1/SP4, text encoder TP4 and VAE patch parallel size 1. No topology override. Physical GPUs 4–7 are local ordinals 0–3.
- In the [archive](run-records.zip), `baseline/` and `fix/` correspond to the baseline and the candidate. Each `server.log` starts with the commit ID, tree ID and parents of the clean tracked source used by that server. The launcher checks the imported source directory. The editable package metadata still reports vLLM-Omni 0.34.0.dev0.
- Both startup logs include an unavailable Kimi audio renderer plugin and CUDA allocator warnings during weight loading. The servers finished loading, served the requests and shut down with all four worker exit codes zero. The request records show the status for each call.
- Use the request ID from each `*.headers` to find its `OmniTiming` line in the corresponding server log. The internal timing ID has a suffix. The `*.start` records give start time, case, step count and preset. The `*.result` files record HTTP status, curl seconds and bytes downloaded. The GPU CSVs sample the four assigned devices about every 250 ms. The holder polls per-process usage about every 100 ms. The first observed drop is a sample, not a continuous minimum.
- The archive keeps the launch, client and comparison scripts as text. Host paths, process IDs and local ports are replaced with placeholders. The worker and holder retain separate names in the pressure record. The original MP4s, measurements, request IDs and timestamps are unchanged.
- To run the archived scripts, restore the original file extensions and set the example paths, ports and GPU indices for an isolated test host. Start the baseline and its requests, shut it down and then use the same devices for the candidate. The pressure probe assumes exactly one worker on the last device and validates the parent process before allocating memory. The commands below only check existing outputs.

```sh
cd pr-evidence/11392
sha256sum --check SHA256SUMS
cmp A800-20261229/baseline/full.mp4 A800-20261229/candidate/full.mp4
python verify_media.py --decode
```

The decoder check used PyAV 19.0.2 and NumPy 2.3.5. [The verification script](../verify_media.py) also supports a byte-only pass without either dependency.
