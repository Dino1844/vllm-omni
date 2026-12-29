# MAGI-2 Preview evidence for [vllm-omni #11392](https://github.com/vllm-project/vllm-omni/pull/11392)

Compare each video candidate with its own baseline. Each full run uses one prompt and seed. The GPU model, source revisions, runtime, FlashAttention version and warmup procedure vary across studies. No cross-study speed comparison is intended.

| Measurement | Source revisions | What it covers |
| --- | --- | --- |
| [H200, Dec 2](H200.md) | `119044e47546` → `0987a63ba410` | Cold 540p requests, with and without pressure on GPU 3. More free memory under pressure came with extra latency. |
| [A800, Dec 24](A800/results.json) | `c4a03d64c33a` → local `d74ba8b36700`, same tree as `126e2c37d9bb` | Paired 540p output after warmup, two forced 272p pressure trials and follow-up requests. |
| [A800, Dec 29 probe and tests](merge-checks/README.md) | `5637f71e44cb` → `9723a9ae0900` | Released Qwen TP1 with a small DiT stand-in, a capped CUDA recovery test, Gloo, graph recapture and [source provenance](merge-comparison.json). |
| [A800, Dec 29 videos](A800-20261229/README.md) | `5637f71e44cb` → `9723a9ae0900` | Paired current 540p outputs, one-step pressure and subsequent recovery on the same four A800s. |

**Current originals** · [Baseline MP4](A800-20261229/baseline/full.mp4) · [Candidate MP4](A800-20261229/candidate/full.mp4) · [Raw records](A800-20261229/run-records.zip) · [Decoded comparison](A800-20261229/full.compare)

## A800 original responses from December 24

[Download the raw records](A800/run-records.zip) · [Request IDs and timings](A800/requests.tsv) · [Decoded comparison](A800/full.compare) · [Git trees and parents](A800/commit-tree-parents.txt) · [Checksums](SHA256SUMS)

| Original 540p MP4 | Server request ID | Client (s) | Server (s) | Peak reserved (MiB) |
| --- | --- | ---: | ---: | ---: |
| [Baseline](A800/baseline/full.mp4) · [headers](A800/baseline/full.headers) | `video_sync-bf85a4c875b1ea3a` | 870.258327 | 870.234 | 77,510 |
| [Candidate](A800/candidate/full.mp4) · [headers](A800/candidate/full.headers) | `video_sync-aed83c9503e49eb4` | 867.020703 | 866.994 | 77,510 |

The two 6,187,342-byte files are identical. The original comparison and a fresh decode of the saved files agree on 125 RGB24 frames at 896×512 and 441,000 samples per channel at 44.1 kHz with zero differing elements. The archive contains the original scripts as text, release and pressure records, both server logs, GPU CSVs, per-request media and HTTP measurements, test logs, JUnit files and both candidate Git commit objects. Home paths and test hostnames have been redacted.

Both servers used the [released checkpoint](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b), four A800-SXM4-80GB GPUs each, DiT TP1/SP4, Qwen TP4, VAE patch parallel size 1, eager execution, deterministic mode and FlashAttention 2. Python 3.12.16, vLLM 0.35.0, PyTorch 2.14.0+cu130 and Transformers 5.22.2. The full request used 100 steps, 12.5 fps, 10 seconds and seed 42 after one 272p warmup.

> A red fox walks through fresh snow while wind moves the pine branches.

The baseline ran on physical GPUs 4–7. The candidate ran on GPUs 0–3. The two servers ran concurrently. Each GPU CSV contains all eight devices. Use the assigned physical indices when interpreting it.

## Pressure and recovery on December 24

Both [baseline](A800/baseline/smoke.mp4) and [candidate](A800/candidate/smoke.mp4) warmups used one step at 448×256. The five later requests on the candidate used the same input. All seven 272p MP4s are byte-identical. Two external allocations on GPU 3 were released when the worker dropped below 18,000 MiB. The remaining three requests had no external allocation. Device memory alone can still cause staging without an external allocation.

| 272p case | Client (s) | GPU 3 worker before → during → after (MiB) |
| --- | ---: | --- |
| [Pressure 1](A800/candidate/pressure.mp4) · [log](A800/pressure.log) | 95.441576 | 75,606 → 2,192 → 67,134 |
| [Follow-up](A800/candidate/recovery.mp4) | 5.408155 | No external allocation |
| [Pressure 2](A800/candidate/single.mp4) · [log](A800/single.log) | 83.868838 | 67,146 → 5,682 → 67,134 |
| [Follow-up](A800/candidate/next.mp4) | 82.952925 | No external allocation |
| [Repeat](A800/candidate/repeat.mp4) | 5.347610 | No external allocation |

The separate small-model two-rank test used [MagiCompiler f49fa3fa](https://github.com/SandAI-org/MagiCompiler/commit/f49fa3fa09656096d8235c5e414fb24d3822dd1f) with FULL graph capture. When only rank 1 staged DiT, both ranks invalidated their graph managers. The failure and recovery checks are in `peer-rank0.json` and `peer-rank1.json` in the archive. The historical CPU/Gloo and CUDA summaries were 482 passed with 8 skips, and 77 passed, respectively.

## How to check the results

The [verification script](verify_media.py) compares the archived MP4s within each study and resolution. Running it without options uses the Python standard library. The `--decode` option compares every RGB24 frame and stereo PCM checksum with its record. The reference environment used Python 3.12, PyAV 19.0.2 and NumPy 2.3.5. Use `--originals` to also compare the archived H200 copies with the four GitHub attachments over the network. All other checks can run offline.

```sh
python verify_media.py
python verify_media.py --decode
```

The MP4s are separate from the record archive. With this directory checked out, verify the files and reproduce the source comparison as follows.

```sh
sha256sum -c SHA256SUMS
cmp A800-20261229/baseline/full.mp4 A800-20261229/candidate/full.mp4
cmp A800/baseline/full.mp4 A800/candidate/full.mp4
python -m zipfile -e A800/run-records.zip records
git hash-object -t commit records/revisions/d74ba8b36700.commit
git hash-object -t commit records/revisions/126e2c37d9bb.commit
head -n 3 records/revisions/*.commit
```

To repeat the decoded comparison with PyAV, NumPy and Pillow, copy the two MP4s into the extracted directory. The original script writes its own JSON and PNG files beside its inputs. Preserve the archive as the reference copy.

```sh
cp A800/baseline/full.mp4 records/baseline/full.mp4
cp A800/candidate/full.mp4 records/candidate/full.mp4
(cd records && python check_media.py.txt 540p baseline/full.mp4 candidate/full.mp4)
```

The A800 comparison tests output equality for this input. One run per revision cannot establish a speedup. All end-to-end video requests used encoder TP4. The separate [TP1 probe](merge-checks/tp1-comparison.json) covers placement decisions with a 1 GiB stand-in.
