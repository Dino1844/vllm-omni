# MiniMax-H3 multi-window request isolation

Local real-weight check for [vllm-project/vllm-omni#11598](https://github.com/vllm-project/vllm-omni/pull/11598). The baseline is `c8f6398df` with #11597. The fix is `7e439eff0`. Each server used two A800 80 GB GPUs, a single combined stage, DP2, TP1, DiT weight AllGather and local encoding.

## Same request, different response

B asks for a white rabbit in a snowy forest. A asks for a red sailboat at sea. Both screenshots show the response to **B in AB** at 14 s, frame 336 counting from zero. The clips cover 12–16.5 s, including the second join at 12.25 s. Each clip uses H.264 video and the original AAC packets. The PNGs are exact RGB frames from the original responses.

| Before | After |
| --- | --- |
| ![B returned A's sailboat](before.png) | ![B returned its own rabbit](after.png) |
| [Before with audio](before.mp4) | [After with audio](after.mp4) |

## What was compared

1. Send A and B separately to a control server. On another server with the same settings, submit both prompts concurrently in each order. Repeat on both revisions. Use the same checkpoint, seed `11598`, 20 steps, 512 × 288, 24 fps and in-request continuation. The 16 s request aligns to 396 frames (16.5 s). The workers processed frames `[0,158)`, `[136,294)`, `[272,396)` with 22 frames of overlap. Reversing the order swapped the two ranks' assignments.
2. Compare every original response against both controls. Check all 396 RGB frames and 528,000 PCM samples per channel at 32 kHz stereo, then repeat on each output segment split at frames 158 and 294. Standalone A and B stayed identical across revisions. Both paired orders matched the first prompt twice on the baseline (2/4 correct). All four responses matched their own controls after the fix. The original MP4 SHA-256 values show the same pattern.
3. On the fixed revision, also submit incompatible plans together at two steps. A uses 158-frame windows and B uses 277-frame windows, both with 22-frame overlap. Worker traces show separate single-request waves in both orders. All four outputs matched their respective two-step controls.

[Request results](requests.csv) give the matching control for each stream and the SHA-256 of each original response. [Verification details](verification.json) include the inputs, observed windows, decoded stream hashes and per-segment matches. The client was interrupted while waiting for BA and standalone B. Those cases were rerun on both revisions. The tables include only the 18 complete HTTP 200 responses. This check covers output isolation on the combined server. It does not measure throughput or full-step quality.
