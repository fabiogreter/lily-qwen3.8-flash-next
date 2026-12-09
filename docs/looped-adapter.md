# Optional recurrent-depth adapter and writer projection

This path integrates the slider v3 Looped Qwen3.8-Flash-Next recipe with
Lily's existing q4-xl base. It performs no training and does not edit or
replace the base checkpoint. This is an experimental integration; the
upstream engine's performance reports and the adapter author's task scores
are separate measurements.

## Inputs

Reuse the existing Lily-format q4-xl checkpoint. The adapter directory must
contain the following files (renamed source files, with unchanged bytes):

| Local name | Original source |
| --- | --- |
| `model.safetensors` | sliderforthewin/Looped-Qwen3.8-Flash-Next `ckpt_final.safetensors` |
| `adapter_config.json` | The same repository's `ckpt_final.json` |
| `abliteration_config.json` | Optional lesj0610 direction-source `config.json`; only its `abliteration_config` block is read |

The adapter is pinned to slider revision
`c707de020992f96d20171addb696cf5a1b5938a2`; its SHA256 is
`43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81`.
The direction-source revision is
`8a2952b398448ebd243ba80122a7489fd882d9dd`, with source-file SHA256
`c2a16897f799ae2da4dc47d5f236beed2ba9a59fce0a2a9f571f02033c126a2e`.

A [companion package](https://huggingface.co/postor/Looped-Qwen3.8-Flash-Next-Lily-Adapters)
provides these assets, their original component licenses and provenance.
It is about 281 MB and contains no base weight shards:

```sh
hf download postor/Looped-Qwen3.8-Flash-Next-Lily-Adapters \
  --revision c626f55c733a8c1af8058d3964dcea32b2319648 \
  --local-dir /path/to/looped-adapter
```

Do not overwrite the base checkpoint's `config.json` with the direction
configuration. T=2 and T=3 use the same adapter bytes; no merged full
checkpoint or additional base copy is needed.

## Configuration

```sh
LILY_LOOP_ADAPTER=/path/to/looped-adapter \
LILY_LOOP_PASSES=2 \
LILY_ABLITERATION_CONFIG=/path/to/looped-adapter/abliteration_config.json \
./target/release/lily --model /path/to/lily-q4-xl \
  --bind 127.0.0.1:8000 --max-seq 262144 --cache-bytes 8G \
  --mtp-drafts 0 --max-batch 1 --disk-cache-bytes 0
```

- `LILY_LOOP_ADAPTER` opts into the adapter directory. Without it there is
  no recurrent-depth intervention.
- `LILY_LOOP_PASSES` defaults to 2 when an adapter is supplied. The loader
  admits 1–8 for this recipe. T=1 bypasses all adapter tensor reads and
  loop workspace allocations, regardless of the directory's existence.
- `LILY_ABLITERATION_CONFIG` independently enables writer projection with
  the supplied direction and lambda. Omit it to disable that intervention.

For a base-execution control, omit both intervention variables, or use T=1
with the projection variable absent. Compare with matching MTP, sampling,
cache and context settings. Change configuration by restarting the process;
cached state from another configuration must not be reused.

The looped/abliterated path currently rejects native MTP and multi-session
row decoding. Looped execution also rejects streamed expert loading. DFlash
bridges and LoopCD are inactive. Base execution without either intervention
retains the original engine's capabilities.

## Graph and numerical conventions

The schedule is prelude blocks 0–15 once, core blocks 16–31 T times, then
coda blocks 32–47 once. The first core visit runs frozen base projections.
Later visits apply the trained anchor-grounded workspace entry,
`core_exit` cross-pass mixers and per-pass/remaining-pass-conditioned LoRA.
The first eight coda blocks apply their trained LoRA once. T=2 has 64 logical
blocks; T=3 has 80.

Repeated visits share physical weights but hold independent GDN/QSA state.
Snapshots, persistence and memory accounting follow logical visits. Adapter
loading consumes 854 tensors strictly; nine DFlash-bridge tensors are
explicitly inactive. Unsupported recipes fail instead of being approximated.

Adapter norms use direct gains; base Lily norms keep their zero-centered
`1+weight` convention. LoRA follows the recipe's FP32/BF16 evaluation choice
and rounding points. Fused projections use correctly reordered,
block-diagonal low-rank deltas. Lily's FP32 router convention is retained;
token-for-token or logit parity with the MLX engine is not claimed.

Directional abliteration normalizes the supplied vector in FP32 and applies
`x - lambda * dot(x, direction) * direction` to text embeddings and residual
writers: GDN/QSA output, aggregate MoE output and PLE value projection. The
source configuration uses lambda 1.5. No refusal-rate or quality claim is
made for this port.

Persistence keys include the actual adapter-content hash, direction-config
hash and T when interventions are active. With neither intervention, the
original persistence format remains unchanged. Extra model-owned weights
and workspace are included in resident-memory accounting.

## Validation status

The initial integration was built on M5 Max, 40 GPU cores, 128 GB unified
memory. Five targeted GPU-operation tests and two schedule/cache-accounting
tests passed before this upstream rebase; short T=2 requests exercised
ordinary responses, streaming and prefix reuse. T=3 was used through the
local service. These observations do not establish broad quality or a
controlled performance comparison.

The PR is a draft pending the full contribution gates: rerunning the suite
on the rebased tree (including the new 8/9-row route-boundary cases),
checkpoint-backed base-path numerical regression and a four-layer reference
comparison, and interleaved A/B measurements if performance claims are to be
made. No new model inference or benchmarks were run to prepare this PR.

## Sources and licenses

Thanks to Fabio Greter for the Qwen3.8 engine and q4-xl conversion, and to
Perplexity for Lily's foundation.

- [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
  and [Jason Titus's implementation](https://github.com/jasontitus/loopedqwen-next)
  supply the merged adapter recipe; their upstream credits
  [alesha-pro](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
  for its trained recurrence scaffold.
- [AikoKiss's Looped FP4 Abliterated r2](https://huggingface.co/AikoKiss/Looped-Qwen3.8-Flash-Next-FP4-Abliterated-r2)
  was a reference for combining looping and abliteration. This integration
  loads the slider adapter, not Aiko's adapter or FP4 weight files.
- [lesj0610's projection implementation](https://github.com/lesj0610/fp4local-abliterated)
  and [direction configuration](https://huggingface.co/lesj0610/Qwen3.8-Flash-Next-FP4-Local-Abliterated)
  provide the runtime intervention; the direction is credited upstream to
  [windowsxp811203](https://huggingface.co/windowsxp811203/Qwen3.8-Flash-Next-Abliterated).

Engine additions are Apache-2.0. The adapter retains MIT, and the separately
downloaded base and direction configuration retain their source model
licenses. Engine licensing does not relicense those assets; their license
texts are included in the companion package. No weights or direction vector
are committed to this source repository.
