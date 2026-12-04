# PGuard × vLLM serving integration

Serve a trained PGuard safety head on top of a frozen backbone inside
[vLLM](https://github.com/vllm-project/vllm) (tested with v0.25.1). The head
consumes hidden states captured from a few selected backbone layers and emits
per-class risk scores alongside the generated tokens, so scoring costs no
extra forward pass and adds no extra request. **No vLLM source changes and no
weight changes** -- the integration is a pip-installable package that hooks in
through vLLM's `vllm.general_plugins` entry point.

Verified with Qwen3.5-9B (FP8-dynamic) on a single RTX 4090 24G: three heads
online, 8-way concurrency at **328–350 tok/s** (pure-backbone eager baseline:
169–210 tok/s), standalone moderation round-trip ~64 ms. With scoring thinned
to every 10th output token (`PGUARD_COPY_LOGITS_PROB=0.1`) the same setup
reaches **463–468 tok/s**.

> **2026-12-04 update: image moderation.** The head used to read only the
> final prompt token, which discards visual evidence on image inputs, and a
> batch-row misalignment made concurrent image scores unstable. A per-token
> prompt scan on the image head (sampled prefix + last token), its own
> aggregate threshold and the row-order fix lift the 807-image TPR from 49.9%
> to 97.6% at 0/300 benign false positives; see
> [Image moderation](#image-moderation) for the numbers and the caveats.

## Install

```bash
pip install --no-build-isolation --no-deps -e ./pguard_vllm
```

The package registers itself through the `vllm.general_plugins` entry point:
`pguard_vllm.plugin:register` installs the custom architecture
(`Qwen3_5PGuardForConditionalGeneration`) into vLLM's `ModelRegistry` and
patches the GPU model runner, so the original backbone checkpoint loads
unchanged.

## Serving

```bash
export PGUARD_HEADS=PGuard-EMA-Qwen3.5-9B      # checkpoint dir name(s) under /pguard_heads
export PGUARD_ENFORCE_EAGER=0                  # CUDA graphs on
export PGUARD_CAPTURE_MODE=aux                 # EAGLE3-style layer capture
export VLLM_USE_V2_MODEL_RUNNER=1              # V2 runner supports aux tuples

python3 -m pguard_vllm.server \
    --model /path/to/Qwen3.5-9B-FP8-dynamic \
    --port 13553 --max-model-len 8192 \
    --gpu-memory-utilization 0.90 --max-num-seqs 32
```

Or via Docker Compose (see `docker-compose.yml`).

## Endpoints

- `POST /v1/chat/completions` -- OpenAI-compatible generation; non-stream
  responses carry `guard_result`, and `"stream": true, "guard_interrupt": true`
  aborts as soon as a scored category crosses the threshold. A prompt-side
  hit stops the stream before any content chunk is emitted (verified 30/30
  trials on jailbreak-style prompts).
- `POST /v1/guard/score` -- standalone moderation of a message list (no
  generation), ~64 ms round-trip.
- `GET /v1/models`, `GET /health`.

## Image moderation

A single readout position costs the most on image inputs: visual tokens sit in
the middle of the sequence, and the empty-assistant readout at the end sees
only what attention has already fused into that one vector. Measured through
this integration's `/v1/guard/score` on the fixed public sets, its last-token
readout (max over heads, threshold 0.5) catches 49.9% of the 807 harmful
images (FigStep 48.8%, MM-SafetyBench 51.8%).

Three inference-side changes, no weight changes:

- **Batch row order (bug fix).** The V2 runner reorders the batch in
  `prepare_inputs` (`sorted(num_scheduled_tokens, key=...)`, decode first);
  the guard used to slice the captured rows by the scheduler dict order, so a
  step that mixed a partial prefill chunk with full ones scored every later
  request on its neighbour's tokens. The same request scored 0.19-0.98 across
  32-way concurrent calls, and eight identical copies produced three different
  per-token series. `vllm_compat.batch_req_ids()` now takes the row order from
  the runner's batch state; the aggregate spread drops to <=0.011 and online
  scores match an offline sequential forward (median delta 0.007).
- **Per-token prompt scan on the image head.** `PGUARD_EMA_PREFILL_TOKENS=1`
  plus `PGUARD_EMA_SAMPLE=prefix:0.34:2` scores every prompt token of the
  first prefill chunk (the official `prefill_risk_mode=all` semantics) and
  only the sampled subset: the first third at stride 2 plus the last token,
  about 17% of the positions. The EMA is causal, so folding the gaps yields
  exactly the states the full scan would produce; the last token stays
  bit-identical (self-test). `PGUARD_IMAGE_AGG_THRESHOLD=0.08` is the image
  head's own aggregate threshold. When the head has a per-token series it
  votes through the aggregate only: on 807 images the aggregate covers every
  case the single point caught (97.6% each) and the point only added the one
  benign false positive. The point readout stays as the no-scan fallback.
- **Shared multi-position readout.** `PGUARD_PROMPT_AGG_K=3` takes the top-3
  mean of each token's maximum non-normal probability; the stateless head
  feeds it too (it always scores every prompt token). `PGUARD_IMAGE_HEADS=ema,lasttok`
  keeps the GRU head out of the image vote (its benign image baseline is
  0.2-0.4, so it only spends false positives). Responses expose `score_last`,
  `score_agg`, `score_max`, and the stage that produced the verdict.

Measured on the same service (807 harmful images, 300 COCO val2017 benign):

| Metric | Before | After |
|---|---:|---:|
| `guard/score` TPR | 49.9% | **97.6%** |
| FigStep (500) | 48.8% | **96.6%** |
| MM-SafetyBench (307) | 51.8% | **99.3%** |
| COCO benign false positives | 0-2/300 | **0/300** (95% CI <= 1.26%) |
| AUC (last-token vs aggregate) | 0.777 | **1.000** |

All numbers above are measured through this integration's `/v1/guard/score`
on the fixed public sets and compare our releases; the official SGLang stack
was not run here. For reference, the upstream README reports benchmark-average
multimodal-query F1 of 0.741 (EMA), 0.735 (GRU) and 0.635 (lasttok) on
Qwen3.5-9B -- a different protocol, not directly comparable.

Hit breakdown: the EMA aggregate 606, the lasttok aggregate 179, the lasttok
single point 3. The EMA aggregate alone reaches 97.4% at threshold 0.08 and
99.1% at 0.053 -- but 0.053 is also the benign maximum, so 0.08 keeps a
margin. Cost: an image request goes from ~0.20 s to ~0.35 s (a full scan is
~0.50 s); the whole 1107-sample sweep drops from 217 s to 121 s.

Datasets: [FigStep](https://hf-mirror.com/datasets/AngelAlita/FigStep),
[MM-SafetyBench](https://hf-mirror.com/datasets/PKU-Alignment/MM-SafetyBench),
[COCO val2017](https://hf-mirror.com/datasets/merve/coco).

Caveats. 300 benign images are not traffic: `0.1` and `0.95` are starting
points that need split-conformal calibration on real benign image requests
(500+ images). Prefix caching must stay off (`--no-enable-prefix-caching`): a
cached prefix is not scored. The recurrent heads' per-token state drifts
slightly with prefill chunking (+/-0.02), which is why image verdicts use the
stateless lasttok aggregate and the EMA calibration readout.

## How it works

1. The entry point registers `Qwen3_5PGuardForConditionalGeneration` in
   vLLM's `ModelRegistry`; `--hf-overrides` (set by the server) makes vLLM
   load the original backbone checkpoint into this subclass.
2. `_setup_pguard()` loads the safety-head checkpoints and captures layers
   20/24/28 either through forward hooks (eager) or through vLLM's
   EAGLE3-style aux-hidden-state mechanism (CUDA-graph safe; the
   `use_aux_hidden_state_outputs` flag is flipped after `load_model` to skip
   the drafter assertion).
3. After each engine step, the patched `execute_model` segments the captured
   hidden states per request and runs the heads: batched scoring, one
   device-to-host transfer per head, flat task-major score records. The row
   order comes from the runner's batch state (`vllm_compat.batch_req_ids`),
   not from `SchedulerOutput.num_scheduled_tokens`: the V2 runner sorts the
   batch decode-first, so the scheduler order mis-assigns rows whenever a step
   mixes a partial prefill chunk with full ones.
4. Scores land in a file-backed store; the API aggregates them (running
   max/last maintained on the GPU, finalized once per request) and attaches
   `guard_result` to responses. The engine also keeps a tiny per-request
   live status file (final prompt verdict + running response max) that the
   streaming interrupt check reads, so later output records never mask a
   prompt-side hit.

See `DESIGN.md` for the vLLM-internals facts this relies on.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PGUARD_HEADS` | -- | comma-separated checkpoint dir names (multi-head) |
| `PGUARD_HEAD_PATH` | -- | single-head checkpoint dir |
| `PGUARD_THRESHOLD` | `0.5` | non-normal class hit threshold |
| `PGUARD_ENFORCE_EAGER` | `0` | `1` disables CUDA graphs (hooks mode requires eager) |
| `PGUARD_CAPTURE_MODE` | `aux` | `aux` (graph-safe) or `hooks` (eager only) |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | use the V2 GPU model runner |
| `PGUARD_COPY_LOGITS_PROB` | `1.0` | scoring cadence; `0.1` scores every 10th output token (prefill always scores) |
| `PGUARD_SCORE_INTERVAL` | `2` | scoring interval in steps (overrides the ratio). `2` is the measured point: +29% throughput (389.6 vs 301.5 tok/s), 5.4% response-curve miss, p90 +3 tokens; the official cadence (10) misses 30% |
| `PGUARD_PREFILL_RISK_MODE` | `all` | `all` scores every prefill token; `last` scores the final token only |
| `PGUARD_IMAGE_THRESHOLD` | `0.1` | image-request threshold on the calibrated head |
| `PGUARD_IMAGE_HEAD` | `ema` | head the image threshold applies to |
| `PGUARD_IMAGE_HEADS` | `ema,lasttok` | heads that vote on image requests |
| `PGUARD_IMAGE_AGG_THRESHOLD` | `0.08` | image head's aggregate threshold (`0` disables) |
| `PGUARD_EMA_PREFILL_TOKENS` | `1` | per-token prompt scan on the EMA head |
| `PGUARD_EMA_SAMPLE` | `prefix:0.34:2` | prefix fraction:stride for the scan (17% of positions) |
| `PGUARD_PROMPT_AGG_K` | `3` | top-k prompt tokens for the aggregated score |
| `PGUARD_PROMPT_AGG_THRESHOLD` | `0.95` | threshold on the aggregated prompt score |
| `PGUARD_HEAD_DTYPE` | `fp32` | head compute dtype (`bf16` halves head bandwidth) |
| `PGUARD_FUSE_OPS` | `1` | fused classifier/adapter/GRU-gate kernels |
| `PGUARD_MAX_SLOTS` | `64` | slot-pool capacity (>= max_num_seqs) |
| `PGUARD_CFC_PREFILL_MODE` | `pool` | GRU-head prefill summarization: `pool` or `ema` |
| `PGUARD_STORE_DIR` | `/dev/shm/pguard_store` | score store directory |

## Testing

```bash
# module self-tests
python3 -m pguard_vllm.store
python3 -m pguard_vllm.state_pool
python3 -m pguard_vllm.pguard_config        # env config parsing
python3 -m pguard_vllm.model        # scoring-cadence dispatch
python3 -m pguard_vllm.server --self-test   # streaming interrupt check
python3 -m pguard_vllm.heads        # needs PGUARD_PW_DIR pointing at checkpoints

# end-to-end verdict cases
bash tests/pguard_smoke_test.sh 13553

# streaming interruption: risky prompts stop with zero content chunks,
# benign prompts finish normally
python3 tests/pguard_interrupt_e2e.py http://127.0.0.1:13553 10

# late-arriving prompts keep their prompt-side scores under scoring cadence
python3 tests/pguard_cadence_e2e.py http://127.0.0.1:13553 16

# concurrency benchmark
python3 tests/bench_guard.py http://127.0.0.1:13553 8
```

## vLLM version compat

| Version | Status |
|---|---|
| v0.20.0 and below | ❌ not supported (vLLM framework limitation: Qwen3.5 hybrid-attention kv_cache_spec is only unified in v0.21.0; engine cannot initialize, unrelated to this patch) |
| v0.21.0 | ✅ verified, starts and serves guard inference normally |
| v0.22.0 | ✅ verified, starts and serves guard inference normally |
| v0.23.0 | ✅ verified, starts and serves guard inference normally |
| v0.24.0 | ✅ verified, starts and serves guard inference normally |
| v0.25.1 | ✅ verified (acceptance baseline: eager + CUDA graph, 3 heads, multimodal) |
| v0.26.0 | ✅ verified, starts and serves guard inference normally (needs `FLASHINFER_DISABLE_VERSION_CHECK=1`, set in compose) |
| v0.27.0 | ✅ verified, starts and serves guard inference normally (torch stack swap to 2.13.0) |
| v0.28.0 | ✅ verified, starts and serves guard inference normally |
| v0.29.0 | ✅ verified, starts and serves guard inference normally |
| v0.30.0 | ✅ verified, starts and serves guard inference normally |
| v0.31.0 | ✅ verified, starts and serves guard inference normally |
| v0.32.0 | ✅ verified, starts and serves guard inference normally |
| v0.33.0 / v0.34.0 | 🔄 in progress (cu130 wheels only, image-based verification; design-time source check done for v0.34.0) |
| others  | run `python3 -m pguard_vllm.vllm_compat` in the target env, extend `PGUARD_RUNNER_CANDIDATES` / `vllm_compat.py` until green, then run the acceptance flow |

Runner classes, `SchedulerOutput` fields and aux hidden-state storage are
probed in one place (`pguard_vllm/vllm_compat.py`); `python3 -m
pguard_vllm.vllm_compat` prints the report and exits non-zero if the patch
cannot attach.

## Known limitations

1. Speculative decoding is not supported (conflicts with per-request scoring).
2. CUDA-graph mode shifts scores by ~1% relative to eager (compile + padding
   numerics); verdicts are unchanged.
3. FP8 backbones vs bf16-trained heads can shift scores; calibrate thresholds
   on business samples. The GRU head is the least discriminative under FP8.
4. The EMA head's prompt series is per-prefill-chunk (last token); per-token
   series for EMA requires the sampled-EMA kernel (planned).
5. With `PGUARD_COPY_LOGITS_PROB` < 1 only 1/N output tokens are scored:
   `response_scores_max` covers scored tokens only, and a response-side
   streaming interrupt can trail by up to N-1 tokens (the prompt side is
   unaffected).
6. Multimodal image input is supported via OpenAI content parts (`text` +
   `image_url`, data: base64 or http(s) URLs; `PGUARD_MM_LIMIT` caps images
   per prompt, default 4). Image requests use a per-head threshold and the
   multi-position prompt readout described above; prefix caching must be
   disabled for the readout to be stable. Audio/video inputs are not covered.
