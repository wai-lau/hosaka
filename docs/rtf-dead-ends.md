# RTF: measured dead ends and untried levers

Audible gaps are almost always underrun: generation falls behind playback, so the
question becomes how fast generation can go (RTF = generate-wall / audio-seconds). These
are the speed-ups already measured and rejected, and the ones still open.

## Measured dead ends (do not re-attempt)

These were measured when the Charlie path ran at RTF ~1.1 to 1.3, before the levers below
that worked (it is about 0.35 since 2027-01-02). Three ways to put the GPU's idle time to
work (it sat near 26% utilization) were rejected.

- Stage overlap (RVC while the next source generates) is not worth it. The per-fragment
  split is Chatterbox source generation 89%, RVC + resample + ffmpeg 11%. Overlapping
  the two GPU stages hides only the 11% (ideal RTF 0.96 against 1.08), which does not
  justify destabilizing the `Semaphore(1)` and the watchdog.
- Two concurrent Chatterbox workers are worse. A spike with two model instances running
  `generate()` in parallel, measured twice, gave 0.75x and 0.90x: concurrent ran slower
  than sequential both times. The idle is latency bubbles between tiny dependent
  autoregressive T3 kernels, so a second CUDA stream contends for SMs and bandwidth
  instead of filling them. `nvidia-smi` util% is not usable headroom for autoregressive
  decode.
- `torch.compile` on T3 is slower. A spike with `torch.compile(m.t3, ...)`, in
  reduce-overhead and in default mode, both with `dynamic=True`, gave 0.88x each time.
  The autoregressive sampling loop and the growing KV cache force graph breaks, and the
  compile and dynamic machinery adds net cost. Don't retry compile on the whole T3
  module.

The structural reason, from the spikes: `t3.tfmr` is an HF `LlamaModel`, and
`cfg_weight` makes every T3 step two forward passes (conditional and unconditional, as a
batch of two). Neither parallelism nor compile touches that.

## Levers that worked

- Skip chatterbox-streaming's alignment spy (`CHATTERBOX_SKIP_ALIGNMENT_SPY`,
  2027-01-02). Every `T3.inference` call built an analyzer that hooked layer 9 (a copy of
  its attention to the CPU at each step, never removed, so each line slowed the next until
  a restart) and asked all 30 layers for their attention, which forced eager attention
  instead of SDPA. Nothing read it: the analyzer's check is commented out in that
  package. Skipped, over 12 lines per voice with the same seeds, off a busy core:

  | Voice (Chatterbox part) | Old tokens/s | New tokens/s | Old RTF | New RTF |
  |---|---|---|---|---|
  | Clank | 21.2 | 28.0 | 1.38 | 1.10 |
  | Charlie's source | 23.3 | 28.4 | 1.20 | 1.02 |

  Voice likeness to the old build's takes: 0.998 and 0.994; the old build against itself
  with other seeds: 0.994 and 0.976. The recognizer heard the same words.
- Replay T3's decode step as a CUDA graph (`CHATTERBOX_T3_GRAPH`,
  `hosaka/server/engines/t3_graph.py`, 2027-01-02). The step was launch-bound: a Python
  pass over HF Llama, about 36 ms of kernel launches for a few ms of card work. With a
  StaticCache and the whole step (forward, CFG, penalty, top-p, sampling, next embedding)
  captured once, T3 makes about 160 tokens a second against 28, and S3Gen (about 0.75 s
  a fragment) is now the larger part. Chatterbox RTF, same 12 lines and seeds:

  | Voice (Chatterbox part) | Old RTF | New RTF | Likeness to old takes |
  |---|---|---|---|
  | Clank | 1.38 | 0.35 | 0.997 |
  | Charlie's source | 1.20 | 0.27 | 0.988 |

  This is not the `torch.compile` dead end above: no compile, one fixed-shape step.
- Replay S3Gen's flow estimator as CUDA graphs per length bucket (`CHATTERBOX_S3GEN_GRAPH`,
  `hosaka/server/engines/s3gen_graph.py`, 2027-01-02). Its ten solver steps took 0.56 s a
  fragment whatever the length; padded to a multiple of 128 frames (masked, and the
  estimator is causal with per-frame LayerNorm) they take about 0.2 s. Chatterbox RTF
  0.35 to 0.22 (Clank) and 0.27 to 0.20 (Charlie's source), likeness 0.998 and 0.992,
  same tokens.

## Levers not yet tried

Each is a quality or risk tradeoff and needs its own spike.

- Lower or disable `cfg_weight`. This skips the unconditional pass (about 2x decode) but
  changes voice adherence and emotion, so A/B it before shipping.
- Batch fragments into one `generate()`. This widens each kernel instead of adding a
  contending stream. Whether chatterbox-streaming supports it is unverified.
- Cap T3's maximum decode tokens (it samples up to 1000 per fragment) if it
  over-generates.

With both graphs, T3 (about 0.6 s for a 3 s fragment) is the larger part again, then the
flow (0.2 s), the vocoder (0.05 s), and for Charlie the RVC sidecar.
