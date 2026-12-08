# RTF: measured dead ends and untried levers

Audible gaps are almost always underrun: generation falls behind playback, so the
question becomes how fast generation can go (RTF = generate-wall / audio-seconds). These
are the speed-ups already measured and rejected, and the ones still open.

## Measured dead ends (do not re-attempt)

The Charlie path runs at RTF ~1.1 to 1.3 when healthy. Three ways to put the GPU's idle
time to work (it sits near 26% utilization) were measured and rejected.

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

The structural reason, from the spikes: `t3.tfmr` is an HF `LlamaModel` forced onto
manual (eager) attention, because Chatterbox requests `output_attentions=True` for its
alignment hook (the same hook that pins transformers to 4.46.3). Every T3 step therefore
runs slow attention, and `cfg_weight` makes it two forward passes per step (conditional
and unconditional). Those are the real costs, and neither parallelism nor compile
touches them.

## Levers not yet tried

Each is a quality or risk tradeoff and needs its own spike.

- Lower or disable `cfg_weight`. This skips the unconditional pass (about 2x decode) but
  changes voice adherence and emotion, so A/B it before shipping.
- Batch fragments into one `generate()`. This widens each kernel instead of adding a
  contending stream. Whether chatterbox-streaming supports it is unverified.
- Cap T3's maximum decode tokens (it samples up to 1000 per fragment) if it
  over-generates.

Otherwise treat RTF ~1.1 as the floor and make playback gapless by pre-buffering (a lead
proportional to length, or the whole utterance) instead of chasing throughput. Injected
dash pauses also add free buffer. The banked win is Charlie `speed` 1.1, which is
gapless; it is not a throughput gain.
