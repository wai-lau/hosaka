"""S3Gen's flow estimator as CUDA graphs, one per length bucket.

S3Gen turns Chatterbox's speech tokens into a mel spectrogram by running its estimator
(a causal U-Net with attention) ten times, once per solver step, then the vocoder. Like
T3, each step was a Python pass of small kernel launches: 0.56 s a fragment whatever its
length. Replayed as a graph, the ten steps take about 0.2 s (measured 2027-01-02).

A graph needs fixed shapes, so each input is padded on the right to a multiple of
BUCKET frames, with the padding masked. The estimator is causal, uses LayerNorm (per
frame) and masks its attention, so the padding leaves the real frames as they were,
to fp16 rounding (mean difference 0.04% of the output's size, measured). The graphs
share one memory pool: each replay's output is copied out before the next replay.
"""

import sys

import torch

BUCKET = 128  # frames; fragments differ by up to ~1500 frames, so about a dozen graphs
# Lengths captured at warm-up: the estimator sees the voice's reference (up to ~500 frames,
# 10 s at 50 frames a second) plus the fragment (280 characters, the cap, is ~900 frames).
# A capture on first use cost the first request after a restart ~2 s (first sound 2.8 s
# against 0.8 s warm, measured 2027-01-02); longer inputs are still captured when they come.
WARM_FRAMES = 1536


def plain_attention_masks() -> None:
    """Let the estimator build its attention masks without chatterbox's check for a row
    that is all padding, whose .item() stops a graph capture. With no chunking (the
    decoder passes static_chunk_size 0) the mask is the input's own, as the check leaves
    it whenever a fragment has any frames."""
    import chatterbox.models.s3gen.decoder as dec

    orig = dec.add_optional_chunk_mask
    if getattr(orig, "_plain", False):
        return

    def plain(
        xs,
        masks,
        use_dynamic_chunk,
        use_dynamic_left_chunk,
        decoding_chunk_size,
        static_chunk_size,
        num_decoding_left_chunks,
        *args,
        **kwargs,
    ):
        if not use_dynamic_chunk and static_chunk_size == 0:
            return masks
        return orig(
            xs,
            masks,
            use_dynamic_chunk,
            use_dynamic_left_chunk,
            decoding_chunk_size,
            static_chunk_size,
            num_decoding_left_chunks,
            *args,
            **kwargs,
        )

    plain._plain = True
    dec.add_optional_chunk_mask = plain


class GraphEstimator:
    """Stands in for the estimator's forward (install() puts it there)."""

    def __init__(self, estimator, bucket: int = BUCKET):
        self.forward = estimator.forward
        self.bucket = bucket
        self.graphs = {}  # padded length -> (graph, input buffers, output)
        self.pool = torch.cuda.graph_pool_handle()
        self.broken = False  # a capture failed once: plain calls from then on

    def _capture(self, inputs, length):
        def buf(a, long_axis):
            shape = (*a.shape[:-1], length) if long_axis else a.shape
            return torch.zeros(shape, dtype=a.dtype, device=a.device)

        bufs = [buf(a, a.dim() == 3) for a in inputs]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):  # warm-up outside the graph, as CUDA graphs require
                self.forward(*bufs)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self.forward(*bufs)
        return graph, bufs, out

    def warm(self, like, max_frames: int = WARM_FRAMES) -> None:
        """Capture every bucket up to max_frames now, from dummy inputs shaped like the
        estimator's (like: its weight, for dtype and device)."""
        if self.broken:
            return

        def z(*shape):
            return torch.zeros(shape, dtype=like.dtype, device=like.device)

        with torch.inference_mode():
            for length in range(self.bucket, max_frames + 1, self.bucket):
                if length in self.graphs:
                    continue
                inputs = (
                    z(2, 80, length),
                    z(2, 1, length),
                    z(2, 80, length),
                    z(2),
                    z(2, 80),
                    z(2, 80, length),
                )
                try:
                    self.graphs[length] = self._capture(inputs, length)
                except RuntimeError as exc:
                    self.broken = True
                    print(
                        f"hosaka: S3Gen graph capture failed, running it plain: {exc}",
                        file=sys.stderr,
                    )
                    return

    def __call__(self, x, mask, mu, t, spks=None, cond=None):
        inputs = (x, mask, mu, t, spks, cond)
        if self.broken or any(a is None for a in inputs):
            return self.forward(*inputs)
        n = x.size(2)
        length = -(-n // self.bucket) * self.bucket
        entry = self.graphs.get(length)
        if entry is None:
            try:
                entry = self.graphs[length] = self._capture(inputs, length)
            except RuntimeError as exc:
                self.broken = True
                print(
                    f"hosaka: S3Gen graph capture failed, running it plain: {exc}", file=sys.stderr
                )
                return self.forward(*inputs)
        graph, bufs, out = entry
        for b, a in zip(bufs, inputs, strict=True):
            if a.dim() == 3:  # (batch, channels, frames): the real frames, then zeros
                b[..., :n].copy_(a)
                b[..., n:].zero_()
            else:
                b.copy_(a)
        graph.replay()
        return out[..., :n].clone()


def install(s3gen) -> GraphEstimator:
    """Put a GraphEstimator in place of this S3Gen's estimator forward."""
    plain_attention_masks()
    est = s3gen.flow.decoder.estimator
    g = GraphEstimator(est)
    est.forward = g
    return g
