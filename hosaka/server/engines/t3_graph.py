"""Chatterbox's T3 decode loop, replayed as one CUDA graph per speech token.

chatterbox-streaming's T3.inference runs HF Llama from Python for every speech token:
about 36 ms of kernel launches a step on this machine, while the card works for a few,
so T3 made 21 to 28 tokens a second and speech needs 25 for every second of audio. Here
the KV cache is a StaticCache of fixed size, the prompt runs as before, and one decode
step (the forward pass, CFG, temperature, repetition penalty, top-p, the sample and the
next token's embedding) is captured once and replayed: about 160 tokens a second
(measured 2027-01-02). Sampling is chatterbox-streaming 0.1.3's; its repetition penalty
is kept as a mask of the ids seen so far, which gives what HF's gather and scatter over
the generated ids give. Anything this loop does not cover goes to the package's own.
"""

import sys

import torch
from transformers.cache_utils import StaticCache
from transformers.generation.logits_process import TopPLogitsWarper

# Cache length: a fragment at the 280-character cap makes a prompt of about 330 tokens,
# and T3 samples up to 1000 speech tokens after it. About 0.4 GB of the card in fp16.
MAX_LEN = 1500
TOP_P = 0.8  # chatterbox-streaming's T3.inference defaults, which generate() keeps
REPETITION_PENALTY = 2.0


def penalize_repeats(x: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """HF's repetition penalty, for ids marked in `seen` (a bool mask over the vocab)."""
    return torch.where(seen, torch.where(x < 0, x * penalty, x / penalty), x)


class GraphT3:
    """Stands in for T3.inference (install() puts it there)."""

    def __init__(self, t3, max_len: int = MAX_LEN):
        self.t3, self.max_len = t3, max_len
        self.original = t3.inference
        dev, dt = t3.device, next(t3.tfmr.parameters()).dtype
        self.device = dev
        self.cache = StaticCache(
            config=t3.cfg, batch_size=2, max_cache_len=max_len, device=dev, dtype=dt
        )
        self.emb = torch.zeros(2, 1, t3.cfg.hidden_size, dtype=dt, device=dev)
        self.cp = torch.zeros(1, dtype=torch.long, device=dev)  # cache position
        self.pos = torch.zeros(1, 1, dtype=torch.long, device=dev)  # speech position
        self.seen = torch.zeros(1, t3.speech_head.out_features, dtype=torch.bool, device=dev)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.cfg_w = torch.zeros((), dtype=dt, device=dev)
        self.temp = torch.ones((), dtype=dt, device=dev)
        self.top_p = TopPLogitsWarper(top_p=TOP_P)
        self.graph = None
        self.broken = False  # capture failed once: the package's loop from then on

    def _sample_and_advance(self, logits: torch.Tensor) -> None:
        cond, uncond = logits[0:1], logits[1:2]
        x = cond + self.cfg_w * (cond - uncond)
        x = penalize_repeats(x / self.temp, self.seen, REPETITION_PENALTY)
        x = self.top_p(None, x)
        tok = torch.multinomial(torch.softmax(x, dim=-1), num_samples=1)
        self.seen.scatter_(1, tok, True)
        self.tok.copy_(tok)
        e = self.t3.speech_emb(tok) + self.t3.speech_pos_emb.emb(self.pos)
        self.emb.copy_(torch.cat([e, e]))  # the same token for both CFG rows
        self.pos.add_(1)

    def _step(self) -> None:
        out = self.t3.tfmr(
            inputs_embeds=self.emb,
            past_key_values=self.cache,
            cache_position=self.cp,
            use_cache=True,
        )
        logits = self.t3.speech_head(out.last_hidden_state)[:, -1, :]
        self.cp.add_(1)
        self._sample_and_advance(logits)

    def _capture(self) -> None:
        # Capture needs only the buffers' addresses: run on dummy state, reset before use.
        self.cp.fill_(self.max_len - 8)
        self.pos.fill_(1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up outside the graph, as CUDA graphs require
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        self.cp.fill_(self.max_len - 8)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step()
        self.graph = graph

    def inference(
        self, *, t3_cond, text_tokens, max_new_tokens=None, temperature=0.8, cfg_weight=0.0, **other
    ):
        t3 = self.t3
        max_new_tokens = max_new_tokens or t3.hp.max_speech_tokens
        kw = dict(
            t3_cond=t3_cond,
            text_tokens=text_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cfg_weight=cfg_weight,
            **other,
        )
        if other or self.broken:  # generate() sends none of the other knobs
            return self.original(**kw)
        with torch.inference_mode(), torch.cuda.device(self.device):
            from chatterbox.models.t3.t3 import _ensure_BOT_EOT

            _ensure_BOT_EOT(text_tokens, t3.hp)
            tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=self.device)
            bos = t3.hp.start_speech_token
            embeds, _ = t3.prepare_input_embeds(
                t3_cond=t3_cond,
                text_tokens=tokens,
                speech_tokens=bos * torch.ones_like(tokens[:, :1]),
            )
            bos_t = torch.tensor([[bos]], dtype=torch.long, device=self.device)
            bos_embed = t3.speech_emb(bos_t) + t3.speech_pos_emb.get_fixed_embedding(0)
            inputs = torch.cat([embeds, torch.cat([bos_embed, bos_embed])], dim=1)
            n_prompt = inputs.size(1)
            if n_prompt + max_new_tokens > self.max_len:
                return self.original(**kw)
            if self.graph is None:
                try:
                    self._capture()
                except RuntimeError as exc:
                    self.broken = True
                    print(
                        f"hosaka: T3 graph capture failed, using the package's loop: {exc}",
                        file=sys.stderr,
                    )
                    return self.original(**kw)
            self.cache.reset()
            self.seen.zero_()
            self.seen[0, bos] = True  # the package's generated ids start with BOS
            self.cfg_w.fill_(cfg_weight)
            self.temp.fill_(temperature)
            out = t3.tfmr(
                inputs_embeds=inputs,
                past_key_values=self.cache,
                cache_position=torch.arange(n_prompt, device=self.device),
                use_cache=True,
            )
            logits = t3.speech_head(out.last_hidden_state[:, -1:, :])[:, -1, :]
            self.cp.fill_(n_prompt)
            self.pos.fill_(1)
            self._sample_and_advance(logits)
            stop = t3.hp.stop_speech_token
            predicted = [self.tok.clone()]
            for _ in range(1, max_new_tokens):
                if int(predicted[-1]) == stop:
                    break
                self.graph.replay()
                predicted.append(self.tok.clone())
            return torch.cat(predicted, dim=1)


def install(t3) -> GraphT3:
    """Put a GraphT3 in place of this T3's inference (this instance only)."""
    g = GraphT3(t3)
    t3.inference = g.inference
    return g
