"""Fixed-length music-code generation for ACE Music Flash.

`FlashLM.generate_stage` stops at the first STOP/EOS token. Long ABC scores,
anchors and seamless prefixes bias the model to end the song early, which
either aborts the whole render or leaves a segment shorter than its timeline.

This module holds a music-only twin of that decode loop with the STOP rows
masked to -inf (the same strategy upstream ACE uses for fixed-length edits),
so a request for N frames always yields exactly N music codes. When the
installed ComfyUI already exposes `generate_stage(..., fixed=True)`, that path
is used directly.

`encode_with_fixed_codes()` patches an encoder's `_run_stage` for the music
stage while `clip.encode_from_tokens_scheduled()` runs, so every caller keeps
the normal prompt/lyric/plan encoding and only the code stage is replaced.
"""
from contextlib import nullcontext
import inspect
import math

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import comfy.model_management as mm
import comfy.model_prefetch as prefetch
import comfy.ops
import comfy.utils
from comfy.model_state import ModelState
from comfy.text_encoders import ace_music_flash as flash
from comfy.text_encoders.llama import KVCacheModel, rope_matrix


def generate_music_stage(lm, prefix, limit, seed, device, dtype, tokenizer, sampling=None, loop_depth=2):
    """Generate exactly `limit` music codes (0..32767) continuing `prefix` token ids.

    `lm` is the FlashLM module (AceMusicFlashTextEncoder.lm). STOP tokens are
    masked out of the logits, so the model cannot end the stream early.
    """
    try:
        supports_fixed = "fixed" in inspect.signature(lm.generate_stage).parameters
    except (TypeError, ValueError):
        supports_fixed = False
    if supports_fixed:
        return lm.generate_stage(prefix, limit, "music", seed % (2 ** 64), device, dtype,
                                 tokenizer, sampling, loop_depth, fixed=True)

    k, p, temperature, window, penalty = sampling or flash.SAMPLING_DEFAULTS["music"]
    k = k if k > 0 else flash.VOCAB
    p = p if p > 0 else 1.0
    layers = list(lm.layers[:8]) + list(lm.layers[8:16]) * loop_depth + list(lm.layers[16:])
    capacity = min(len(prefix) + limit, lm.initial_state.num_embeddings)
    if len(prefix) >= capacity:
        raise ValueError(
            f"ACE Music Flash prompt exceeds the loop position table "
            f"({len(prefix)} + {limit} > {lm.initial_state.num_embeddings} tokens); "
            "shorten the score or split the track into segments")
    state = ModelState()
    cache = KVCacheModel(flash.Qwen35.init_layer_caches(lm.config, layers, 1, capacity, device, dtype)).load(state, device)
    try:
        with torch.inference_mode():
            positions = torch.arange(capacity, device=device)[None]
            rotary = rope_matrix(lm.compute_freqs_cis(positions, device))
            buffers = lm.init_decode_buffers(1, device, dtype, len(layers))
            tokens = torch.tensor([prefix], dtype=torch.long, device=device)
            generator = torch.Generator(device=device).manual_seed(seed)
            stop_count = len(flash.STOPS)
            ids = torch.cat((tokens.new_tensor(flash.STOPS), torch.arange(flash.MUSIC_START, flash.VOCAB, device=device)))
            head = lm.embed_tokens(ids, out_dtype=dtype)
            logits = torch.empty((len(ids),), device=device, dtype=torch.float32)
            history = []
            limit = min(limit, capacity - len(prefix))
            generated = torch.empty((limit,), device=device, dtype=torch.long)
            step_index = torch.zeros((1,), device=device, dtype=torch.long)
            next_token = torch.empty((1, 1), device=device, dtype=torch.long)
            head_input = torch.empty_like(buffers[0])
            penalize = window > 0 and penalty != 1.0
            if penalize:
                window = min(window, limit)
                # The extra count slot pads the window without penalizing a real token.
                recent = torch.full((window,), logits.numel(), device=device, dtype=torch.long)
                counts = torch.zeros((logits.numel() + 1,), device=device, dtype=torch.long)
                scales = logits.new_tensor([
                    penalty ** count if penalty <= 1.0 or count * math.log2(penalty) < 128 else math.inf
                    for count in range(window + 1)])
                one = torch.ones((1,), device=device, dtype=torch.long)

            def sample():
                logits.copy_(F.linear(head_input, head).flatten())
                logits[:stop_count].fill_(-math.inf)  # never emit STOP, keep generating music
                if penalize:
                    scale = scales[counts[:-1]]
                    logits.copy_(torch.where(logits < 0, logits * scale, logits / scale))
                if temperature > 0:
                    probs = (logits / temperature).softmax(-1)
                    values, order = probs.sort(descending=True, stable=True)
                    keep = values.cumsum(0)[:k] - values[:k] < p * values.sum()
                    values = values[:k] * keep
                    distribution = probs.new_zeros(flash.VOCAB)
                    rows = ids[order[:k]]
                    distribution.scatter_(0, rows, values / values.sum())
                    next_token.copy_(torch.multinomial(distribution, 1, generator=generator).view(1, 1))
                else:
                    token = logits.argmax()
                    next_token.copy_(ids[token].view(1, 1))
                generated.index_copy_(0, step_index, next_token.flatten())
                if penalize:
                    slot = step_index % window
                    counts.scatter_add_(0, recent.gather(0, slot), -one)
                    row = next_token - flash.MUSIC_START + stop_count
                    recent.scatter_(0, slot, row.flatten())
                    counts.scatter_add_(0, row.flatten(), one)
                step_index.add_(1)

            bar = comfy.utils.ProgressBar(limit)
            label = "ACE Music Flash music tokens"
            with tqdm(total=limit, desc=label, unit="token", disable=not comfy.utils.PROGRESS_BAR_ENABLED) as console:
                for i in range(limit):
                    mm.throw_exception_if_processing_interrupted()
                    with prefetch.malloc_graph_scope(device) if i and prefetch.malloc_graph_enabled(device) else nullcontext():
                        head_input.copy_(lm.step(tokens, layers, cache.caches, rotary, buffers))
                        queue = prefetch.make_prefetch_queue([lm.embed_tokens], device, {"prefetch_dynamic_vbars": True})
                        prefetch.prefetch_queue_pop(queue, device, lm.embed_tokens, dtype, core=sample,
                                                    enable_graph=True, generator=generator, malloc_scope="head")
                        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="head")
                    tokens = next_token
                    if (i + 1) % 8 == 0 or i + 1 == limit:
                        for token in generated[len(history):i + 1].tolist():
                            bar.update(1)
                            console.update(1)
                            history.append(token - flash.MUSIC_START + stop_count)
                console.total = console.n
            return [v - stop_count for v in history]
    finally:
        prefetch.cleanup_prefetch_queues()
        state.release()


def encode_with_fixed_codes(clip, tokens, shared_codes=None):
    """`clip.encode_from_tokens_scheduled(tokens)` with the music stage forced to
    an exact code length.

    shared_codes: if given, the music stage returns this list/tensor instead of
    generating (used by seamless to attach one shared code stream to every
    segment conditioning).
    """
    lm = clip.cond_stage_model
    if not hasattr(lm, "_run_stage"):
        raise ValueError("Connect the CLIP of an ACE Music Flash checkpoint")
    original = lm._run_stage
    had_own = "_run_stage" in vars(lm)
    previous = vars(lm).get("_run_stage")

    def run_stage(tokens_arg, prefix, stage, limit, seed, sampling=None):
        if stage != "music":
            return original(tokens_arg, prefix, stage, limit, seed, sampling)
        if shared_codes is not None:
            return shared_codes
        tokenizer = tokens_arg["tokenizer"].lm
        ids = tokenizer.encode(prefix, add_special_tokens=False).ids
        stage_sampling = sampling or tokens_arg.get("sampling", {}).get(stage)
        device = torch.device(lm.execution_device)
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
        with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(lm, device):
            return generate_music_stage(lm.lm, ids, limit, seed % (2 ** 64), device, dtype, tokenizer,
                                        stage_sampling, tokens_arg.get("loop_depth", 2))

    lm._run_stage = run_stage
    try:
        return clip.encode_from_tokens_scheduled(tokens)
    finally:
        if had_own:
            lm._run_stage = previous
        else:
            del lm._run_stage
