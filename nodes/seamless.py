"""The "seamless" mode of the Accompaniment node: one growing ABC score, one music-code stream, one render.

1. Each segment may open with anchor bars (from a planner or by hand). The LM
   writes the rest of the segment as a continuation of everything before it;
   when the next segment has anchors, several candidates are tried and the one
   that leads into them best is kept (a crude note/chord heuristic).
2. Music codes are generated segment by segment, each continuing the codes
   already written, with that segment's plan and caption at the prompt start.
3. One DiT render: codes are shared, the segments' text conditioning is blended
   over time by mixing model predictions per latent frame.
"""
import re

import torch

import comfy.model_management as mm
import comfy.ops
import comfy.sample
import comfy.samplers
from comfy.text_encoders import ace_music_flash as flash
from comfy_extras.nodes_ace import flash_sampling

from .accompaniment import (_abc_key, _abc_nominal_seconds, _aligned_offsets, _apply_tension_gain,
                            _apply_transitions, _assemble_timeline, _append_head_bars, _bar_frames,
                            _chunk_plan, _decode_waveform, _downbeat_offsets, _fix_backing_edges,
                            _inherit_overlap_codes, _meter_of, _mix_without_voice, _prepend_tail_bars, _rms,
                            _sdedit_sigmas, _split_abc_voices, parse_segments)
from .duck_mix import duck_waveforms
from .flash_music import encode_with_fixed_codes, generate_music_stage
from .score import open_score, prepare_clip

FPS = 25
VOICES = ("Vocal", "Ins")
NOTE = re.compile(r"([_^=]*)([A-Ga-g])([,']*)")


def parse_voiced_bars(text, voices=VOICES, current=None):
    """Complete bars per voice from an ABC body. The parser starts in `current`
    (the voice the prompt/prefix ended in) and honours every following V: marker
    — including markers with descriptors like `V: Vocal clef=treble ...`.
    'Z4|' counts as four bars; an unfinished trailing bar is dropped."""
    voices = list(voices)
    buffers = {voice: "" for voice in voices}
    current = current if current in buffers else (voices[0] if voices else None)
    for line in (text or "").split("</abc>")[0].splitlines():
        line = line.strip()
        marker = re.match(r"V:\s*(\w+)\b", line)
        if marker:
            current = marker[1] if marker[1] in buffers else None
            continue
        if not line or line.startswith("%") or re.match(r"[A-Za-z]:", line):
            continue
        if current in buffers:
            buffers[current] += line
    bars = {}
    for voice, body in buffers.items():
        bars[voice] = []
        for piece in body.split("|")[:-1]:
            piece = piece.strip(" ]:")
            if not piece:
                continue
            rest = re.fullmatch(r"Z(\d*)", piece)
            bars[voice] += ["Z"] * int(rest[1] or 1) if rest else [piece]
    return bars


def parse_bars(text, current="Vocal"):
    """Complete bars for the standard two voices (Vocal, Ins)."""
    return parse_voiced_bars(text, VOICES, current)


def parse_anchors(text):
    """'### 2' (segment number) or '### end', then V: Vocal / V: Ins bars."""
    anchors = {}
    parts = re.split(r"(?m)^\s*###\s*(\d+|end)\s*$", (text or "").replace("```", ""))
    for key, body in zip(parts[1::2], parts[2::2]):
        bars = parse_bars(body)
        length = max(len(v) for v in bars.values())
        if not length:
            raise ValueError(f"Anchor '{key}' has no complete bar (every bar must end with |)")
        anchors[key if key == "end" else int(key)] = {
            voice: v + ["Z"] * (length - len(v)) for voice, v in bars.items()}
    return anchors


def block(bars, changes=()):
    lines = []
    for voice in VOICES:
        lines += [f"V: {voice}", *changes, "|".join(bars[voice]) + "|"]
    return "\n".join(lines) + "\n"


def _pitches(bar):
    notes = []
    for accidental, letter, octave in NOTE.findall(re.sub(r'"[^"]*"', "", bar)):
        value = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[letter.lower()]
        value += 12 * letter.islower() + 12 * (octave.count("'") - octave.count(","))
        notes.append(value + accidental.count("^") - accidental.count("_"))
    return notes


def _roots(bars):
    found = re.findall(r'"([A-G])([#b]?)', "".join(bars))
    return [({"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[n]
             + {"#": 1, "b": -1, "": 0}[a]) % 12 for n, a in found]


def junction_cost(left, right):
    """Lower is better: melodic leap and chord-root motion across the join."""
    cost = 0.0
    for voice in VOICES:
        before = _pitches("".join(left[voice][-2:]))
        after = _pitches("".join(right[voice][:2]))
        if before and after:
            cost += max(0, abs(before[-1] - after[0]) - 2) * 0.25
    before = _roots(left["Vocal"] + left["Ins"])
    after = _roots(right["Vocal"] + right["Ins"])
    if before and after:
        motion = (after[0] - before[-1]) % 12
        cost += {5: 0, 7: 0.5, 0: 0.5, 2: 1, 10: 1, 1: 1.5, 11: 1.5, 6: 3}.get(motion, 2)
    return cost


def blend_weights(edges, total_frames, blend_frames, curve="smoothstep", window="centered"):
    """[N, 1, 1, T] weights that sum to one on every frame."""
    bounds = [0, *edges]
    t = torch.arange(total_frames, dtype=torch.float32) + 0.5
    base = curve.removeprefix("stochastic_")
    blend_frames = round(blend_frames * {"long_overlap": 2, "short_overlap": 0.5}.get(base, 1))
    move = {"early_switch": -0.25, "late_switch": 0.25, "inherit_full": 0.5}.get(base, 0.0)
    if window != "centered":
        move -= 0.5  # anticipation: the new caption is fully in by the boundary
    shape = {"smoothstep": lambda x: x * x * (3 - 2 * x), "equal_power": lambda x: torch.sin(x * torch.pi / 2) ** 2,
             "sqrt": torch.sqrt, "square": torch.square}.get(base, lambda x: x)
    rises = [torch.ones(total_frames)]
    for i in range(1, len(edges)):
        width = min(blend_frames, bounds[i] - bounds[i - 1], bounds[i + 1] - bounds[i])
        centre = bounds[i] + move * width
        rises.append(shape(((t - centre) / width + 0.5).clamp(0, 1)) if width else (t > bounds[i]).float())
    rises.append(torch.zeros(total_frames))
    # With extreme curve/window combinations neighbouring ramps can overlap;
    # enforce 1 >= p1 >= p2 ... >= 0 pointwise so weights stay non-negative and
    # always sum to one on every frame.
    for i in range(1, len(rises) - 1):
        rises[i] = torch.minimum(rises[i], rises[i - 1])
    return torch.stack([rises[i] - rises[i + 1] for i in range(len(edges))])[:, None, None]


class TimeBlendGuider(comfy.samplers.CFGGuider):
    def set_segments(self, conds, weights):
        self.keys = [f"c{i}" for i in range(len(conds))]
        self.inner_set_conds(dict(zip(self.keys, conds)))
        self.weights = weights

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        # One condition per model call. calc_cond_batch would batch several
        # segment conditions into the batch dimension; the DiT's int8 refiner
        # attention expands its K/V bank along that dimension (stride 0) and
        # the comfy_kitchen kernel rejects batch>1 such tensors
        # ("... B/H/N strides must preserve 4-element alignment"). Running each
        # segment separately is identical mathematically (weighted sum) and
        # also lowers peak VRAM for full-song latents.
        weights = self.weights.to(x.device, x.dtype)
        total = None
        for i, key in enumerate(self.keys):
            out = comfy.samplers.calc_cond_batch(
                self.inner_model, [self.conds[key]], x, timestep, model_options)[0]
            term = out * weights[i]
            total = term if total is None else total + term
        return total


def _partial_block(bars, changes, voices):
    """Only the voices that already have bars, in voice order."""
    lines = []
    for voice in voices:
        if bars.get(voice):
            lines.extend([f"V: {voice}", *changes, "|".join(bars[voice]) + "|"])
    return "\n".join(lines) + "\n" if lines else ""


def _continue_voices(lm, tokens, prefix, voices, need, changes, seed, max_attempts=None):
    """Write `need[voice]` more complete bars per voice after `prefix`.

    The LM is causal: it only continues the voice whose V: marker / bar stream
    the prompt ends in. We therefore always end the prompt at a voice that still
    needs bars (opening it explicitly when the previously written voice is
    finished) and parse the continuation starting in that same voice. Per-voice
    progress is kept even when the model fills only one voice per call, so a
    model that writes Vocal and Ins in separate turns no longer discards the
    first voice and pads everything with rests. Returns (new_bars, missing)."""
    voices = list(voices)
    need = {v: max(0, int(need.get(v, 0))) for v in voices}
    new = {v: [] for v in voices}
    if not any(need.values()):
        return new, {v: 0 for v in voices}
    max_attempts = max_attempts or (8 + 2 * sum(need.values()))
    attempts = failures = 0
    change_head = ("\n".join(changes) + "\n") if changes else ""
    while any(len(new[v]) < need[v] for v in voices) and failures < 4 and attempts < max_attempts:
        target = next(v for v in voices if len(new[v]) < need[v])
        partial = _partial_block(new, changes, voices)
        if partial:
            last = next(v for v in reversed(voices) if new[v])
            if target == last:
                prompt = prefix + partial  # continue the same voice's bar stream
            else:
                prompt = prefix + partial + f"V: {target}\n" + change_head
        else:
            prompt = prefix + f"V: {target}\n" + change_head
        remaining = sum(max(0, need[v] - len(new[v])) for v in voices)
        limit = min(8192, 384 + 110 * remaining)
        ids = lm._run_stage(tokens, prompt, "abc", limit, seed + attempts)
        text = tokens["tokenizer"].lm.decode(ids, skip_special_tokens=False)
        got = parse_voiced_bars(text, voices, target)
        added = False
        for voice in voices:
            room = need[voice] - len(new[voice])
            if room > 0 and got.get(voice):
                take = min(room, len(got[voice]))
                new[voice].extend(got[voice][:take])
                added = added or take > 0
        failures = 0 if added else failures + 1
        attempts += 1
    missing = {v: max(0, need[v] - len(new[v])) for v in voices}
    return new, missing


def fill_segment(lm, tokens, prefix, anchor, changes, count, target, candidates, seed):
    """Bars after `anchor` up to `count`; returns the whole segment, best candidate."""
    start = anchor or {voice: [] for voice in VOICES}
    if anchor:
        prefix += block(anchor, changes)
    length = max((len(v) for v in start.values()), default=0)
    need = count - length
    if need <= 0:
        take = max(0, min(count, length))
        return {voice: start[voice][:take] for voice in VOICES}
    best, best_cost, best_missing = None, float("inf"), 0
    for candidate in range(max(1, candidates) if target else 1):
        new, missing = _continue_voices(lm, tokens, prefix, VOICES, {v: need for v in VOICES},
                                        changes, seed + 101 * candidate)
        segment = {voice: start[voice] + new[voice] + ["Z"] * missing[voice] for voice in VOICES}
        missing_total = sum(missing.values())
        cost = (junction_cost(segment, target) if target else 0) + 10 * missing_total
        if cost < best_cost:
            best, best_cost, best_missing = segment, cost, missing_total
    if best_missing:
        print(f"[ACE Seamless] WARNING: {best_missing} bar(s) padded with rests")
    return best


BRIDGE_BARS = 2


def generate_anchors(lm, tokenize, score, boundary_changes, n, seed, only=None, bars=BRIDGE_BARS):
    """Auto-anchors: a short transition score (bars per voice) at every
    boundary, written as the opening of the segment it leads into, conditioned on
    that segment's caption/plan and its K:/Q: changes. Both sides of a join then
    share identical notation — the previous segment is chosen by junction_cost to
    lead into the bridge (fill_segment's target), the next one starts verbatim from
    it — so the renders meet without a seam. The LM is causal, so this is the
    'both directions' fill: backward is achieved by selection, forward by
    continuation. Rests pad any bars the LM fails to write. Returns {key: bars},
    keys 2..n (segment number, 1-based) and 'end'. `only` restricts generation to
    that set of keys (None = every boundary plus 'end'); `bars` sets the bridge
    length (default BRIDGE_BARS)."""
    def bridge(tokens, changes):
        plan, _ = lm._plan(tokens)
        prefix = tokens["chat"] + plan + "\n<abc>\n" + score
        new, missing = _continue_voices(lm, tokens, prefix, VOICES,
                                        {v: bars for v in VOICES}, changes, seed)
        missing_bars = max(missing.values(), default=0)
        if missing_bars:
            print(f"[ACE Seamless] WARNING: bridge missing {missing_bars} bar(s), padded with rests")
        return {v: new[v] + ["Z"] * missing[v] for v in VOICES}

    anchors = {}
    for i in range(1, n):
        key = i + 1
        if only is not None and key not in only:
            continue
        anchors[key] = bridge(tokenize(i, ""), boundary_changes(i))
    if only is None or "end" in only:
        anchors["end"] = bridge(tokenize(n - 1, ""), boundary_changes(n - 1))
    return anchors


def render_seamless(clip, model, vae, audio, segments, seed, steps, keyscale, blend_seconds, overlap_curve,
                    window, music_gain_db, duck_depth, voice_gain_db, transition, anchors, candidates,
                    auto_anchors=False):
    if audio is not None and isinstance(audio, dict) and audio.get("waveform") is not None:
        voice = audio["waveform"]
        voice = voice[None] if voice.ndim == 2 else voice
        rate = audio["sample_rate"]
        total = voice.shape[-1] / rate
        chunks = parse_segments(segments, total)
    else:
        voice = None
        rate = 48000
        chunks = parse_segments(segments, 1e9)
        total = chunks[-1]["end"]
    chunks[-1]["end"] = total
    anchors = parse_anchors(anchors)
    sampling = flash_sampling({}, "plan", "abc", "music")

    # Whole bars per segment, counted on a running clock so rounding never drifts.
    counts, edges, clock = [], [], 0.0
    for chunk in chunks:
        bar = 240.0 / chunk["bpm"]
        counts.append(max(1, round((chunk["end"] - clock) / bar)))
        clock += counts[-1] * bar
        edges.append(round(clock * FPS))
    total_frames = max(1, int(total * FPS))
    edges = [min(e, total_frames - (len(chunks) - 1 - i)) for i, e in enumerate(edges)]
    edges[-1] = total_frames

    keys = [c.get("keyscale") or keyscale for c in chunks]
    plans = [_chunk_plan(c, k, duration=total) for c, k in zip(chunks, keys)]

    def tokenize(i, abc):
        return clip.tokenize(chunks[i]["caption"], lyrics="[Instrumental]", duration=total, seed=seed + i,
                             plan=plans[i], use_abc=True, abc=abc, sampling=sampling, loop_depth=2)

    lm, device = prepare_clip(clip, tokenize(0, ""))
    score = ("X:1\nT:\nM:4/4\nL:1/16\n"
             f"Q:1/4={chunks[0]['bpm']:g}\n"
             'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
             'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
             f"K:{_abc_key(keys[0])}\n")
    def score_changes(i):
        """K:/Q: changes for segment i in the growing score (vs previous segment)."""
        changes = []
        if i and keys[i] != keys[i - 1]:
            changes.append(f"K:{_abc_key(keys[i])}")
        if i and chunks[i]["bpm"] != chunks[i - 1]["bpm"]:
            changes.append(f"Q:1/4={chunks[i]['bpm']:g}")
        return changes

    def header_changes(i):
        """K:/Q: lines segment i needs against the score's initial header.
        Bridges are conditioned on the bare header (not the growing score), so
        a segment that kept an earlier modulation must restate its K:/Q:."""
        changes = []
        if i and keys[i] != keys[0]:
            changes.append(f"K:{_abc_key(keys[i])}")
        if i and chunks[i]["bpm"] != chunks[0]["bpm"]:
            changes.append(f"Q:1/4={chunks[i]['bpm']:g}")
        return changes

    with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(lm, device):
        if auto_anchors:
            # Auto bridges only for boundaries without a manual anchor.
            needed = {k for k in [*range(2, len(chunks) + 1), "end"] if k not in anchors}
            if needed:
                anchors.update(generate_anchors(lm, tokenize, score, header_changes, len(chunks),
                                                seed, only=needed))
            print(f"[ACE Seamless] auto-anchors: {len(needed)} generated, {len(anchors)} total")

        # 1) One score, grown segment by segment.
        for i, chunk in enumerate(chunks):
            tokens = tokenize(i, "")
            plan, _ = lm._plan(tokens)
            changes = score_changes(i)
            target = anchors.get(i + 2) if i + 1 < len(chunks) else anchors.get("end")
            ending = anchors.get("end") if i + 1 == len(chunks) else None
            count = counts[i] - (len(ending["Vocal"]) if ending else 0)
            if ending is not None and count < 1:
                # Short final segment: no room for the closing anchor plus content.
                ending, count = None, counts[i]
            part = fill_segment(lm, tokens, tokens["chat"] + plan + "\n<abc>\n" + score,
                                anchors.get(i + 1), changes, count, target, candidates, seed + 1000 * i)
            score += f"% segment {i + 1}\n" + block(part, changes)
            if ending:
                score += block(ending)
            print(f"[ACE Seamless] score {i + 1}/{len(chunks)}: {counts[i]} bars")

        # 2) One code stream; every segment continues what is already there.
        #    STOP tokens are masked in generate_music_stage, so a long score
        #    can no longer make the LM end the song before the target frame.
        codes = []
        code_dtype = torch.bfloat16 if mm.should_use_bf16(torch.device(device)) else torch.float32
        for i in range(len(chunks)):
            tokens = tokenize(i, score)
            plan, _ = lm._plan(tokens)
            tok = tokens["tokenizer"].lm
            prompt = tok.encode(tokens["chat"] + plan + "\n<abc>\n" + score + "</abc>\n\n",
                                add_special_tokens=False).ids
            need = edges[i] - len(codes)
            if need > 0:
                new = generate_music_stage(
                    lm.lm, prompt + [flash.MUSIC_START + c for c in codes], need,
                    seed + 5000 + 100 * i, torch.device(device), code_dtype, tok,
                    sampling.get("music"), 2)
                codes += new[:need]
                missing = edges[i] - len(codes)
                if missing > 0:
                    pad = (codes[-256:] * (missing // 256 + 1))[:missing] if codes else [0] * missing
                    print(f"[ACE Seamless] WARNING: segment {i + 1} returned {len(new)}/{need} codes; "
                          f"padding {missing} frames")
                    codes += pad
            print(f"[ACE Seamless] codes {i + 1}/{len(chunks)}: {len(codes)} frames")

    # 3) Text conditioning per segment around the shared codes.
    shared = torch.tensor([codes], dtype=torch.long)
    conds = []
    with torch.inference_mode():
        for i in range(len(chunks)):
            cond = encode_with_fixed_codes(clip, tokenize(i, score), shared_codes=codes)
            cond[0][1]["audio_codes"] = shared
            conds.append(cond)

    with torch.inference_mode():
        latent = torch.zeros((1, 128, total_frames), device=mm.intermediate_device())
        guider = TimeBlendGuider(model)
        guider.set_segments(conds, blend_weights(edges, total_frames, round(blend_seconds * FPS),
                                              overlap_curve, window))
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
        samples = guider.sample(comfy.sample.prepare_noise(latent, seed), latent,
                                comfy.samplers.sampler_object("ab3"), sigmas, seed=seed)
        wave = _decode_waveform(vae.decode(samples.to(mm.intermediate_device())))[0].float().cpu()

    wave = wave.repeat(2, 1) if wave.shape[0] == 1 else wave[:2]
    length = int(round(total * 48000))
    wave = torch.nn.functional.pad(wave[:, :length], (0, max(0, length - wave.shape[1])))[None]
    if transition != "none":
        # Boundaries sit on the bar grid the score actually used.
        placed = [dict(c, start=s / FPS, end=e / FPS) for c, s, e in zip(chunks, [0, *edges], edges)]
        wave = _apply_transitions(wave, 48000, placed, transition, seed)
    wave = _apply_tension_gain(_fix_backing_edges(wave, 48000), 48000, chunks)
    if voice is not None:
        mix = duck_waveforms(voice, rate, wave, 48000, music_gain_db, voice_gain_db, duck_depth, normalize=True)
        out_rate = rate
    else:
        mix = _mix_without_voice(wave, music_gain_db)
        out_rate = 48000
    return ({"waveform": mix.float(), "sample_rate": out_rate}, mix.shape[-1] / out_rate,
            {"waveform": wave.contiguous(), "sample_rate": 48000}, score)


# ---------------------------------------------------------------------------
# "chunked_seamless": per-segment codes (distinct moods, like chunked) joined by
# auto-generated transition bridges (like seamless) and welded. Each segment keeps
# its own ABC fragment and its own music codes, so the segments sound different;
# at every boundary the LM writes a short bridge that both sides play verbatim, so
# the joins are seamless. Rendered per segment, overlap-added on one timeline and
# welded in one partial-denoise pass.
# ---------------------------------------------------------------------------

def _abc_metre_length(fragment):
    """(M: token, L: token) from an ABC fragment header; defaults 4/4 and 1/16."""
    metre = re.search(r"^M:\s*(\S+)", fragment, re.M)
    length = re.search(r"^L:\s*(\S+)", fragment, re.M)
    return (metre.group(1) if metre else "4/4", length.group(1) if length else "1/16")


def _parse_voiced_bars(text, voices):
    """Complete bars per voice from the LM's bridge continuation (voice-name aware)."""
    return parse_voiced_bars(text, voices, voices[0] if voices else None)


def _bridge_block(bars, changes, voices):
    """Voice markers + changes + bars, for feeding a bridge continuation back to the LM."""
    lines = []
    for v in voices:
        lines += [f"V: {v}", *changes, "|".join(bars[v]) + "|"]
    return "\n".join(lines) + "\n"


def _bridge_bars(lm, tokens, changes, header, voices, seed):
    """BRIDGE_BARS bars of transition for the incoming segment; returns {voice: [bars]}.
    Rests pad any bars the LM fails to write."""
    plan, _ = lm._plan(tokens)
    prefix = tokens["chat"] + plan + "\n<abc>\n" + header
    new, missing = _continue_voices(lm, tokens, prefix, voices,
                                    {v: BRIDGE_BARS for v in voices}, changes, seed)
    worst = max(missing.values(), default=0)
    if worst:
        print(f"[ACE chunked-seamless] WARNING: bridge missing {worst} bar(s), padded with rests")
    return {v: new[v] + ["Z"] * missing[v] for v in voices}


def bridge_layout(bounds, bridge_frames):
    """Frame layout for chunked_seamless renders.

    `bounds` = [0, end_frame_seg0, ..., end_frame_last]; boundary i is
    bounds[i] (1 <= i < n-1). `bridge_frames` maps boundary i to its frame
    count (kept even). Each boundary's bridge is centered on the boundary and
    appears identically in the previous segment's tail (outgoing) and the next
    segment's head (incoming), so the overlap between neighbouring renders is
    exactly that bridge: prev.offset + prev.frames - next.offset == bridge frames.
    Returns [(offset, frames, in_frames, out_frames)] per segment.
    """
    layout = []
    for ci in range(len(bounds) - 1):
        in_f = int(bridge_frames.get(ci, 0)) if ci > 0 else 0
        out_f = int(bridge_frames.get(ci + 1, 0)) if ci + 1 < len(bounds) - 1 else 0
        offset = bounds[ci] - in_f // 2
        frames = max(1, (bounds[ci + 1] + out_f // 2) - offset)
        layout.append((offset, frames, in_f, out_f))
    return layout


def _bridge_score(bars, bpm, voices, metre, length, key):
    """The bridge as a standalone ABC score (voice markers + bars), so the chunked
    join helpers can prepend/append it to a segment fragment."""
    lines = ["X:1", f"M:{metre}", f"L:{length}", f"Q:1/4={bpm:g}", f"K:{key}"]
    for v in voices:
        lines.append(f"V: {v}")
        lines.append("|".join(bars[v]) + "|")
    return "\n".join(lines) + "\n"


def _generate_bridges(clip, fragments, chunks, keys, sampling, seed):
    """A BRIDGE_BARS-bar transition at every boundary, conditioned on the incoming
    segment (its caption/plan and key/tempo changes) and written in that segment's
    metre/voices. Returns {ci: ABC score} for ci in 1..n-1 (boundary ci-1 -> ci)."""
    bridges = {}
    if len(chunks) < 2:
        return bridges
    first = clip.tokenize(chunks[0]["caption"], lyrics="[Instrumental]", duration=1.0, seed=seed,
                          plan=_chunk_plan(chunks[0], keys[0]), use_abc=True, abc="",
                          sampling=sampling, loop_depth=1)
    lm, lm_device = prepare_clip(clip, first)
    for ci in range(1, len(chunks)):
        chunk = chunks[ci]
        voices = _split_abc_voices(fragments[ci])[1] or list(VOICES)
        changes = []
        if keys[ci] != keys[ci - 1]:
            changes.append(f"K:{_abc_key(keys[ci])}")
        if chunk["bpm"] != chunks[ci - 1]["bpm"]:
            changes.append(f"Q:1/4={chunk['bpm']:g}")
        tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]",
                               duration=chunk["end"] - chunk["start"], seed=seed + ci,
                               plan=_chunk_plan(chunk, keys[ci]), use_abc=True, abc="",
                               sampling=sampling, loop_depth=1)
        metre, length = _abc_metre_length(fragments[ci])
        key = _abc_key(keys[ci])
        header = f"X:1\nM:{metre}\nL:{length}\nQ:1/4={chunk['bpm']:g}\nK:{key}\n"
        with torch.inference_mode(), mm.cuda_device_context(lm_device):
            bars = _bridge_bars(lm, tokens, changes, header, voices, seed + 500 * ci)
        bridges[ci] = _bridge_score(bars, chunk["bpm"], voices, metre, length, key)
        print(f"[ACE chunked-seamless] bridge {ci}: {BRIDGE_BARS} bars at boundary {ci} ({len(voices)} voices)")
    return bridges


def render_chunked_seamless(clip, model, vae, audio, segments, seed, steps, keyscale, blend_strength,
                            blend_seconds, overlap_curve, window, music_gain_db, duck_depth, voice_gain_db,
                            transition, candidates):
    if audio is not None and isinstance(audio, dict) and audio.get("waveform") is not None:
        voice = audio["waveform"]
        voice = voice[None] if voice.ndim == 2 else voice
        rate = audio["sample_rate"]
        total = voice.shape[-1] / rate
        chunks = parse_segments(segments, total)
    else:
        voice = None
        rate = 48000
        chunks = parse_segments(segments, 1e9)
        total = chunks[-1]["end"]
    device = mm.get_torch_device()
    gen_rate = 48000
    sampling = flash_sampling({}, "plan", "abc", "music")
    keys = [c.get("keyscale") or keyscale for c in chunks]

    # 1) One ABC fragment per segment, each from its own caption -> distinct moods.
    fragments = []
    for ci, chunk in enumerate(chunks):
        seg_key = keys[ci]
        duration = chunk["end"] - chunk["start"]
        tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]", duration=duration,
                               seed=seed + ci, plan=_chunk_plan(chunk, seg_key),
                               use_abc=True, abc="", sampling=sampling, loop_depth=1)
        lm, lm_device = prepare_clip(clip, tokens)
        abc_limit = max(1024, min(4096, int(768 + duration * 36)))
        with torch.inference_mode(), mm.cuda_device_context(lm_device):
            plan_str, _meta = lm._plan(tokens)
            score = lm._abc(tokens, plan_str, abc_limit)
        try:
            cleaned = open_score(score)
        except Exception as exc:
            raise ValueError(f"Segment {ci + 1}: LM did not produce a usable ABC score: {exc}") from exc
        fragments.append(cleaned)
        _bars, _nominal = _abc_nominal_seconds(cleaned)
        print(f"[ACE chunked-seamless] segment {ci + 1}: ABC bars={_bars} nominal={_nominal:.1f}s (plan {duration:.1f}s)")

    # 2) A transition bridge at every boundary (seamless join notation).
    bridges = _generate_bridges(clip, fragments, chunks, keys, sampling, seed)

    # 3) Encode per segment. A bridge is rendered on the SAME centered time span
    #    in both neighbouring renders: previous segment ends with it, next segment
    #    opens with it, so the overlap region between the two renders is exactly
    #    the bridge (identical ABC bars + inherited codes). Bridge frames are kept
    #    even so the half-offset before/after each boundary is exact.
    total_frames = max(1, int(round(total * FPS)))
    bounds = [0] + [min(total_frames, int(round(c["end"] * FPS))) for c in chunks]
    bounds[-1] = total_frames
    bridge_frames = {}
    for ci in bridges:
        raw = BRIDGE_BARS * _bar_frames(chunks[ci]["bpm"], _meter_of(bridges[ci]))
        wanted = 2 * max(1, int(round(raw / 2.0)))
        # A centered bridge must fit in both adjacent segments (half on each side).
        half_fit = max(1, min(bounds[ci] - bounds[ci - 1], bounds[ci + 1] - bounds[ci]))
        bridge_frames[ci] = min(wanted, 2 * half_fit)
    layout = bridge_layout(bounds, bridge_frames)
    enc_conds, offsets = [], []
    for ci, chunk in enumerate(chunks):
        seg_key = keys[ci]
        offset, frames_target, in_frames, out_frames = layout[ci]
        render_duration = (frames_target + 0.01) / FPS  # floor(duration*FPS) == frames_target
        abc_i = fragments[ci]
        if ci in bridges:
            abc_i = _prepend_tail_bars(abc_i, bridges[ci], BRIDGE_BARS)
        if (ci + 1) in bridges:
            abc_i = _append_head_bars(abc_i, bridges[ci + 1], BRIDGE_BARS)
        tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]", duration=render_duration,
                               seed=seed + ci, plan=_chunk_plan(chunk, seg_key, duration=render_duration),
                               use_abc=True, abc=abc_i, sampling=sampling, loop_depth=2)
        with torch.inference_mode():
            cond = encode_with_fixed_codes(clip, tokens)
        if enc_conds and in_frames > 0:
            prev_codes = enc_conds[-1][0][1]["audio_codes"]
            cond[0][1]["audio_codes"] = _inherit_overlap_codes(prev_codes, cond[0][1]["audio_codes"], in_frames)
        enc_conds.append(cond)
        offsets.append(offset)

    # 4) Render each segment from its own conditioning (per-segment codes).
    latents = []
    for ci, cond in enumerate(enc_conds):
        frames = cond[0][1]["audio_codes"].shape[-1]
        with torch.inference_mode():
            latent = torch.zeros((1, 128, frames), device=device, dtype=torch.float32)
            noise = comfy.sample.prepare_noise(latent, seed + ci)
            sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
            samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                                 cond, [], latent, seed=seed + ci)
        latents.append(samples.detach())

    # 5) Assemble one timeline and weld the joins in one pass. The centered
    #    bridge layout is already beat-aligned; only fine correlation alignment
    #    is applied (a global downbeat snap could push the shared bridge out of
    #    its exact overlap window).
    aligned = _aligned_offsets(latents, offsets)
    if aligned != offsets:
        print(f"[ACE chunked-seamless] join alignment shifts (frames): {[a - o for a, o in zip(aligned, offsets)]}")
    whole, cond_whole = _assemble_timeline(latents, enc_conds, aligned, curve=overlap_curve, seed=seed)
    with torch.inference_mode():
        sigmas = _sdedit_sigmas(model.get_model_object("model_sampling"), steps, blend_strength)
        noise = comfy.sample.prepare_noise(whole, seed + 1000)
        samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                             cond_whole, [], whole, seed=seed + 1000)
        decoded = _decode_waveform(vae.decode(samples))
    seg = decoded[0].detach().float().cpu()
    if seg.shape[0] == 1:
        seg = seg.repeat(2, 1)
    elif seg.shape[0] > 2:
        seg = seg[:2]
    timeline = torch.zeros(1, 2, int(round(total * gen_rate)), dtype=torch.float32)
    piece = seg[:, :timeline.shape[-1]]
    if piece.shape[1] < timeline.shape[-1]:
        piece = torch.nn.functional.pad(piece, (0, timeline.shape[-1] - piece.shape[1]))
    timeline[:, :, :piece.shape[1]] = piece
    print(f"[ACE chunked-seamless] {len(chunks)} segment(s), {len(bridges)} bridge(s), backing rms={_rms(timeline):.4f}")
    if transition != "none":
        timeline = _apply_transitions(timeline, gen_rate, chunks, transition, seed)
    timeline = _fix_backing_edges(timeline, gen_rate)
    timeline = _apply_tension_gain(timeline, gen_rate, chunks)
    backing = {"waveform": timeline.contiguous().float(), "sample_rate": gen_rate}
    if voice is not None:
        mix = duck_waveforms(voice, rate, timeline, gen_rate, music_gain_db, voice_gain_db, duck_depth, normalize=True)
        out_rate = rate
    else:
        mix = _mix_without_voice(timeline, music_gain_db)
        out_rate = gen_rate
    return ({"waveform": mix.float(), "sample_rate": out_rate}, mix.shape[-1] / out_rate, backing,
            "\n\n".join(fragments))
