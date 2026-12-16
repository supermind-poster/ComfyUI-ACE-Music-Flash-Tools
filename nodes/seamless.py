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
                            _inherit_overlap_codes, _meter_of, _prepend_tail_bars, _rms, _sdedit_sigmas,
                            _split_abc_voices, parse_segments)
from .duck_mix import duck_waveforms
from .score import open_score, prepare_clip

FPS = 25
VOICES = ("Vocal", "Ins")
NOTE = re.compile(r"([_^=]*)([A-Ga-g])([,']*)")


def parse_bars(text, current="Vocal"):
    """Complete bars per voice. 'Z4|' counts as four bars; an unfinished bar is dropped."""
    buffers = {voice: "" for voice in VOICES}
    for line in text.split("</abc>")[0].splitlines():
        line = line.strip()
        marker = re.match(r"V:\s*(\w+)\s*$", line)
        if marker:
            current = marker[1]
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
    return torch.stack([rises[i] - rises[i + 1] for i in range(len(edges))])[:, None, None]


class TimeBlendGuider(comfy.samplers.CFGGuider):
    def set_segments(self, conds, weights):
        self.keys = [f"c{i}" for i in range(len(conds))]
        self.inner_set_conds(dict(zip(self.keys, conds)))
        self.weights = weights

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        outputs = comfy.samplers.calc_cond_batch(
            self.inner_model, [self.conds[k] for k in self.keys], x, timestep, model_options)
        weights = self.weights.to(x.device, x.dtype)
        return sum(out * weights[i] for i, out in enumerate(outputs))


def fill_segment(lm, tokens, prefix, anchor, changes, count, target, candidates, seed):
    """Bars after `anchor` up to `count`; returns the whole segment, best candidate."""
    start = anchor or {voice: [] for voice in VOICES}
    if anchor:
        prefix += block(anchor, changes)
        opener, current = "", "Ins"
    else:
        opener = "\n".join(["V: Vocal", *changes]) + "\n"
        current = "Vocal"
    need = count - len(start["Vocal"])
    if need <= 0:
        return {voice: start[voice][:count] for voice in VOICES}
    best, best_cost = None, float("inf")
    for candidate in range(candidates if target else 1):
        new = {voice: [] for voice in VOICES}
        failures, attempt = 0, 0
        while len(new["Vocal"]) < need and failures < 3:
            written = block(new) if new["Vocal"] else ""
            # Reopen the voice only while nothing has been written after the prompt.
            head = written if written else opener
            now = "Ins" if written else current
            ids = lm._run_stage(tokens, prefix + head, "abc",
                                min(8192, 384 + 110 * (need - len(new["Vocal"]))),
                                seed + 101 * candidate + attempt)
            got = parse_bars(tokens["tokenizer"].lm.decode(ids, skip_special_tokens=False), now)
            add = min(len(got["Vocal"]), len(got["Ins"]), need - len(new["Vocal"]))
            failures += not add
            attempt += 1
            for voice in VOICES:
                new[voice] += got[voice][:add]
        missing = need - len(new["Vocal"])
        segment = {voice: start[voice] + new[voice] + ["Z"] * missing for voice in VOICES}
        cost = (junction_cost(segment, target) if target else 0) + 10 * missing
        if cost < best_cost:
            best, best_cost, best_missing = segment, cost, missing
    if best_missing:
        print(f"[ACE Seamless] WARNING: {best_missing} bar(s) padded with rests")
    return best


BRIDGE_BARS = 2


def generate_anchors(lm, tokenize, score, boundary_changes, n, seed):
    """Auto-anchors: a short transition score (BRIDGE_BARS bars per voice) at every
    boundary, written as the opening of the segment it leads into, conditioned on
    that segment's caption/plan and its K:/Q: changes. Both sides of a join then
    share identical notation — the previous segment is chosen by junction_cost to
    lead into the bridge (fill_segment's target), the next one starts verbatim from
    it — so the renders meet without a seam. The LM is causal, so this is the
    'both directions' fill: backward is achieved by selection, forward by
    continuation. Rests pad any bars the LM fails to write. Returns {key: bars},
    keys 2..n (segment number, 1-based) and 'end'."""
    def bridge(tokens, changes):
        lines = []
        for v in VOICES:
            lines.append(f"V: {v}")
            lines += changes
        head = "\n".join(lines) + "\n"
        plan, _ = lm._plan(tokens)
        prefix = tokens["chat"] + plan + "\n<abc>\n" + score + head
        new = {v: [] for v in VOICES}
        failures = attempt = 0
        while min(len(new[v]) for v in VOICES) < BRIDGE_BARS and failures < 3:
            written = block(new) if new["Vocal"] else ""
            ids = lm._run_stage(tokens, prefix + (written or head), "abc", 1024, seed + 101 * attempt)
            got = parse_bars(tokens["tokenizer"].lm.decode(ids, skip_special_tokens=False),
                             "Ins" if written else "Vocal")
            add = min(len(got["Vocal"]), len(got["Ins"]), BRIDGE_BARS - min(len(new[v]) for v in VOICES))
            failures += not add
            attempt += 1
            for v in VOICES:
                new[v] += got[v][:add]
        missing = BRIDGE_BARS - min(len(new[v]) for v in VOICES)
        if missing:
            print(f"[ACE Seamless] WARNING: bridge missing {missing} bar(s), padded with rests")
        return {v: new[v] + ["Z"] * missing for v in VOICES}

    anchors = {}
    for i in range(1, n):
        anchors[i + 1] = bridge(tokenize(i, ""), boundary_changes(i))
    anchors["end"] = bridge(tokenize(n - 1, ""), [])
    return anchors


def render_seamless(clip, model, vae, audio, segments, seed, steps, keyscale, blend_seconds, overlap_curve,
                    window, music_gain_db, duck_depth, voice_gain_db, transition, anchors, candidates,
                    auto_anchors=False):
    voice = audio["waveform"]
    voice = voice[None] if voice.ndim == 2 else voice
    rate = audio["sample_rate"]
    total = voice.shape[-1] / rate
    chunks = parse_segments(segments, total)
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
    def boundary_changes(i):
        """K:/Q: lines segment i introduces at its boundary (key/tempo vs previous)."""
        changes = []
        if i and keys[i] != keys[i - 1]:
            changes.append(f"K:{_abc_key(keys[i])}")
        if i and chunks[i]["bpm"] != chunks[i - 1]["bpm"]:
            changes.append(f"Q:1/4={chunks[i]['bpm']:g}")
        return changes

    with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(lm, device):
        if auto_anchors:
            # Auto-generated bridges at every boundary; manual anchors keep priority.
            anchors = {**generate_anchors(lm, tokenize, score, boundary_changes, len(chunks), seed), **anchors}
            print(f"[ACE Seamless] auto-anchors: {len(anchors)} bridge(s)")

        # 1) One score, grown segment by segment.
        for i, chunk in enumerate(chunks):
            tokens = tokenize(i, "")
            plan, _ = lm._plan(tokens)
            changes = boundary_changes(i)
            target = anchors.get(i + 2) if i + 1 < len(chunks) else anchors.get("end")
            ending = anchors.get("end") if i + 1 == len(chunks) else None
            count = counts[i] - (len(ending["Vocal"]) if ending else 0)
            part = fill_segment(lm, tokens, tokens["chat"] + plan + "\n<abc>\n" + score,
                                anchors.get(i + 1), changes, count, target, candidates, seed + 1000 * i)
            score += f"% segment {i + 1}\n" + block(part, changes)
            if ending:
                score += block(ending)
            print(f"[ACE Seamless] score {i + 1}/{len(chunks)}: {counts[i]} bars")

        # 2) One code stream; every segment continues what is already there.
        codes = []
        for i in range(len(chunks)):
            tokens = tokenize(i, score)
            plan, _ = lm._plan(tokens)
            tok = tokens["tokenizer"].lm
            prompt = tok.encode(tokens["chat"] + plan + "\n<abc>\n" + score + "</abc>\n\n",
                                add_special_tokens=False).ids
            stalls, attempt = 0, 0
            while len(codes) < edges[i]:
                new = lm.lm.generate_stage(
                    prompt + [flash.MUSIC_START + c for c in codes], edges[i] - len(codes), "music",
                    seed + 5000 + 100 * i + attempt, torch.device(device),
                    torch.bfloat16 if mm.should_use_bf16(device) else torch.float32,
                    tok, sampling.get("music"), 2)
                codes += new[:edges[i] - len(codes)]
                stalls = 0 if new else stalls + 1
                attempt += 1
                if stalls >= 5:
                    # A long prefix biases the LM into ending the song immediately
                    # (EOS before any token). Do not abort the whole render: keep the
                    # code timeline complete with silence, so the missing segment
                    # renders quiet and the rest of the score stays intact.
                    missing = edges[i] - len(codes)
                    if missing > 0:
                        pad = (codes[-256:] * (missing // 256 + 1))[:missing]
                        print(f"[ACE Seamless] WARNING: segment {i + 1} ends early; padding {missing} frames of "
                              f"code-silence (another seed may fill it)")
                        codes += pad
                    break
            print(f"[ACE Seamless] codes {i + 1}/{len(chunks)}: {len(codes)} frames")

    # 3) Text conditioning per segment around the shared codes.
    shared = torch.tensor([codes], dtype=torch.long)
    had_own = "_run_stage" in vars(lm)
    original, previous = lm._run_stage, vars(lm).get("_run_stage")
    lm._run_stage = lambda tokens, prefix, stage, *a, **k: (
        codes if stage == "music" else original(tokens, prefix, stage, *a, **k))
    conds = []
    try:
        with torch.inference_mode():
            for i in range(len(chunks)):
                cond = clip.encode_from_tokens_scheduled(tokenize(i, score))
                cond[0][1]["audio_codes"] = shared
                conds.append(cond)
    finally:
        if had_own:
            lm._run_stage = previous
        else:
            del lm._run_stage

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
    mix = duck_waveforms(voice, rate, wave, 48000, music_gain_db, voice_gain_db, duck_depth, normalize=True)
    return ({"waveform": mix.float(), "sample_rate": rate}, mix.shape[-1] / rate,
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
    buffers = {v: "" for v in voices}
    current = voices[0]
    for line in text.split("</abc>")[0].splitlines():
        line = line.strip()
        marker = re.match(r"V:\s*(\w+)\s*$", line)
        if marker:
            current = marker[1]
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


def _bridge_block(bars, changes, voices):
    """Voice markers + changes + bars, for feeding a bridge continuation back to the LM."""
    lines = []
    for v in voices:
        lines += [f"V: {v}", *changes, "|".join(bars[v]) + "|"]
    return "\n".join(lines) + "\n"


def _bridge_bars(lm, tokens, changes, header, voices, seed):
    """BRIDGE_BARS bars of transition for the incoming segment; returns {voice: [bars]}.
    Rests pad any bars the LM fails to write."""
    lines = []
    for v in voices:
        lines.append(f"V: {v}")
        lines += changes
    head = "\n".join(lines) + "\n"
    plan, _ = lm._plan(tokens)
    prefix = tokens["chat"] + plan + "\n<abc>\n" + header + head
    new = {v: [] for v in voices}
    failures = attempt = 0
    while min(len(new[v]) for v in voices) < BRIDGE_BARS and failures < 3:
        written = _bridge_block(new, changes, voices) if new[voices[0]] else ""
        ids = lm._run_stage(tokens, prefix + (written or head), "abc", 1024, seed + 101 * attempt)
        got = _parse_voiced_bars(tokens["tokenizer"].lm.decode(ids, skip_special_tokens=False), voices)
        add = min(min(len(got[v]) for v in voices), BRIDGE_BARS - min(len(new[v]) for v in voices))
        failures += not add
        attempt += 1
        for v in voices:
            new[v] += got[v][:add]
    missing = BRIDGE_BARS - min(len(new[v]) for v in voices)
    if missing:
        print(f"[ACE chunked-seamless] WARNING: bridge missing {missing} bar(s), padded with rests")
    return {v: new[v] + ["Z"] * missing for v in voices}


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
    voice = audio["waveform"]
    voice = voice[None] if voice.ndim == 2 else voice
    rate = audio["sample_rate"]
    total = voice.shape[-1] / rate
    chunks = parse_segments(segments, total)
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

    # 3) Encode per segment: each opens with its incoming bridge and ends with its
    #    outgoing bridge, so both sides of a join play identical notation; the codes
    #    inherit across the shared head. Per-segment codes keep the moods distinct.
    enc_conds, offsets = [], []
    for ci, chunk in enumerate(chunks):
        seg_key = keys[ci]
        head_frames = int(round(BRIDGE_BARS * _bar_frames(chunk["bpm"], _meter_of(bridges[ci])))) if ci in bridges else 0
        ext_frames = int(round(BRIDGE_BARS * _bar_frames(chunk["bpm"], _meter_of(bridges[ci + 1])))) if (ci + 1) in bridges else 0
        head_seconds, ext_seconds = head_frames / FPS, ext_frames / FPS
        abc_i = fragments[ci]
        if ci in bridges:
            abc_i = _prepend_tail_bars(abc_i, bridges[ci], BRIDGE_BARS)
        if (ci + 1) in bridges:
            abc_i = _append_head_bars(abc_i, bridges[ci + 1], BRIDGE_BARS)
        pos_sec = chunk["start"] - head_seconds
        render_duration = chunk["end"] - pos_sec + ext_seconds
        offset = int(round(pos_sec * FPS))
        tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]", duration=render_duration,
                               seed=seed + ci, plan=_chunk_plan(chunk, seg_key, duration=render_duration),
                               use_abc=True, abc=abc_i, sampling=sampling, loop_depth=2)
        with torch.inference_mode():
            cond = clip.encode_from_tokens_scheduled(tokens)
        if enc_conds and head_frames > 0:
            prev_codes = enc_conds[-1][0][1]["audio_codes"]
            cond[0][1]["audio_codes"] = _inherit_overlap_codes(prev_codes, cond[0][1]["audio_codes"], head_frames)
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

    # 5) Assemble one timeline, align downbeats, weld the joins in one pass.
    meters = [_meter_of(f) for f in fragments]
    db_offsets = _downbeat_offsets(latents, offsets, chunks, meters)
    aligned = _aligned_offsets(latents, db_offsets)
    if aligned != db_offsets:
        print(f"[ACE chunked-seamless] join alignment shifts (frames): {[a - o for a, o in zip(aligned, db_offsets)]}")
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
    mix = duck_waveforms(voice, rate, timeline, gen_rate, music_gain_db, voice_gain_db, duck_depth, normalize=True)
    backing = {"waveform": timeline.contiguous().float(), "sample_rate": gen_rate}
    return ({"waveform": mix.float(), "sample_rate": rate}, mix.shape[-1] / rate, backing,
            "\n\n".join(fragments))
