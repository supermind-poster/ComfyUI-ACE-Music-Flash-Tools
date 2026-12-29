"""Generate scored backing music under an existing voice track, ABC-continuously.

The voice audio itself is never regenerated. Preparation happens before any
rendering of the final timeline:

1. For each mood segment the LM writes an ABC score fragment from that
   segment's plan (bpm / keyscale / caption). ABC is only the intermediate
   the LM turns into music codes — the DiT never sees it.
2. Every segment after the first **opens with the previous segment's closing
   bars prepended verbatim** — identical ABC notation at the join — and its
   music codes inherit the previous segment's tail codes over the shared
   region, so conditioning itself is continuous across the join.
3. All segments are encoded first (prompt / lyrics embeddings + music codes
   per segment) and assembled into one conditioning timeline (codes switch
   at each overlap midpoint, prompt/lyric embeddings concatenated).
4. Generation happens only after that: `single_pass` renders the assembled
   conditioning once over a full-length noise latent; `chunked` renders per
   segment, overlap-adds the latents on the same timeline and melts the
   joins with one weld render (SDEdit-style partial denoise at
   `blend_strength`) over the assembled latent/conditioning.

The resulting backing is edge-cleaned and duck-mixed under the untouched
voice. Alignment is chunk-level (duration/tempo/mood per segment), not
word-level: the model has no audio input channel, so it cannot follow the
exact timing of syllables.
"""
import json
import re

import torch

import comfy.model_management as mm
import comfy.sample
import comfy.samplers
from comfy_extras.nodes_ace import flash_sampling

from .duck_mix import duck_waveforms
from .flash_music import encode_with_fixed_codes
from .score import open_score, prepare_clip

SHARED_BARS = 2  # identical ABC bars carried across each segment join
FRAMES_PER_SECOND = 25  # ACE latent/code frames per second


def _is_keyscale(text):
    return bool(re.match(
        r"^(?:[A-G](?:#|b)?\s+)?(minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)"
        r"(?:\s+(?:harmonic|melodic))?$|^[A-G](?:#|b)?m$", text.strip(), re.I))


_KEYSCALE_PREFIX_RE = re.compile(
    r"^\s*([A-G](?:#|b)?\s+(?:minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)"
    r"(?:\s+(?:harmonic|melodic))?|[A-G](?:#|b)?m)\b", re.I)


def _keyscale_prefix(text):
    """Leading keyscale of a field, tolerating trailing descriptors
    ('C minor dominant' -> 'C minor'); None when the field is not keyscale-led."""
    match = _KEYSCALE_PREFIX_RE.match(str(text or ""))
    return match.group(1).strip() if match else None


_TENSION_WORDS = {"calm": 0.15, "low": 0.25, "quiet": 0.2, "medium": 0.5, "moderate": 0.5,
                  "high": 0.85, "tense": 0.85, "intense": 0.9}


def _parse_tension_value(text, allow_words=True):
    """Tension field -> float in [0, 1] or None. Accepts a bare number ('0.8'),
    'tension=0.8', or a word (calm/low/medium/high/tense/intense). Word forms are
    only honoured after a keyscale field (allow_words=False otherwise), so a
    caption field like 'quiet' in '...;quiet;dark' is never eaten as tension."""
    token = str(text).strip().lower()
    match = re.fullmatch(r"(?:tension\s*=\s*)?(\d+(?:\.\d+)?)", token)
    if match:
        value = float(match.group(1))
        return min(1.0, max(0.0, value)) if value <= 1.0 else None
    return _TENSION_WORDS.get(token) if allow_words else None


_TENSE_WORDS = ("urgent", "crisis", "panic", "intense", "driving", "climax", "threat", "danger",
                "attack", "aggressive", "frenzy", "alarm", "chase", "battle", "terror", "horror",
                "faster", "rising tension", "high stakes", "desperate", "violent")
_CALM_WORDS = ("calm", "sparse", "quiet", "soft", "gentle", "fragile", "hopeful", "serene",
               "peaceful", "tender", "slow", "distant", "melancholy", "lonely", "tranquil", "still")


def _caption_tension(caption):
    """Tension 0..1 estimated from caption words: tense vocabulary raises it, calm
    vocabulary lowers it. Used for backing loudness when no explicit tension field
    is given (calm passages play quieter, tense passages louder: wider dynamics)."""
    text = (caption or "").lower()
    tense = sum(1 for word in _TENSE_WORDS if re.search(rf"\b{re.escape(word)}\b", text))
    calm = sum(1 for word in _CALM_WORDS if re.search(rf"\b{re.escape(word)}\b", text))
    return min(0.95, max(0.05, 0.5 + 0.13 * tense - 0.13 * calm))


def parse_segments(text, total_seconds):
    """Parse 'end_seconds;bpm;[keyscale;][tension;]caption' lines into
    [{start,end,bpm,keyscale,tension,caption}].

    The keyscale field is optional (older 3-field lines work unchanged; the node's
    global keyscale input applies). A 4th field counts as keyscale only when it
    looks like one, so captions containing ';' keep working. The optional tension
    field (0..1 number, 'tension=0.8', or calm/low/medium/high/tense) sets the
    segment's backing loudness; without it tension is estimated from caption
    words. Range-style first fields ("0.0-15.8") from LLMs are tolerated: the
    end is used. LLM output is normalised before parsing: <think> blocks are
    dropped (core Generate Text does not strip them — a stray full-range line
    like "0-239" inside reasoning otherwise parses as the first segment and
    every real segment then looks out of order), entries are sorted by end
    and de-duplicated by end (last occurrence wins), so slightly out-of-order
    or duplicated LLM lines still parse instead of raising.
    """
    raw_text = text or ""
    truncated_thinking = "<think>" in raw_text.lower() and "</think>" not in raw_text.lower()
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    if "<think>" in text.lower():
        text = text[:text.lower().index("<think>")]
    entries = []
    prev_bpm = None
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        raw_parts = [p.strip() for p in line.split(";")]
        keyscale, tension, bpm_override = None, None, None
        key_prefix = _keyscale_prefix(raw_parts[1]) if len(raw_parts) >= 3 and not re.search(r"\d", raw_parts[1]) else None
        if key_prefix is not None:
            # Missing-bpm form 'end;keyscale[ descriptor];[tension;]caption' (LLMs
            # drop the bpm field): carry the previous segment's bpm (the tempo rule
            # keeps bpm constant anyway; 96 when there is no previous segment).
            keyscale = key_prefix
            bpm_override = prev_bpm if prev_bpm is not None else 96.0
            rest = raw_parts[1][re.match(r"^\s*", raw_parts[1]).end():]
            descriptor = rest[len(_keyscale_prefix(raw_parts[1])):].strip(" ;") if _keyscale_prefix(raw_parts[1]) else ""
            caption_parts = ([descriptor] if descriptor else []) + raw_parts[2:]
            if len(caption_parts) >= 2 and _parse_tension_value(caption_parts[0], allow_words=False) is not None:
                tension, caption_parts = _parse_tension_value(caption_parts[0], allow_words=False), caption_parts[1:]
            caption = ";".join(caption_parts).strip()
        elif len(raw_parts) >= 4 and _is_keyscale(raw_parts[2]):
            keyscale = raw_parts[2]
            parsed_tension = _parse_tension_value(raw_parts[3]) if len(raw_parts) >= 5 else None
            if parsed_tension is not None:
                tension, caption = parsed_tension, ";".join(raw_parts[4:]).strip()
            else:
                caption = ";".join(raw_parts[3:]).strip()
        elif len(raw_parts) >= 4 and _parse_tension_value(raw_parts[2], allow_words=False) is not None:
            tension, caption = _parse_tension_value(raw_parts[2], allow_words=False), ";".join(raw_parts[3:]).strip()
        elif len(raw_parts) >= 3:
            caption = ";".join(raw_parts[2:]).strip()
        else:
            raise ValueError(f"Segment line {lineno}: expected 'end_seconds;bpm;[keyscale;][tension;]caption', got: {line!r}")
        end_text = raw_parts[0].replace("\u2013", "-").replace("\u2014", "-")
        if "-" in end_text:
            end_text = end_text.rsplit("-", 1)[1]
        m_end = re.search(r"\d+(?:\.\d+)?", end_text)
        m_bpm = re.search(r"\d+(?:\.\d+)?", raw_parts[1])
        if not m_end or (not m_bpm and bpm_override is None):
            raise ValueError(f"Segment line {lineno}: end_seconds and bpm must be numbers: {line!r}")
        end = float(m_end.group(0))
        bpm = float(m_bpm.group(0)) if m_bpm else bpm_override
        if end <= 0:
            continue
        if not caption:
            raise ValueError(f"Segment line {lineno}: caption is empty")
        entries.append({"end": end, "bpm": bpm, "keyscale": keyscale,
                        "tension": tension, "caption": caption})
        prev_bpm = bpm
    by_end = {}
    for entry in entries:
        by_end[entry["end"]] = entry  # duplicate ends: last occurrence wins
    ordered = sorted(by_end.values(), key=lambda e: e["end"])
    if ordered and ordered[-1]["end"] > total_seconds + 2.0:
        # LLM scale/typo errors (e.g. ends x10): clamp monotonically to the audio
        # length like the Segment Planner does, last segment ending at total.
        clamped, last = [], 0.0
        for entry in ordered:
            end = min(max(entry["end"], last + 1.0), total_seconds)
            if end <= last:
                if end >= total_seconds and clamped:
                    clamped[-1] = dict(entry, end=total_seconds)  # overshoot tail: last caption wins
                continue
            entry = dict(entry)
            entry["end"] = end
            clamped.append(entry)
            last = end
        if clamped:
            clamped[-1]["end"] = total_seconds
            ordered = clamped
    segments = []
    start = 0.0
    for entry in ordered:
        entry["start"] = start
        segments.append(entry)
        start = entry["end"]
    if not segments:
        hint = ("the LLM ran out of its token budget inside <think> before emitting any segment lines "
                "(raise the Generate Text max_length, e.g. 8192, or shorten its thinking)"
                if truncated_thinking else
                "check the upstream planner/Generate Text output above — no line matched "
                "'<end_seconds>;<bpm>;[<keyscale>;]<caption>'")
        raise ValueError(f"No segments parsed ({hint}). Received: {raw_text.strip()[:300]!r}")
    return segments


def _chunk_plan(chunk, keyscale, duration=None):
    return "\n".join([
        f"bpm: {chunk['bpm']:.15g}",
        f"caption: {json.dumps(chunk['caption'])}",
        f"duration: {(chunk['end'] - chunk['start']) if duration is None else duration:.15g}",
        f"keyscale: {keyscale}",
        "language: en",
        "timesignature: 4",
    ])


def _unify_caption(segments, override=""):
    """Whole-scene caption: override, or the segment arc joined."""
    if override and override.strip():
        caption = override.strip()
    else:
        parts = []
        for segment in segments:
            cap = segment["caption"].replace(", instrumental only, no vocals, no singing", "").strip().rstrip(".")
            if cap:
                parts.append(cap)
        caption = "Cinematic instrumental score arc: " + "; then ".join(parts)
    if "no vocals" not in caption.lower():
        caption += ", instrumental only, no vocals, no singing"
    return caption


def _weighted_bpm(segments):
    total = sum(segment["end"] - segment["start"] for segment in segments)
    if total <= 0:
        return segments[0]["bpm"] if segments else 100.0
    return sum(segment["bpm"] * (segment["end"] - segment["start"]) for segment in segments) / total


def _whole_plan(chunks, keyscale, total):
    return "\n".join([
        f"bpm: {_weighted_bpm(chunks):.15g}",
        f"caption: {json.dumps(_unify_caption(chunks, ''))}",
        f"duration: {total:.15g}",
        f"keyscale: {keyscale}",
        "language: en",
        "timesignature: 4",
    ])


def _abc_key(keyscale):
    """'D minor' -> 'Dm', 'F major' -> 'F', 'Bb major' -> 'Bb' (ABC K: spelling)."""
    match = re.match(r"^([A-G])(#|b)?\s*(minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)?", str(keyscale).strip(), re.I)
    if not match:
        return "C"
    root = match.group(1).upper() + (match.group(2) or "")
    return root + ("m" if (match.group(3) or "").lower().startswith("min") else "")


def _merge_abc_fragments(fragments):
    """Merge per-segment ABC fragments into one score: first fragment's header,
    per-voice bodies concatenated in order, inline Q:/K: tempo/key changes at
    segment boundaries (for the single-pass render)."""
    header, order, merged = None, [], {}
    for index, (score, bpm, key) in enumerate(fragments):
        frag_header, frag_order, frag_voices = _split_abc_voices(score)
        if header is None:
            header = frag_header
        for voice in frag_order:
            if voice not in merged:
                merged[voice] = []
                order.append(voice)
            if index > 0:
                merged[voice].append(f"Q:1/4={bpm:g}")
                merged[voice].append(f"K:{_abc_key(key)}")
            merged[voice].extend(frag_voices[voice])
    out = list(header or [])
    for voice in order:
        out.extend(merged[voice])
    return "\n".join(out) + "\n"


def _split_abc_voices(score):
    """(header lines, voice order, {voice: lines incl. marker}) for an ABC score."""
    lines = [line.rstrip() for line in score.replace("\r\n", "\n").splitlines() if line.strip()]
    start = next((i for i, line in enumerate(lines) if re.match(r"^V:\s*\S+\s*$", line)), len(lines))
    header, order, voices, current = lines[:start], [], {}, None
    for line in lines[start:]:
        match = re.match(r"^V:\s*(\S+)\s*$", line)
        if match:
            current = match.group(1)
            if current not in voices:
                voices[current] = []
                order.append(current)
        if current is not None:
            voices[current].append(line)
    return header, order, voices


def _prepend_tail_bars(score, prev_score, n_bars=SHARED_BARS):
    """Insert the previous fragment's last `n_bars` bars (per voice) after each voice marker."""
    if n_bars <= 0:
        return score
    header, order, voices = _split_abc_voices(score)
    _, _, prev_voices = _split_abc_voices(prev_score)
    out = list(header)
    for voice in order:
        lines = voices[voice]
        out.append(lines[0])
        if voice in prev_voices:
            body = "\n".join(prev_voices[voice][1:])
            tail = "".join(re.findall(r"[^|]*\|", body)[-n_bars:]).strip()
            if tail:
                out.append(tail)
        out.extend(lines[1:])
    return "\n".join(out) + "\n"


def _append_head_bars(score, next_score, n_bars=0):
    """Append the next fragment's first `n_bars` bars (per voice) at the end of
    each voice in `score`: the previous segment renders past the boundary
    playing the same opening bars as the next segment (centered blend window)."""
    if n_bars <= 0:
        return score
    header, order, voices = _split_abc_voices(score)
    _, _, next_voices = _split_abc_voices(next_score)
    out = list(header)
    for voice in order:
        lines = voices[voice]
        out.append(lines[0])
        out.extend(lines[1:])
        if voice in next_voices:
            body = "\n".join(next_voices[voice][1:])
            head = "".join(re.findall(r"[^|]*\|", body)[:n_bars]).strip()
            if head:
                out.append(head)
    return "\n".join(out) + "\n"


def _trim_tail_bars(score, n_bars=0):
    """Drop the last `n_bars` bars of each voice (keeping at least one bar):
    the previous segment stops its own material early so its appended opening
    bars of the next segment align with the next render (combined window)."""
    if n_bars <= 0:
        return score
    header, order, voices = _split_abc_voices(score)
    out = list(header)
    for voice in order:
        lines = voices[voice]
        out.append(lines[0])
        body = "\n".join(lines[1:])
        parts = re.findall(r"[^|]*\|", body)
        if not parts:
            out.extend(lines[1:])
            continue
        kept = "".join(parts[:-n_bars]) if len(parts) > n_bars else parts[0]
        if kept.strip():
            out.append(kept.strip())
    return "\n".join(out) + "\n"


def _shared_head_seconds(prev_score, prev_chunk, chunk, blend_seconds=3.0):
    """Shared-head length as (seconds, bar count): whole bars nearest
    `blend_seconds` at the previous segment's tempo (metre from its ABC header)."""
    if blend_seconds <= 0:
        return 0.0, 0
    metre = re.search(r"^M:\s*(\d+)/(\d+)", prev_score, re.M)
    beats = int(metre.group(1)) if metre else 4
    bpm = float(prev_chunk["bpm"]) or 100.0
    sec_per_bar = beats * 60.0 / bpm
    n_bars = max(1, int(round(blend_seconds / sec_per_bar))) if sec_per_bar > 0 else SHARED_BARS
    cap = min(prev_chunk["end"] - prev_chunk["start"], chunk["end"] - chunk["start"]) / 2
    if n_bars * sec_per_bar > cap:
        n_bars = int(cap // sec_per_bar) if sec_per_bar > 0 else 0
    return n_bars * sec_per_bar, n_bars


def _abc_nominal_seconds(score):
    """(bar count in the first voice, nominal seconds from the M:/Q: header)."""
    _, order, voices = _split_abc_voices(score)
    bars = 0
    if order:
        bars = len(re.findall(r"[^|]*\|", "\n".join(voices[order[0]][1:])))
    metre = re.search(r"^M:\s*(\d+)/(\d+)", score, re.M)
    beats = int(metre.group(1)) if metre else 4
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)", score, re.M)
    bpm = float(tempo.group(3)) * 4 * int(tempo.group(1)) / int(tempo.group(2)) if tempo else 100.0
    return bars, bars * beats * 60.0 / bpm if bpm else 0.0


def _cat_seq_embeddings(tensors):
    was_2d = tensors[0].ndim == 2
    out = torch.cat([t.unsqueeze(0) if t.ndim == 2 else t for t in tensors], dim=1)
    return out[0] if was_2d else out


def _aligned_offsets(latents, offsets, max_shift=12):
    """Shift each chunk's placement (within ±max_shift frames) to maximize latent
    correlation with the previous chunk over their overlap — the shared-bars
    renders should coincide in phase/rhythm; the LM renders them slightly off."""
    if len(latents) < 2:
        return list(offsets)
    adjusted = [offsets[0]]
    for i in range(1, len(latents)):
        prev, cur = latents[i - 1], latents[i]
        prev_off = adjusted[i - 1]
        prev_end = prev_off + prev.shape[-1]
        best_lag, best_score = 0, -2.0
        for lag in range(-max_shift, max_shift + 1):
            cand = offsets[i] + lag
            lo, hi = max(cand, prev_off), min(prev_end, cand + cur.shape[-1])
            if hi - lo < 8:
                continue
            a = prev[:, :, lo - prev_off:hi - prev_off].float().flatten()
            b = cur[:, :, lo - cand:hi - cand].float().flatten()
            denom = float(a.norm() * b.norm())
            score = float((a @ b) / denom) if denom > 0 else -2.0
            if score > best_score:
                best_lag, best_score = lag, score
        adjusted.append(offsets[i] + (best_lag if best_score > 0.2 else 0))
    return adjusted


def _meter_of(score):
    """(beats_per_bar, beat_unit_denominator) from an ABC header M: field
    ('3/4' -> (3, 4), '6/8' -> (6, 8), 'C' -> (4, 4), 'C|' -> (2, 2)); default 4/4."""
    metre = re.search(r"^M:\s*(\S+)", score or "", re.M)
    if not metre:
        return 4, 4
    token = metre.group(1).strip()
    if token == "C":
        return 4, 4
    if token in ("C|", "C\\u007c"):
        return 2, 2
    match = re.match(r"(\d+)\s*/\s*(\d+)", token)
    if match:
        return max(1, int(match.group(1))), max(1, int(match.group(2)))
    return 4, 4


def _bar_frames(bpm, meter=(4, 4)):
    """Bar length in latent frames at quarter-note `bpm` for meter (num, den)."""
    bpm = float(bpm) or 100.0
    num, den = meter
    return FRAMES_PER_SECOND * (60.0 / bpm) * (4.0 / den) * num


def _latent_flux(latent):
    """Onset envelope of a [1, C, T] latent: mean positive frame-to-frame change
    (new activity), which isolates beat onsets better than absolute change."""
    x = latent[0].float()
    flux = (x[:, 1:] - x[:, :-1]).clamp(min=0).mean(dim=0)
    return torch.cat([torch.zeros(1, device=flux.device, dtype=flux.dtype), flux])


def _beat_phase(flux, bpm, center=None, beats_per_bar=4, beat_unit=4):
    """Downbeat phase (frame of a bar start, 0 <= phase < one bar) of the beat grid
    at `bpm` that best matches onset peaks, scored near `center` when given (tempo
    drift makes global phase misleading; the join only cares about the grid there).
    `beats_per_bar`/`beat_unit` come from the segment's ABC meter (3/4, 6/8, 7/8...),
    not a fixed 4/4. Returns (phase, score, mean_flux, confidence) with score
    normalized by summed beat weights and confidence = best / mean phase score."""
    bpm = float(bpm) or 100.0
    period = FRAMES_PER_SECOND * (60.0 / bpm) * (4.0 / float(beat_unit or 4))
    beats = max(1, int(beats_per_bar or 4))
    bar = period * beats
    total = int(flux.shape[-1])
    if center is None:
        lo, hi = 0, total
    else:
        lo, hi = max(0, int(center - 2 * bar)), min(total, int(center + 2 * bar) + 1)
    if hi - lo < 4 or total == 0:
        return 0, 0.0, 0.0, 0.0
    mean_flux = float(flux[lo:hi].mean()) if hi > lo else 0.0
    best_phase, best_score, scores = 0, -1.0, []
    for phase in range(int(round(bar))):
        score, weight_sum = 0.0, 0.0
        k = 0
        pos = float(phase)
        while pos < hi:
            if pos >= lo:
                w = 2.0 if k % beats == 0 else 1.0  # downbeats count double
                score += float(flux[min(total - 1, int(round(pos)))]) * w
                weight_sum += w
            k += 1
            pos = phase + k * period
        if weight_sum > 0:
            value = score / weight_sum
            scores.append(value)
            if value > best_score:
                best_phase, best_score = phase, value
    confidence = 0.0
    if scores and best_score > 0:
        mean_score = sum(scores) / len(scores)
        confidence = best_score / mean_score if mean_score > 0 else 0.0
    return best_phase, best_score, mean_flux, confidence


def _downbeat_offsets(latents, offsets, chunks, meters=None):
    """Shift each chunk so its downbeat nearest the join lands on the previous
    chunk's downbeat nearest the join: seams glue on strong beats, not on the
    nominal second. `meters` is the per-chunk ABC meter (num, den) list (3/4,
    6/8, 7/8...; default 4/4). Shifts are clamped to half a bar; joins without a
    confident beat grid keep their nominal placement. Correlation alignment runs
    afterwards as fine adjustment."""
    if len(latents) < 2 or len(chunks) < 2:
        return list(offsets)
    meters = list(meters) if meters else [(4, 4)] * len(chunks)
    adjusted = [offsets[0]]
    lags, notes = [], []
    for i in range(1, len(latents)):
        adjusted.append(offsets[i])
        lags.append(0)
        if i >= len(chunks):
            continue
        boundary = int(round(chunks[i]["start"] * FRAMES_PER_SECOND))
        prev_flux = _latent_flux(latents[i - 1])
        cur_flux = _latent_flux(latents[i])
        prev_local = boundary - adjusted[i - 1]
        cur_local = boundary - offsets[i]
        prev_meter = meters[i - 1] if i - 1 < len(meters) else (4, 4)
        cur_meter = meters[i] if i < len(meters) else (4, 4)
        prev_phase, prev_score, prev_mean, prev_conf = _beat_phase(
            prev_flux, chunks[i - 1]["bpm"], center=prev_local,
            beats_per_bar=prev_meter[0], beat_unit=prev_meter[1])
        cur_phase, cur_score, cur_mean, cur_conf = _beat_phase(
            cur_flux, chunks[i]["bpm"], center=cur_local,
            beats_per_bar=cur_meter[0], beat_unit=cur_meter[1])
        notes.append(f"j{i}: prev {prev_score / prev_mean if prev_mean else 0:.2f}x/{prev_conf:.2f} "
                     f"cur {cur_score / cur_mean if cur_mean else 0:.2f}x/{cur_conf:.2f}")
        if prev_conf < 1.12 or cur_conf < 1.12 or prev_score < 1.25 * prev_mean or cur_score < 1.25 * cur_mean:
            continue  # no confident beat grid near the join: keep nominal placement
        prev_bar = _bar_frames(chunks[i - 1]["bpm"], prev_meter)
        cur_bar = _bar_frames(chunks[i]["bpm"], cur_meter)
        prev_down = prev_phase + int(round((prev_local - prev_phase) / prev_bar)) * prev_bar
        cur_down = cur_phase + int(round((cur_local - cur_phase) / cur_bar)) * cur_bar
        lag = int(round((adjusted[i - 1] + prev_down) - (offsets[i] + cur_down)))
        lag = max(-int(round(cur_bar / 2)), min(int(round(cur_bar / 2)), lag))
        adjusted[i] = offsets[i] + lag
        lags[i - 1] = lag
    print(f"[ACE Accompaniment] downbeat shifts (frames): {lags} | score/mean+confidence: {'; '.join(notes)}")
    return adjusted


def _inherit_overlap_codes(prev_codes, codes, overlap, end_trim=0):
    """Start of `codes` becomes the tail of `prev_codes` over the shared
    region: the end of one segment's conditioning is fed into the beginning
    of the next, so both sides of a join are conditioned on identical music
    codes (the discrete-code equivalent of blending the conditioning).
    `end_trim` frames are skipped at the end of `prev_codes` (the anticipation
    half of the blend window, where the next segment's own new codes belong)."""
    end = prev_codes.shape[-1] - int(end_trim)
    n = min(int(overlap), end, codes.shape[-1])
    if n <= 0:
        return codes
    out = codes.clone()
    out[..., :n] = prev_codes[..., end - n:end]
    return out


def _assemble_conditioning(conds, offsets, whole_len=None, switch_frac=0.5, stochastic_curve=None, seed=0):
    """Place per-segment conditioning on one timeline, before any generation:
    music codes at their frame offsets (switching at `switch_frac` through each
    overlap window), prompt/lyric embeddings concatenated along the sequence dim.
    Returns (cond, whole_len); whole_len defaults to the last segment's end frame."""
    code_list = [c[0][1]["audio_codes"] for c in conds]
    frames = [code.shape[-1] for code in code_list]
    if whole_len is None:
        whole_len = offsets[-1] + frames[-1]
    overlaps = []
    for i in range(len(conds)):
        in_ov = min(frames[i], offsets[i - 1] + frames[i - 1] - offsets[i]) if i > 0 else 0
        out_ov = min(frames[i], offsets[i] + frames[i] - offsets[i + 1]) if i < len(conds) - 1 else 0
        overlaps.append((max(0, in_ov), max(0, out_ov)))
    switches = [int(round(switch_frac * overlaps[i][0])) if i > 0 else 0 for i in range(len(conds))]
    codes = torch.zeros(1, whole_len, dtype=code_list[0].dtype, device=code_list[0].device)
    for i, (code, off) in enumerate(zip(code_list, offsets)):
        if code.ndim == 1:
            code = code[None]
        in_ov, out_ov = overlaps[i]
        src_start = switches[i]
        dst_start = off + src_start
        if out_ov:
            n = max(0, off + frames[i] - (out_ov - switches[i + 1]) - dst_start)
        else:
            n = min(code.shape[-1] - src_start, whole_len - dst_start)
        if n > 0:
            codes[:, dst_start:dst_start + n] = code[:, src_start:src_start + n]
    if stochastic_curve:
        # Conditioning blend for discrete codes: inside each overlap, pick each
        # frame's code from the next segment with probability following the curve.
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
        for i in range(1, len(conds)):
            ov_start = offsets[i]
            ov_end = offsets[i - 1] + frames[i - 1]
            if ov_end - ov_start < 2:
                continue
            span = ov_end - ov_start
            t = torch.linspace(0, 1, span)
            p = torch.sin(t * torch.pi / 2) ** 2 if stochastic_curve == "equal_power" else t
            pick_next = torch.rand(span, generator=gen) < p
            prev_codes = code_list[i - 1][0] if code_list[i - 1].ndim > 1 else code_list[i - 1]
            next_codes = code_list[i][0] if code_list[i].ndim > 1 else code_list[i]
            prev_seg = prev_codes[ov_start - offsets[i - 1]:ov_end - offsets[i - 1]]
            next_seg = next_codes[:span]
            chosen = torch.where(pick_next.to(next_seg.device), next_seg.to(codes.device), prev_seg.to(codes.device))
            codes[:, ov_start:ov_end] = chosen.unsqueeze(0)
    prompt = _cat_seq_embeddings([c[0][0] for c in conds])
    lyrics = _cat_seq_embeddings([c[0][1]["lyrics"] for c in conds])
    return [[prompt, {"lyrics": lyrics, "audio_codes": codes}]], whole_len


def _assemble_timeline(latents, conds, offsets, curve="linear_mid", seed=0):
    """Overlap-add per-segment latents at frame `offsets` with the chosen blend
    curve; place codes on the same timeline (switching inside each overlap per
    the curve variant); concatenate caption embeddings along the sequence dim.
    Returns (whole_latent, whole_cond)."""
    frames = [lat.shape[-1] for lat in latents]
    # A middle segment's codes can overshoot its nominal end (LM token counts
    # vary), so the timeline must fit the furthest-ending segment, not just last.
    whole_len = max(off + size for off, size in zip(offsets, frames))
    device, dtype = latents[0].device, latents[0].dtype
    whole = torch.zeros(1, latents[0].shape[1], whole_len, device=device, dtype=torch.float32)
    weights = torch.zeros(whole_len, device=device, dtype=torch.float32)

    def fade(length):
        t = torch.linspace(0, 1, length, device=device, dtype=torch.float32)
        if curve in ("equal_power", "stochastic_equal_power"):
            return torch.sin(t * torch.pi / 2) ** 2
        if curve == "sqrt":
            return torch.sqrt(t)
        if curve == "square":
            return t * t
        if curve == "smoothstep":
            return t * t * (3 - 2 * t)
        return t  # linear_mid / early_switch / late_switch / inherit_full / long / short / stochastic_linear

    overlaps = []
    for i in range(len(latents)):
        in_ov = min(frames[i], offsets[i - 1] + frames[i - 1] - offsets[i]) if i > 0 else 0
        out_ov = min(frames[i], offsets[i] + frames[i] - offsets[i + 1]) if i < len(latents) - 1 else 0
        overlaps.append((max(0, in_ov), max(0, out_ov)))
    for i, (lat, off) in enumerate(zip(latents, offsets)):
        w = torch.ones(frames[i], device=device, dtype=torch.float32)
        in_ov, out_ov = overlaps[i]
        if in_ov:
            w[:in_ov] *= fade(in_ov)
        if out_ov:
            w[-out_ov:] *= 1.0 - fade(out_ov)
        src_start = max(0, -off)
        dst_start = max(0, off)
        n = min(frames[i] - src_start, whole_len - dst_start)
        if n <= 0:
            continue
        whole[:, :, dst_start:dst_start + n] += lat.float()[:, :, src_start:src_start + n] * w[src_start:src_start + n]
        weights[dst_start:dst_start + n] += w[src_start:src_start + n]
    whole = (whole / weights.clamp(min=1e-6)).to(dtype)

    switch_frac = {"early_switch": 0.25, "late_switch": 0.75, "inherit_full": 1.0}.get(curve, 0.5)
    stochastic = {"stochastic_linear": "linear", "stochastic_equal_power": "equal_power"}.get(curve)
    whole_cond, _ = _assemble_conditioning(conds, offsets, whole_len, switch_frac=switch_frac,
                                           stochastic_curve=stochastic, seed=seed)
    return whole, whole_cond


def _sdedit_sigmas(model_sampling, steps, strength):
    """Sigma schedule for a partial-denoise pass, mirroring KSampler's denoise handling."""
    steps = max(1, int(steps))
    strength = min(max(float(strength), 0.05), 1.0)
    if strength >= 0.999:
        return comfy.samplers.calculate_sigmas(model_sampling, "simple", steps)
    new_steps = max(steps, int(steps / strength))
    return comfy.samplers.calculate_sigmas(model_sampling, "simple", new_steps)[-(steps + 1):]


def _fix_backing_edges(timeline, rate):
    """Clean the backing edges: trim leading near-silence, loop-fill trailing
    near-silence (ping-pong, value-continuous at the seam), tiny edge fades
    against decoder clicks. Applied to the final backing."""
    x = timeline[0].float()
    if x.shape[-1] < rate:
        return timeline
    win = max(1, int(0.1 * rate))
    nwin = x.shape[-1] // win
    mono = x.mean(0)[:nwin * win].view(nwin, win)
    rms = mono.pow(2).mean(1).sqrt()
    if rms.numel() == 0 or float(rms.max()) <= 0:
        return timeline
    thresh = max(0.002, 0.02 * float(rms.max()))
    active = (rms > thresh).nonzero()
    if active.numel() == 0:
        return timeline
    head = int(active[0]) * win
    tail_start = (int(active[-1]) + 1) * win
    out = x
    if head > int(0.25 * rate):
        out = torch.cat([x[:, head:], torch.zeros_like(x[:, :head])], dim=1)
        tail_start -= head
        print(f"[ACE Accompaniment] trimmed {head / rate:.2f}s leading silence from backing")
    total = x.shape[-1]
    if total - tail_start > int(0.25 * rate):
        seg_len = min(tail_start, int(3 * rate))
        if seg_len > 0:
            seg = out[:, tail_start - seg_len:tail_start]
            pieces, pos, forward = [], tail_start, False  # start reversed: value-continuous seam
            while pos < total:
                piece = seg if forward else seg.flip(1)
                take = min(seg_len, total - pos)
                pieces.append(piece[:, :take])
                pos += take
                forward = not forward
            out = out.clone()
            out[:, tail_start:] = torch.cat(pieces, dim=1)[:, :total - tail_start]
            print(f"[ACE Accompaniment] loop-filled {(total - tail_start) / rate:.2f}s trailing silence in backing")
    fade = int(0.03 * rate)
    if fade > 0 and out.shape[-1] > 2 * fade:
        w = torch.sin(torch.linspace(0, 1, fade) * torch.pi / 2) ** 2
        out = out.clone()
        out[:, :fade] *= w
        out[:, -fade:] *= w.flip(0)
    return out.unsqueeze(0).contiguous()


def _apply_tension_gain(timeline, rate, chunks):
    """Scale the backing by per-segment tension (explicit `tension` field, else
    estimated from caption words): tension 0 -> -7 dB, 0.5 -> -1 dB, 1 -> +5 dB
    relative to the static music gain, smoothed over ~1.5 s so calm passages sit
    quieter and tense passages louder (wider dynamics, independent of the voice
    sidechain). Timeline is [1, C, T] at `rate`."""
    total = timeline.shape[-1]
    if total == 0 or not chunks:
        return timeline
    gain_db = torch.zeros(total, device=timeline.device, dtype=torch.float32)
    for chunk in chunks:
        tension = chunk.get("tension")
        if tension is None:
            tension = _caption_tension(chunk.get("caption", ""))
        lo = max(0, int(round(chunk["start"] * rate)))
        hi = min(total, int(round(chunk["end"] * rate)))
        if hi > lo:
            gain_db[lo:hi] = -7.0 + 12.0 * float(tension)
    smooth = max(3, int(1.5 * rate) | 1)
    kernel = torch.ones(smooth, device=timeline.device, dtype=torch.float32) / smooth
    padded = torch.nn.functional.pad(gain_db.view(1, 1, -1), (smooth // 2, smooth // 2), mode="replicate")
    gain_db = torch.nn.functional.conv1d(padded.view(1, 1, -1), kernel.view(1, 1, -1)).view(-1)[:total]
    linear = torch.pow(10.0, gain_db / 20.0)
    return (timeline.float() * linear).to(timeline.dtype)


def _tempo_jump(prev_chunk, chunk, tolerance=0.06):
    """True when the tempo changes too much for a bar-matched blend (half/double time counts as matching)."""
    ratio = chunk["bpm"] / prev_chunk["bpm"]
    return all(abs(ratio / m - 1.0) > tolerance for m in (0.5, 1.0, 2.0))


def _apply_transitions(timeline, rate, chunks, kind, seed):
    """Mask tempo-change joins on the finished backing [1, C, T]."""
    out = timeline.clone()
    total = out.shape[-1]
    gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    for prev, cur in zip(chunks, chunks[1:]):
        at = int(round(cur["start"] * rate))
        if not _tempo_jump(prev, cur) or not 0 < at < total:
            continue
        beat = int(rate * 60.0 / prev["bpm"])
        n = min(beat, at)
        if kind == "echo":
            tail = out[..., at - n:at].clone()
            tail *= torch.linspace(0, 1, n).clamp(max=0.05) * 20  # soft start, no click
            tail *= torch.linspace(1, 0, n).clamp(max=0.05) * 20
            for i in range(4):
                pos = at + i * n
                take = min(n, total - pos)
                if take > 0:
                    out[..., pos:pos + take] += tail[..., :take] * 0.6 ** (i + 1)
        elif kind == "pause":
            fade = min(int(0.02 * rate), n // 2)
            gain = torch.zeros(n)
            gain[:fade] = torch.linspace(1, 0, fade)
            out[..., at - n:at] *= gain
        elif kind == "impact":
            level = max(_rms(out[..., max(0, at - 2 * rate):at + 2 * rate]), 0.02)
            rise = min(2 * rate, at)
            noise = torch.randn(rise, generator=gen)
            noise = noise - torch.nn.functional.pad(noise[:-1], (1, 0))  # brighter hiss
            out[..., at - rise:at] += noise * torch.linspace(0, 1, rise) ** 3 * level
            hit = min(int(1.5 * rate), total - at)
            t = torch.arange(hit) / rate
            out[..., at:at + hit] += torch.sin(2 * torch.pi * 55 * t) * torch.exp(-4 * t) * level * 4
    peak = float(out.abs().max())
    return out / peak if peak > 1.0 else out


def _rms(tensor):
    return float(tensor.float().pow(2).mean().sqrt()) if tensor.numel() else 0.0


def _decode_waveform(audio):
    waveform = audio["waveform"] if isinstance(audio, dict) else audio
    if waveform.ndim == 3 and waveform.shape[-1] in (1, 2) and waveform.shape[1] > 2:
        waveform = waveform.transpose(1, 2)  # [B, T, C] -> [B, C, T]
    return waveform


def _mix_without_voice(backing, music_gain_db):
    """`audio` output when the optional voice input is not connected: backing
    alone, with the static music gain applied and peak-normalized if needed."""
    mix = backing.float() * (10.0 ** (float(music_gain_db) / 20.0))
    peak = float(mix.abs().max()) if mix.numel() else 0.0
    if peak > 0.99 and peak > 0:
        mix = mix * (0.99 / peak)
    return mix.contiguous()


class AceFlashAccompaniment:
    @classmethod
    def INPUT_TYPES(cls):
        segments_default = "\n".join([
            "36.1;96;C minor;Tense cinematic underscore, low pulsing strings and deep drone on C, ticking percussion like a countdown clock, steadily rising suspense, instrumental only, no vocals, no singing",
            "84.9;96;C minor;Same pulsing strings, C drone and ticking percussion as before, denser ostinato into urgent crisis, heavy taiko hits and brass stabs, ends on an Eb major chord, instrumental only, no vocals, no singing",
            "130.2;96;Eb major;Same string body pivoting through the Eb major chord into the relative major, dramatic tension turning to fragile hope, solo piano over the dark drone, hesitant then determined swell, instrumental only, no vocals, no singing",
            "184.6;96;Eb major;Same piano and drone easing back, suspense and dread, sparse piano notes and tremolo strings like a storm front, distant pulsing rhythm, ends on a Bb major dominant chord, instrumental only, no vocals, no singing",
            "239.4;96;Eb major;Same strings and piano opening out through the Bb dominant back to Eb major, triumphant resolution, warm heroic brass and soaring strings, calm confident landing mood, emotional release, instrumental only, no vocals, no singing",
        ])
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple. Its LM writes each segment's ABC score and music tokens."}),
                "model": ("MODEL", {"tooltip": "ACE Music Flash diffusion model from the same checkpoint (CheckpointLoaderSimple MODEL output)."}),
                "vae": ("VAE", {"tooltip": "ACE Music Flash VAE (audio decoder) from the same checkpoint. Decode-only: the voice audio is never encoded/regenerated."}),
                "segments": ("STRING", {"multiline": True, "default": segments_default,
                                        "tooltip": "One chunk per line: 'end_seconds;bpm;[keyscale;]mood caption' (keyscale field optional \\u2014 segments without it use the keyscale input; give segments their own key like D minor/F major to modulate tonality across acts). Ends are cumulative seconds on the voice timeline (last end = audio length). Optional tension field (0..1 number or calm/low/medium/high/tense) sets per-segment backing loudness; without it tension is read from caption words (calm/sparse = quieter, urgent/driving = louder). Defaults are the test clip's scene chunks (alert -> crisis -> hope -> blackout -> triumph); replace with your own boundaries/captions."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                                 "tooltip": "Base seed. ABC fragment and render of segment i use seed+i; the weld pass uses seed+1000."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Optional voice/premix track to score. Connect it to duck the backing under the voice and keep the voice in the mix; leave unconnected to generate the backing alone (length comes from the last segment's end second, no ducking)."}),
                "steps": ("INT", {"default": 15, "min": 1, "max": 100,
                                  "tooltip": "DiT sampling steps per segment render and for the weld pass. 15 is the native template value; lower is faster for previews."}),
                "keyscale": ("STRING", {"default": "D minor",
                                        "tooltip": "Default musical key for segments without their own keyscale field (segments can override per chunk for tonal modulation)."}),
                "blend_strength": ("FLOAT", {"default": 0.75, "min": 0.05, "max": 1.0, "step": 0.05,
                                             "tooltip": "Weld pass strength (like KSampler denoise) over the assembled latent/conditioning, chunked generation only (single_pass renders once and has no weld). NOT the segment mix ratio — that is fixed by blend_seconds/overlap_curve (50/50 at the blend-window midpoint). ~0.3 stays close to the per-segment renders (latent crossfade preserved), 0.75 (default) balances seam welding against fidelity \\u2014 best joins in testing, 1.0 = full re-render from the assembled conditioning (assembled latent, incl. its crossfade, ignored; only the code switch at the window midpoint carries the join)."}),
                "blend_seconds": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 15.0, "step": 0.1,
                                            "tooltip": "Join blend length in seconds; placement around the boundary per window mode (centered default: window [boundary-blend/2, boundary+blend/2], 50/50 on the boundary, codes switch on the boundary). In centered modes the previous segment is rendered playing this segment's opening bars across the second half of the window, so the old segment dissolves into the new material instead of being cut at the boundary. Bars are whole bars nearest to half the blend at the respective segment's tempo/meter. 0 = hard switch at the boundary."}),
                "generation": (["chunked", "chunked_seamless", "single_pass", "seamless"], {"default": "chunked",
                                                           "tooltip": "How the backing is generated from the pre-assembled conditioning timeline: chunked = render each segment separately (each opening with the previous segment's closing bars and inheriting its tail music codes), assemble latents on one timeline, then weld; chunked_seamless = hybrid: per-segment codes so the moods stay distinct, but every boundary gets an auto-generated transition bridge both sides play verbatim (seamless join), then weld; single_pass = render once from full noise over the assembled conditioning (ABC fragments only produced the music codes; there is no merged score and no weld pass)."}),
                "overlap_curve": (["linear_mid", "equal_power", "sqrt", "square", "smoothstep", "early_switch", "late_switch", "inherit_full", "long_overlap", "short_overlap", "stochastic_linear", "stochastic_equal_power"], {"default": "linear_mid",
                                                                                                                                                                                     "tooltip": "Join blend curve (chunked assembly): latent fade shape and where music codes switch inside the blend window. linear_mid = linear ramp, codes switch at midpoint (default); equal_power = sin^2 crossfade; sqrt/square/smoothstep fade shapes; early_switch/late_switch = codes switch at 25%/75% of the window; inherit_full = previous segment's codes held through the whole overlap (switch at its end); long_overlap/short_overlap = shared-bars window x2 / x0.5 of blend_seconds."}),
                "window": (["centered", "anticipation", "centered_anticipation"], {"default": "centered",
                                                            "tooltip": "Blend-window placement around each boundary (W = blend_seconds): centered = window [b-W/2, b+W/2], previous segment rendered past the boundary playing this segment's opening bars, 50/50 on the boundary (default); anticipation = window [b-W, b], this segment placed W/2 earlier so its new material starts at b-W/2 while the previous segment still exits at b; centered_anticipation = this segment placed W/2 earlier AND the previous segment stops its own material at b-W/2, playing this segment's opening bars from there to b \\u2014 new material is already sounding in both renders at 50% before the boundary and fully established on it."}),
                "music_gain_db": ("FLOAT", {"default": -12.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                            "tooltip": "Static backing gain in decibels before ducking. -12 dB suits narration."}),
                "duck_depth": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 0.95, "step": 0.01,
                                         "tooltip": "Sidechain ducking: 0 = static mix, 0.65 = backing drops to 35% under loud voice, 0.95 = almost silent under speech."}),
                "voice_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                            "tooltip": "Voice gain in decibels (0 = unity, untouched)."}),
                "transition": (["none", "echo", "pause", "impact"], {"default": "none",
                               "tooltip": "Used where tempo changes by more than 6%: no shared bars there; the join is masked with an echo tail, a one-beat pause, or a riser + hit."}),
                # Appended last so that saved workflows keep their widget order.
                "anchors": ("STRING", {"multiline": True, "default": "",
                            "tooltip": "seamless only, optional: '### 2' then 'V: Vocal' / 'V: Ins' bars (L:1/16, 4/4, each ending in |); '### end' = closing bars."}),
                "candidates": ("INT", {"default": 8, "min": 1, "max": 32,
                               "tooltip": "seamless only: score variants tried before an anchored join."}),
                "auto_anchors": ("BOOLEAN", {"default": False,
                                "tooltip": "seamless only: let the LM write a short transition bridge (2 bars) at every segment boundary, conditioned on the segment it opens (its caption/plan and key/tempo changes). Both sides of each join then share identical notation — the previous segment is chosen to lead into the bridge, the next one starts verbatim from it — so everything is seamless without typing anchors by hand. Manual anchors keep priority over the auto ones."}),
            },
        }

    DESCRIPTION = "Scores an existing voice/premix track with generated instrumental backing, ABC-continuously: the LM writes an ABC fragment per mood segment, every segment after the first opens with the previous segment's closing bars prepended verbatim (identical notation at the join) and inherits its tail music codes over the shared region. All conditioning (prompt/lyrics embeddings + music codes) is encoded per segment and assembled on one timeline before any generation; then either chunked (per-segment renders, latents overlap-added, one weld render melts the joins) or single_pass (one render from full noise over the assembled conditioning; ABC only produced the codes, no merged score, no weld) \\u2014 duck-mixed under the untouched voice; backing loudness follows per-segment tension (calm quieter, tense louder), and chunked joins glue on detected downbeats in each segment's own meter (3/4, 6/8, 7/8...). Alignment is chunk-level (duration/tempo/mood), not word-level."
    RETURN_TYPES = ("AUDIO", "FLOAT", "AUDIO", "STRING")
    RETURN_NAMES = ("audio", "seconds", "backing", "abc")
    OUTPUT_TOOLTIPS = ("Voice with generated backing ducked underneath (with music_gain_db applied), or the gained backing alone if the optional audio input is not connected.",
                       "Audio length in seconds (voice track length, or backing length when audio is not connected).",
                       "Generated backing only (no voice), 48 kHz stereo, before duck mixing.",
                       "The score: one continuous ABC in seamless mode, per-segment fragments otherwise.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, clip, model, vae, audio=None, segments="", seed=42,
            steps=15, keyscale="D minor", blend_strength=0.75, blend_seconds=3.0, generation="chunked",
            overlap_curve="linear_mid", window="centered",
            music_gain_db=-12.0, duck_depth=0.65, voice_gain_db=0.0,
            transition="none", anchors="", candidates=8, auto_anchors=False):
        if not isinstance(audio, dict) or audio.get("waveform") is None:
            audio = None
        if generation == "seamless":
            from .seamless import render_seamless  # imports helpers from this module
            return render_seamless(clip, model, vae, audio, segments, seed, steps, keyscale, blend_seconds,
                                   overlap_curve, window, music_gain_db, duck_depth, voice_gain_db,
                                   transition, anchors, candidates, auto_anchors)
        if generation == "chunked_seamless":
            from .seamless import render_chunked_seamless  # imports helpers from this module
            return render_chunked_seamless(clip, model, vae, audio, segments, seed, steps, keyscale,
                                           blend_strength, blend_seconds, overlap_curve, window,
                                           music_gain_db, duck_depth, voice_gain_db, transition, candidates)
        if audio is not None:
            voice_wave = audio["waveform"]
            rate = audio["sample_rate"]
            if voice_wave.ndim == 2:
                voice_wave = voice_wave[None]
            total = voice_wave.shape[-1] / rate
            chunks = parse_segments(segments, total)
        else:
            voice_wave = None
            rate = 48000
            chunks = parse_segments(segments, 1e9)
            total = chunks[-1]["end"]

        device = mm.get_torch_device()
        gen_rate = 48000
        sampling = flash_sampling({}, "plan", "abc", "music")

        # 1) ABC fragment per segment (common preparation for both strategies).
        fragments = []
        for ci, chunk in enumerate(chunks):
            seg_key = chunk.get("keyscale") or keyscale
            duration = chunk["end"] - chunk["start"]
            # Fragment generation only: loop_depth=1 and a duration-scaled token
            # cap (the LM sometimes runs to the 8192 limit at a few tok/s).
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
            print(f"[ACE Accompaniment] segment {ci + 1}: ABC bars={_bars} nominal={_nominal:.1f}s (plan {duration:.1f}s)")

        # 2) Encode every segment first — conditioning is fully assembled
        #    before any DiT generation. Each segment after the first opens
        #    with the previous segment's closing bars in its ABC, and its
        #    music codes inherit the previous segment's tail codes over the
        #    shared region (conditioning end fed into conditioning start).
        enc_conds, offsets = [], []
        for ci, chunk in enumerate(chunks):
            seg_key = chunk.get("keyscale") or keyscale
            eff_blend = blend_seconds * (2.0 if overlap_curve == "long_overlap" else 0.5 if overlap_curve == "short_overlap" else 1.0)
            # Blend-window placement (window mode), W = eff_blend:
            # - centered: window [b-W/2, b+W/2]; this segment opens with the previous
            #   segment's closing bars (head) and the PREVIOUS segment was rendered
            #   past the boundary playing this segment's opening bars (extension), so
            #   both renders play identical notation across the whole window, 50/50 on b.
            # - anticipation: window [b-W, b]; this segment is placed eff/2 earlier so
            #   its new material starts at b-W/2 (previous segment exits at b).
            # - centered_anticipation: this segment placed eff/2 earlier (new material
            #   from b-W/2) AND the previous segment stops its own material at b-W/2
            #   and plays this segment's opening bars from there to b instead of its
            #   own tail, so the new material is already playing in both renders at 50%:
            #   the old phrase dissolves early, the new one is established by the boundary.
            antic_seconds = eff_blend / 2.0 if window in ("anticipation", "centered_anticipation") else 0.0
            head_seconds, join_ext_seconds, join_antic_seconds = 0.0, 0.0, 0.0
            if ci == 0 or (transition != "none" and _tempo_jump(chunks[ci - 1], chunk)):
                abc_i = fragments[ci]
            else:
                head_seconds, head_bars = _shared_head_seconds(fragments[ci - 1], chunks[ci - 1], chunk, eff_blend / 2.0)
                join_ext_seconds = _shared_head_seconds(fragments[ci], chunk, chunk, eff_blend / 2.0)[0]
                join_antic_seconds = antic_seconds
                abc_i = _prepend_tail_bars(fragments[ci], fragments[ci - 1], head_bars)
            ext_seconds, trunc_seconds = 0.0, 0.0
            if ci + 1 < len(chunks) and not (transition != "none" and _tempo_jump(chunk, chunks[ci + 1])):
                if window == "centered_anticipation":
                    trunc_seconds = eff_blend / 2.0
                    n_trunc = _shared_head_seconds(fragments[ci], chunk, chunk, trunc_seconds)[1]
                    if n_trunc:
                        abc_i = _trim_tail_bars(abc_i, n_trunc)
                if window in ("centered", "centered_anticipation"):
                    ext_seconds, ext_bars = _shared_head_seconds(fragments[ci + 1], chunks[ci + 1], chunks[ci + 1], eff_blend / 2.0)
                    if ext_bars:
                        abc_i = _append_head_bars(abc_i, fragments[ci + 1], ext_bars)
            pos_sec = chunk["start"] - head_seconds - join_antic_seconds
            render_duration = chunk["end"] - pos_sec + ext_seconds - trunc_seconds
            offset = int(round(pos_sec * FRAMES_PER_SECOND))
            tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]", duration=render_duration,
                                   seed=seed + ci, plan=_chunk_plan(chunk, seg_key, duration=render_duration),
                                   use_abc=True, abc=abc_i, sampling=sampling, loop_depth=2)
            with torch.inference_mode():
                cond = encode_with_fixed_codes(clip, tokens)
            if enc_conds and head_seconds > 0:
                prev_codes = enc_conds[-1][0][1]["audio_codes"]
                # Inherit only over the shared-bars head. The previous segment's
                # codes matching the head region end before its tail: centered skips
                # its extension past the boundary, the anticipation modes skip the
                # anticipation half (where this segment's own new codes belong).
                trim_seconds = join_ext_seconds if window == "centered" else join_antic_seconds
                head_frames = int(round(head_seconds * FRAMES_PER_SECOND))
                cond[0][1]["audio_codes"] = _inherit_overlap_codes(
                    prev_codes, cond[0][1]["audio_codes"], head_frames,
                    end_trim=int(round(trim_seconds * FRAMES_PER_SECOND)))
            enc_conds.append(cond)
            offsets.append(offset)

        # 3) Generation strategy over the pre-assembled conditioning.
        latents, conds, weld = [], [], True
        if generation == "single_pass":
            # One render: full-length noise latent + conditioning timeline
            # assembled above. ABC fragments already played their role
            # (they produced these codes); no merged score, no weld.
            cond_whole, whole_len = _assemble_conditioning(
                enc_conds, offsets,
                stochastic_curve={"stochastic_linear": "linear", "stochastic_equal_power": "equal_power"}.get(overlap_curve),
                seed=seed)
            with torch.inference_mode():
                latent = torch.zeros((1, 128, whole_len), device=device, dtype=torch.float32)
                noise = comfy.sample.prepare_noise(latent, seed)
                sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
                samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                                     cond_whole, [], latent, seed=seed)
            latents.append(samples.detach())
            conds.append(cond_whole)
            offsets = [0]
            weld = False
        else:
            # Chunked: render each segment from its own conditioning, then
            # assemble latents + conditioning on one timeline and weld.
            conds = enc_conds
            for ci, cond in enumerate(conds):
                frames = cond[0][1]["audio_codes"].shape[-1]
                with torch.inference_mode():
                    latent = torch.zeros((1, 128, frames), device=device, dtype=torch.float32)
                    noise = comfy.sample.prepare_noise(latent, seed + ci)
                    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
                    samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                                         cond, [], latent, seed=seed + ci)
                latents.append(samples.detach())

        # 4) Assemble one latent + conditioning timeline; chunked welds it in
        #    one partial-denoise pass, single_pass already rendered it whole.
        meters = [_meter_of(fragment) for fragment in fragments]
        db_offsets = _downbeat_offsets(latents, offsets, chunks, meters)
        aligned = _aligned_offsets(latents, db_offsets)
        if aligned != offsets:
            print(f"[ACE Accompaniment] join alignment shifts (frames): {[a - o for a, o in zip(aligned, offsets)]}")
        whole, cond_whole = _assemble_timeline(latents, conds, aligned, curve=overlap_curve, seed=seed)
        with torch.inference_mode():
            if weld:
                sigmas = _sdedit_sigmas(model.get_model_object("model_sampling"), steps, blend_strength)
                noise = comfy.sample.prepare_noise(whole, seed + 1000)
                samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                                     cond_whole, [], whole, seed=seed + 1000)
            else:
                samples = whole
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

        print(f"[ACE Accompaniment] {len(chunks)} segment(s), backing rms={_rms(timeline):.4f}")
        # Transitions sit on chunk boundaries; edge trim shifts the audio,
        # so mask the joins first, then clean the edges.
        if transition != "none":
            timeline = _apply_transitions(timeline, gen_rate, chunks, transition, seed)
        timeline = _fix_backing_edges(timeline, gen_rate)
        timeline = _apply_tension_gain(timeline, gen_rate, chunks)

        backing = {"waveform": timeline.contiguous().float(), "sample_rate": gen_rate}
        if voice_wave is not None:
            mix = duck_waveforms(voice_wave, rate, timeline, gen_rate,
                                 music_gain_db, voice_gain_db, duck_depth, normalize=True)
            out_rate = rate
        else:
            mix = _mix_without_voice(timeline, music_gain_db)
            out_rate = gen_rate
        return ({"waveform": mix.float(), "sample_rate": out_rate}, mix.shape[-1] / out_rate, backing,
                "\n\n".join(fragments))
