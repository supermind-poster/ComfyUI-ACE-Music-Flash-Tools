"""Mechanical anchor preview: ABC bars -> audio, no generation.

Parses the '### N' anchor notation (V: Vocal / V: Ins bars) into note events and
renders them with a small additive synth — sine plus soft harmonics and a quick
attack/decay envelope — one voice per 'V:' line, mixed to a slightly spread
stereo clip. Purely notation -> waveform: no LM, no DiT, no SheetSage2, no seed.
Create Anchors uses it to audition the bars it produced; the preview is
deterministic and costs a few milliseconds.

Octave convention (matches both SheetSage2's ABC and the pack's relative
pitch helper): middle C = `C` (MIDI 60), lowercase letters sit an octave up,
`'` raises, `,` lowers. Chord prefixes ("...") and inline [K:]/[M:] markers are
skipped — the preview sounds the melody line.
"""
import math
import re

import torch

SR = 48000
SEMI = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
LETTERS = "ABCDEFGabcdefg"  # note letters (A-G, a-g); Z/z are rests, handled apart
VOICE_TIMBRE = {  # harmonic amplitudes, gain
    "Vocal": ([1.0, 0.30, 0.12], 0.50),
    "Ins": ([1.0, 0.15], 0.42),
}
VOICE_PAN = {"Vocal": (0.70, 0.30), "Ins": (0.30, 0.70)}  # (left, right)


def units_per_bar(meter, unit_den):
    """Units (of 1/unit_den of a whole note) per bar: 4/4 with L:1/16 -> 16."""
    num, den = meter
    return num * unit_den / den


def _read_dur(s, i):
    """Duration suffix after a note: integer multiplier and optional /denominator."""
    m = re.compile(r"(\d*)(?:/(\d+))?").match(s, i)
    mult = int(m.group(1)) if m.group(1) else 1
    div = int(m.group(2)) if m.group(2) else 1
    return mult / div, m.end()


def parse_events(bar, bar_units):
    """One ABC bar -> [(start, dur, midi|None)] in unit time, padded to bar_units.

    Handles accidentals (^ _ =, doubled), octave marks (' ,), duration
    multipliers (/denominators), ties ('-' SheetSage2 style and '_' after a
    note), rests (z with duration, Z as a full bar), chord prefixes ("...") and
    inline [K:]/[M:] markers (skipped). Unknown characters are skipped.
    """
    raw = []  # (start, dur, midi, tie)
    t = 0.0
    i, n = 0, len(bar)
    while i < n:
        ch = bar[i]
        if ch in " |:":
            i += 1
            continue
        if ch == '"':
            j = bar.find('"', i + 1)
            i = n if j < 0 else j + 1
            continue
        if ch == "[":
            j = bar.find("]", i + 1)
            i = n if j < 0 else j + 1
            continue
        if ch == "Z":
            raw.append((t, bar_units, None, False))
            t += bar_units
            i += 1
            continue
        if ch == "z":
            i += 1
            dur, i = _read_dur(bar, i)
            raw.append((t, dur, None, False))
            t += dur
            continue
        if ch == "-" and raw:  # SheetSage2 tie
            p, d, m, _ = raw[-1]
            raw[-1] = (p, d, m, True)
            i += 1
            continue
        if ch == "_" and raw and (i + 1 >= n or bar[i + 1] not in LETTERS):
            p, d, m, _ = raw[-1]  # tie after a note (not a flat before a letter)
            raw[-1] = (p, d, m, True)
            i += 1
            continue
        if ch in "^_=" and i + 1 < n and bar[i + 1] in LETTERS:
            acc = 0
            while i < n and bar[i] in "^_=":
                acc += 1 if bar[i] == "^" else (-1 if bar[i] == "_" else 0)
                i += 1
            letter = bar[i]
            i += 1
            marks = 0
            while i < n and bar[i] in "',":
                marks += 1 if bar[i] == "'" else -1
                i += 1
            midi = 60 + SEMI[letter.lower()] + (12 if letter.islower() else 0) + 12 * marks + acc
            dur, i = _read_dur(bar, i)
            raw.append((t, dur, midi, False))
            t += dur
            continue
        if ch in LETTERS:
            i += 1
            marks = 0
            while i < n and bar[i] in "',":
                marks += 1 if bar[i] == "'" else -1
                i += 1
            midi = 60 + SEMI[ch.lower()] + (12 if ch.islower() else 0) + 12 * marks
            dur, i = _read_dur(bar, i)
            raw.append((t, dur, midi, False))
            t += dur
            continue
        i += 1  # unknown character
    merged = []
    for start, dur, midi, tie in raw:
        if merged and merged[-1][3] and merged[-1][2] == midi and midi is not None:
            p, d, m, _ = merged[-1]  # previous note tied into this one -> merge
            merged[-1] = (p, d + dur, m, False)
        else:
            merged.append((start, dur, midi, tie))
    events = [(s, d, m) for s, d, m, _ in merged]
    total = sum(d for _, d, _ in events)
    if total < bar_units:  # pad a short bar with a rest so timing stays on the grid
        events.append((total, bar_units - total, None))
    return events


def _tone(freq, dur_samples, sr, harmonics, gain):
    t = torch.arange(dur_samples, dtype=torch.float32) / sr
    wave = torch.zeros(dur_samples, dtype=torch.float32)
    for h, amp in enumerate(harmonics):
        wave += amp * torch.sin(2 * math.pi * freq * (h + 1) * t)
    dur_s = dur_samples / sr
    attack = torch.clamp(t / 0.008, max=1.0)
    decay = torch.exp(-2.5 * t / max(dur_s, 0.02))
    release = torch.clamp((dur_s - t) / min(0.015, dur_s / 2), min=0.0, max=1.0)
    return wave * attack * (0.35 + 0.65 * decay) * release * gain


def render_voice(events, unit_sec, sr=SR, timbre=None):
    """Note events -> mono waveform tensor (seconds of audio)."""
    harmonics, gain = timbre or VOICE_TIMBRE["Ins"]
    span = max(((s + d) for s, d, _ in events), default=0.0)
    length = int(round(span * unit_sec * sr))
    out = torch.zeros(max(length, 1), dtype=torch.float32)
    for start, dur, midi in events:
        if midi is None or dur <= 0:
            continue
        s0 = int(round(start * unit_sec * sr))
        n = int(round(dur * unit_sec * sr))
        if n <= 0:
            continue
        freq = 440.0 * 2 ** ((midi - 69) / 12)
        tone = _tone(freq, n, sr, harmonics, gain)
        end = min(s0 + n, out.shape[0])
        out[s0:end] += tone[: end - s0]
    return out


def render_anchor_clip(bars, bpm, metre=(4, 4), unit_den=16, sr=SR):
    """One anchor's {voice: [bars]} -> a stereo float tensor at `bpm` (mechanical synth)."""
    bar_units = units_per_bar(metre, unit_den)
    unit_sec = 4.0 * (60.0 / bpm) / unit_den
    rendered = {}
    for voice, voice_bars in bars.items():
        events = []
        for bar in voice_bars:
            events += parse_events(bar, bar_units)
        rendered[voice] = render_voice(events, unit_sec, sr, VOICE_TIMBRE.get(voice))
    span = max((v.shape[0] for v in rendered.values()), default=0)
    clip = torch.zeros(2, max(span, 1), dtype=torch.float32)
    for voice, wave in rendered.items():
        left, right = VOICE_PAN.get(voice, (0.5, 0.5))
        clip[0, : wave.shape[0]] += wave * left
        clip[1, : wave.shape[0]] += wave * right
    return clip


def preview_anchors(anchors, chunks, metres=None, gap=0.08, sr=SR):
    """{key: {voice: [bars]}} -> one stereo AUDIO dict, anchors played in order.

    `chunks` supplies each anchor's tempo (anchor k opens segment k; 'end' uses
    the last segment). `metres` optionally overrides {key: ((num, den), unit_den)}
    per anchor (SheetSage2's own M:/L:); default 4/4 with L:1/16.
    """
    metres = metres or {}
    clips = []
    keys = sorted(k for k in anchors if k != "end")
    if "end" in anchors:
        keys.append("end")
    for key in keys:
        bpm = chunks[min(max(int(key) if key != "end" else len(chunks), 1), len(chunks)) - 1]["bpm"]
        metre, unit_den = metres.get(key, ((4, 4), 16))
        clips.append(render_anchor_clip(anchors[key], bpm, metre, unit_den, sr))
        clips.append(torch.zeros(2, int(round(gap * sr)), dtype=torch.float32))
    if not clips:
        return {"waveform": torch.zeros(2, 1), "sample_rate": sr}
    whole = torch.cat(clips, dim=1)
    peak = whole.abs().max().item()
    if peak > 1e-6:
        whole = whole * (0.85 / peak)
    return {"waveform": whole, "sample_rate": sr}