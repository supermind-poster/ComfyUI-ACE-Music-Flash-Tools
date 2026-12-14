"""ABC score surgery: precision levers for how strictly a cover follows its reference.

Pure string processing, no model needed. The reference score keeps its melody
and chords only as far as these tools let it: strip the chords, drop the
instrumental voice, trim silent trailing bars, keep the first bars, or scale
the tempo (which also changes the estimated length).
"""
import re

_CHORD_RE = re.compile(r'"[^"]*"')
_VOICE_RE = re.compile(r"^V:\s*(Vocal|Ins)\b\s*(.*)$")
_REST_BAR_RE = re.compile(r"\s*(z|Z)\d*\s*")


def clean_abc(abc):
    abc = re.sub(r"```[A-Za-z]*", "", abc)  # also drops the language tag
    return abc.replace("\r\n", "\n").replace("<abc>", "").replace("</abc>", "").strip() + "\n"


def strip_chords(abc):
    # Chord annotations live in the music; voice definition lines carry quoted
    # names (name="Vocal Melody") that must stay intact.
    return "\n".join(line if _voice_switch(line) and _voice_switch(line)[1] else _CHORD_RE.sub("", line)
                     for line in abc.splitlines()) + "\n"


def _note_count(abc, voice):
    lines = abc.splitlines()
    count = 0
    for index, current in _body_lines(lines):
        if current == voice:
            count += len(re.findall(r"[A-Ga-g]", _CHORD_RE.sub("", lines[index])))
    return count


def lead_voice(abc):
    """The voice that actually carries notes (Vocal for a hum, Ins for a cowbell line)."""
    return "Ins" if _note_count(abc, "Ins") > _note_count(abc, "Vocal") else "Vocal"


def _voice_switch(line):
    match = _VOICE_RE.match(line.strip())
    if not match:
        return None
    return match.group(1), match.group(2).strip()


def keep_voice(abc, keep="Vocal"):
    """Drop the other voice (definition line and its body) from a multi-voice score."""
    out, current = [], None
    for line in abc.splitlines():
        switch = _voice_switch(line)
        if switch:
            name, rest = switch
            if rest:  # voice definition in the header, e.g. 'V: Vocal clef=treble ...'
                if name == keep:
                    out.append(line)
                current = None
                continue
            current = name
            if name == keep:
                out.append(line)
            continue
        if current is not None and current != keep:
            continue
        out.append(line)
    return "\n".join(out).strip() + "\n"


def _body_lines(lines):
    """Yield (index, voice) for music lines, tracking V: switches."""
    current = None
    for index, line in enumerate(lines):
        switch = _voice_switch(line)
        if switch and not switch[1]:
            current = switch[0]
            continue
        if switch:
            current = None
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("%", "X:", "T:", "M:", "L:", "Q:", "K:", "R:", "W:")):
            continue
        yield index, current


def _is_rest_bar(segment):
    return _REST_BAR_RE.fullmatch(_CHORD_RE.sub("", segment)) is not None


def _voice_bars(lines):
    """voice -> list of (line_index, bar_index_within_line), bars in score order."""
    voices = {}
    for index, voice in _body_lines(lines):
        segments = lines[index].split("|")
        count = len(segments) - 1 if segments[-1].strip() == "" else len(segments)
        voices.setdefault(voice, []).extend((index, bar) for bar in range(count))
    return voices


def _rebuild_bars(abc, keep):
    """keep: voice -> number of leading bars to keep. Rebuilds the affected lines."""
    lines = abc.splitlines()
    voices = _voice_bars(lines)
    rebuilt = {}
    for voice, entries in voices.items():
        limit = keep.get(voice, len(entries))
        if limit >= len(entries):
            continue
        per_line = {}
        for position, (index, bar) in enumerate(entries):
            if position < limit:
                per_line.setdefault(index, []).append(bar)
        for index, bars in per_line.items():
            segments = lines[index].split("|")
            kept = [segments[bar] for bar in range(len(segments)) if bar in bars]
            rebuilt[index] = "|".join(kept) + ("|" if lines[index].rstrip().endswith("|") else "")
        for index, _bar in entries:
            if index not in per_line:
                rebuilt[index] = None
    out = []
    for index, line in enumerate(lines):
        if index in rebuilt:
            if rebuilt[index]:
                out.append(rebuilt[index])
        else:
            out.append(line)
    return "\n".join(out).strip() + "\n"


def trim_trailing_empty_bars(abc):
    """Remove trailing rest-only bars, the same count from every voice."""
    lines = abc.splitlines()
    voices = _voice_bars(lines)
    if not voices:
        return abc
    counts = {voice: len(entries) for voice, entries in voices.items()}
    total = min(counts.values())
    if total <= 1:
        return abc
    trim = 0
    for offset in range(1, total):
        def segment_at(voice, from_end):
            index, bar = voices[voice][-from_end]
            return lines[index].split("|")[bar]
        if all(_is_rest_bar(segment_at(voice, offset)) for voice in voices):
            trim = offset
        else:
            break
    if not trim:
        return abc
    return _rebuild_bars(abc, {voice: count - trim for voice, count in counts.items()})


def scale_tempo(abc, factor):
    if factor <= 0:
        raise ValueError("tempo factor must be positive")
    match = re.search(r"(?m)^(Q:\s*\d+/\d+\s*=\s*)(\d+(?:\.\d+)?)", abc)
    if not match:
        return abc
    value = float(match.group(2)) * factor
    text = str(int(round(value))) if float(value).is_integer() else f"{value:.1f}"
    return abc[:match.start(2)] + text + abc[match.end(2):]


def count_bars(abc):
    voices = _voice_bars(abc.splitlines())
    if not voices:
        return 0
    preferred = voices.get("Vocal") or next(iter(voices.values()))
    return len(preferred)


def estimate_seconds(abc):
    """Bars x metre at the score tempo. Approximate: pickups count as full bars."""
    tempo = re.search(r"(?m)^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)", abc)
    metre = re.search(r"(?m)^M:\s*(\d+)/(\d+)", abc)
    bars = count_bars(abc)
    if not tempo or not metre or not bars:
        return 0.0
    bpm = float(tempo.group(3)) * 4 * int(tempo.group(1)) / int(tempo.group(2))
    quarters_per_bar = int(metre.group(1)) * 4 / int(metre.group(2))
    return round(bars * quarters_per_bar * 60.0 / bpm, 2) if bpm > 0 else 0.0


class AceFlashScoreTools:
    DESCRIPTION = "Deterministic ABC score surgery with no model involved: keep the lead voice only, strip chord annotations, drop the other voice, trim trailing rest-only bars, keep the first N bars, or scale the tempo. This is where you decide how strictly a cover follows its reference melody and harmony."
    @classmethod
    def INPUT_TYPES(cls):
        text = {"multiline": True, "default": ""}
        return {"required": {
            "abc": ("STRING", {**text, "tooltip": "ABC score from SheetSage2, Generate ABC, or pasted by hand. Code fences and <abc> tags are cleaned automatically."}),
            "mode": (["passthrough", "melody_only", "vocal_only", "strip_chords",
                      "trim_trailing_silence", "first_bars", "tempo_scale"],
                      {"tooltip": "passthrough: clean only. melody_only: lead voice (whichever track carries the notes) without chords \u2014 loosest faithful option. vocal_only: Vocal voice only, chords kept. strip_chords: both voices, no chord annotations. trim_trailing_silence: remove trailing rest-only bars from every voice. first_bars: keep first N bars per voice. tempo_scale: multiply the Q: tempo."}),
            "bars": ("INT", {"default": 16, "min": 1, "max": 100000, "tooltip": "first_bars mode only: number of bars kept per voice."}),
            "tempo_factor": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.01, "tooltip": "tempo_scale mode only: multiplier for the Q: tempo (1.5 = 50% faster). Also changes the seconds estimate."}),
        }}

    RETURN_TYPES = ("STRING", "INT", "FLOAT")
    RETURN_NAMES = ("abc", "bars", "seconds")
    OUTPUT_TOOLTIPS = ("Transformed ABC score.", "Bar count of the lead/first voice after transformation.", "Estimated duration in seconds from bars x metre at the score tempo (pickups count as full bars).")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, abc, mode, bars, tempo_factor):
        abc = clean_abc(abc)
        if not abc.strip():
            raise ValueError("The score is empty")
        if mode == "melody_only":
            # Keep the lead voice only (whichever track carries the notes), no chords.
            abc = strip_chords(keep_voice(abc, lead_voice(abc)))
        elif mode == "vocal_only":
            abc = keep_voice(abc, "Vocal")
        elif mode == "strip_chords":
            abc = strip_chords(abc)
        elif mode == "trim_trailing_silence":
            abc = trim_trailing_empty_bars(abc)
        elif mode == "first_bars":
            abc = _rebuild_bars(abc, {voice: bars for voice in _voice_bars(abc.splitlines())})
        elif mode == "tempo_scale":
            abc = scale_tempo(abc, tempo_factor)
        return (abc, count_bars(abc), estimate_seconds(abc))
