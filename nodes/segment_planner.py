"""LLM segment planner: hear the voice (Qwen3-ASR), read its meaning (text LLM),
write mood segments for the Accompaniment node in its exact line format.

Pipeline inside the node:
1. Qwen3-ASR (bundled qwen3_asr/ engine, model passed in) transcribes the audio.
2. The forced aligner (optional second model) times every word; sentences get
   [start-end] stamps. Without an aligner, sentence times are estimated by
   proportional word counts over the audio length.
3. A text LLM (Qwen3.5 CLIP from CheckpointLoader/CLIPLoader, greedy decode with
   an empty <think> prefill so it answers directly) splits the timestamped
   transcript into mood segments by meaning and tension.
4. Lines are parsed, ends normalised to a monotonic timeline ending exactly at
   the audio length, and captions are made generation-ready
   (instrumental-only suffix). Unparseable output falls back to one segment
   for the whole file.

Backtest note (measured on a 239 s Russian dialogue scene): Qwen3-ASR as a
chat model ignores instructions and emits its ASR format, so the planning is
done by the text LLM over the timestamped transcript instead.
"""
import logging
import re

import torch

import comfy.model_management as mm

SYSTEM = ("You are a film and game music supervisor scoring a dialogue scene that already has recorded "
          "voices. You read a timestamped transcript and plan instrumental backing music under the speech. "
          "In your thinking, first understand the scene from the text itself: its genre, setting and era, "
          "what each speaker wants, what is at stake, and how emotional tension rises, turns and releases. "
          "Rate every beat for intensity (1 calm to 5 climax) and name the kind of tension (dread, urgency, "
          "grief, wonder, intimacy, conflict, relief, irony). Then invent a score identity that belongs to "
          "THIS scene's world — instruments, materials, technologies and sounds the text implies — and only "
          "then choose segment boundaries and captions. Keep one home tempo for the whole scene: tension is "
          "played by density, articulation and texture at a constant pulse, not by jumping BPMs. Never fall "
          "back to a generic epic string score: low "
          "pulsing strings, a deep drone and driving ostinato are a last resort, allowed only when the "
          "scene's scale genuinely calls for them. Your final answer is segment lines only, in the exact "
          "format requested.")


def _asr_modules():
    try:
        from ..qwen3_asr.asr import transcribe
        from ..qwen3_asr.align import align, words
        return transcribe, align, words
    except ImportError:
        pass
    import folder_paths
    import importlib, sys
    for base in folder_paths.get_folder_paths("custom_nodes"):
        import os
        drama = os.path.join(base, "ComfyUI-Drama3-Studio")
        if os.path.isfile(os.path.join(drama, "qwen3_asr", "asr.py")):
            if drama not in sys.path:
                sys.path.insert(0, drama)
            asr_mod = importlib.import_module("qwen3_asr.asr")
            align_mod = importlib.import_module("qwen3_asr.align")
            return asr_mod.transcribe, align_mod.align, align_mod.words
    raise RuntimeError("No Qwen3-ASR engine found: the bundled qwen3_asr/ folder is "
                       "missing and ComfyUI-Drama3-Studio is not installed")


def asr_waveform(waveform):
    """ComfyUI AUDIO waveform [batch, channels, samples] -> qwen3_asr [channels, samples].

    The engine's transcribe/align take unbatched [channels, samples] audio (the
    transcribe node iterates over the batch). Passing the batched tensor keeps
    a channel axis through prepare_audio's mean(0), which surfaces as a 5D
    input to the audio tower's conv2d.
    """
    if waveform.dim() == 3:
        if waveform.shape[0] == 0:
            raise ValueError("empty audio batch")
        waveform = waveform[0]
    elif waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.dim() != 2 or waveform.shape[0] == 0 or waveform.shape[-1] == 0:
        raise ValueError(f"expected [channels, samples] audio, got shape {tuple(waveform.shape)}")
    return waveform


def sentence_spans(text, words, total):
    """[(start, end, sentence)] from aligned words [(word, start, end)]."""
    # A Latin terminator ends a sentence only before whitespace, so "3.5" stays whole.
    pattern = r".+?(?:[.!?…]+(?=\s|$)|[。！？]+|$)"
    sentences = [m.group(0).strip() for m in re.finditer(pattern, text, re.S) if m.group(0).strip()]
    return sentences


def timestamped_transcript(text, aligned, total, align_words):
    sentences = sentence_spans(text, aligned, total)
    counts = [len(align_words(sentence)) for sentence in sentences]
    if aligned:
        lines, index = [], 0
        for number, (sentence, n) in enumerate(zip(sentences, counts), start=1):
            if index + n > len(aligned):
                break
            lines.append(f"[#{number} {aligned[index][1]:.1f}-{aligned[index + n - 1][2]:.1f}] {sentence}")
            index += n
        return "\n".join(lines)
    # No aligner: estimate sentence starts by word proportion over the file.
    weights = counts if sum(counts) else [1] * len(sentences)
    total_weight = sum(weights) or 1
    lines, seen = [], 0
    for number, (sentence, weight) in enumerate(zip(sentences, weights), start=1):
        lines.append(f"[#{number} {total * seen / total_weight:.1f}-] {sentence}")
        seen += weight
    return "\n".join(lines)


_KEYSCALE_RE = re.compile(
    r"^(?:[A-G](?:#|b)?\s+)?(minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)"
    r"(?:\s+(?:harmonic|melodic))?$|^[A-G](?:#|b)?m$", re.I)


def _is_keyscale(text):
    return bool(_KEYSCALE_RE.match(text.strip()))


_KEYSCALE_PREFIX_RE = re.compile(
    r"^\s*([A-G](?:#|b)?\s+(?:minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)"
    r"(?:\s+(?:harmonic|melodic))?|[A-G](?:#|b)?m)\b", re.I)


def _smooth_bpm_sequence(bpms):
    """Confine LLM tempo jumps: one home tempo per scene. A neighbour may keep
    the previous bpm (within +/-10% drift is clamped), or snap to an exact
    metric relation (1/2, 2/3, 3/2, 2) when the LLM clearly aimed at it;
    arbitrary jumps (90 -> 128 -> 80) are pulled back to the +/-10% corridor
    around the previous segment. Result clamped to 40-180."""
    out = []
    for bpm in bpms:
        bpm = max(40, min(180, int(round(bpm))))
        if not out:
            out.append(bpm)
            continue
        prev = out[-1]
        snapped = None
        for ratio in (0.5, 2 / 3, 1.5, 2.0):
            target = prev * ratio
            if 40 <= target <= 180 and abs(bpm / prev - ratio) / ratio <= 0.03:
                snapped = int(round(target))
                break
        if snapped is not None:
            out.append(snapped)
        else:
            out.append(max(int(round(prev * 0.90)), min(int(round(prev * 1.10)), bpm)))
    return out


def parse_llm_segments(raw, total, boundaries=None):
    """Extract 'end;bpm;[keyscale;]caption' lines -> [(end, bpm, caption, keyscale)], normalised.
    The end field is either a sentence number 'S<n>' (mapped through `boundaries`, the
    sentence-end seconds — the LLM never has to copy or invent seconds) or legacy
    cumulative seconds. Lines missing the bpm field ('end;C minor dominant;caption')
    carry over the previous segment's bpm (96 for the first), matching the constant-tempo rule."""
    segments = []
    prev_bpm = 96
    for line in raw.splitlines():
        # Tolerate list markers, bold, <>, "30s" and "90.0 bpm".
        line = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)?", "", line).replace("**", "")
        if boundaries:
            parts = line.split(";")
            m_sent = re.match(r"\s*<?\[?\s*S\s*(\d+)\s*\]?>?\s*$", parts[0], re.I)
            if m_sent:
                idx = max(1, min(int(m_sent.group(1)), len(boundaries)))
                parts[0] = f"{boundaries[idx - 1]:.3f}"
                line = ";".join(parts)
        raw_parts = [p.strip() for p in line.split(";")]
        keyscale = ""
        if len(raw_parts) >= 4 and _is_keyscale(raw_parts[2].strip("<>")):
            end_text = raw_parts[0].replace("\u2013", "-").replace("\u2014", "-")
            if "-" in end_text:  # range-style "0.0-15.8" from LLMs: keep the end
                end_text = end_text.rsplit("-", 1)[1]
            m_end = re.search(r"\d+(?:\.\d+)?", end_text)
            m_bpm = re.search(r"\d+(?:\.\d+)?", raw_parts[1])
            if not m_end or not m_bpm:
                continue
            end, bpm = float(m_end.group(0)), round(float(m_bpm.group(0)))
            caption = ";".join(raw_parts[3:]).strip().strip("\"'")
            keyscale = raw_parts[2].strip("<>").strip("\"'")
        elif len(raw_parts) >= 3 and not re.search(r"\d", raw_parts[1]):
            m_key = _KEYSCALE_PREFIX_RE.match(raw_parts[1])
            if not m_key:
                continue
            end_text = raw_parts[0].replace("\u2013", "-").replace("\u2014", "-")
            if "-" in end_text:
                end_text = end_text.rsplit("-", 1)[1]
            m_end = re.search(r"\d+(?:\.\d+)?", end_text)
            if not m_end:
                continue
            end, bpm = float(m_end.group(0)), prev_bpm
            descriptor = raw_parts[1][m_key.end(1):].strip(" ;")
            caption = ";".join(([descriptor] if descriptor else []) + raw_parts[2:]).strip().strip("\"'")
            keyscale = m_key.group(1).strip()
        else:
            match = re.match(r"\s*<?(?:\d+(?:\.\d+)?\s*[-–—]\s*)?<?(\d+(?:\.\d+)?)\s*(?:s|sec)?>?\s*;\s*<?(\d+(?:\.\d+)?)\s*(?:bpm)?>?\s*;\s*(.+?)\s*$",
                             line, re.I)
            if not match:
                continue
            end, bpm, caption = float(match.group(1)), round(float(match.group(2))), match.group(3).strip().strip("\"'")
        if end <= 0 or not caption:
            continue
        caption = caption.rstrip(".")
        if "no vocals" not in caption.lower():
            caption += ", instrumental only, no vocals, no singing"
        segments.append((end, bpm, caption, keyscale))
        prev_bpm = bpm
    segments.sort(key=lambda s: s[0])
    if not segments:
        return []
    fixed, last = [], 0.0
    for end, bpm, caption, keyscale in segments:
        end = min(max(end, last + 1.0), total)
        if end <= last:
            continue
        fixed.append((end, bpm, caption, keyscale))
        last = end
    if fixed:
        fixed[-1] = (total, fixed[-1][1], fixed[-1][2], fixed[-1][3])
        smoothed = _smooth_bpm_sequence([s[1] for s in fixed])
        fixed = [(end, bpm, caption, keyscale)
                 for (end, _old, caption, keyscale), bpm in zip(fixed, smoothed)]
    return fixed


def _strip_thinking(text):
    """Drop a <think>...</think> reasoning block (standard Generate Text does the same split)."""
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text


def sentence_boundaries(transcript_ts, total):
    """Sentence end times parsed from the timestamped transcript ([start-end] lines)."""
    starts, ends = [], []
    for line in transcript_ts.splitlines():
        match = re.match(r"\[(?:#\d+\s+)?(\d+(?:\.\d+)?)-(\d*(?:\.\d+)?)\]", line.strip())
        if not match:
            continue
        starts.append(float(match.group(1)))
        ends.append(float(match.group(2)) if match.group(2) else None)
    bounds = [end if end is not None else (starts[i + 1] if i + 1 < len(starts) else total)
              for i, end in enumerate(ends)]
    if not bounds or bounds[-1] < total:
        bounds.append(total)
    return bounds


def snap_segments(segments, boundaries, total, max_shift=None):
    """Move interior segment ends to the nearest sentence boundary. LLM numbers
    drift arbitrarily (round or rescaled seconds), so by default snap always —
    the nearest real sentence end wins regardless of distance; pass max_shift
    to only accept snaps within that many seconds."""
    if not boundaries or len(segments) < 2:
        return segments
    snapped, last = [], 0.0
    for index, (end, bpm, caption, *extra) in enumerate(segments):
        if index < len(segments) - 1:
            candidates = [b for b in boundaries if last + 1.0 < b < total - 1.0]
            if candidates:
                best = min(candidates, key=lambda b: abs(b - end))
                if max_shift is None or abs(best - end) <= max_shift:
                    end = best
            # Leave at least 1 s for every segment still to come.
            remaining = len(segments) - 1 - index
            end = min(max(end, last + 1.0), total - remaining)
            snapped.append((end, bpm, caption, *extra))
            last = end
        else:
            snapped.append((end, bpm, caption, *extra))
    return snapped


def build_instruction(count_phrase, total, listen=False, context="", end_format="sentence"):
    """The planner user-prompt: analyse the scene (genre, stakes, tension per
    beat) in thinking first, derive the score palette from the scene's own
    world, then output only segment lines. Segment ends are addressed by
    sentence number (end_format="sentence", mapped to exact seconds by the
    parser) or by copied timestamps (end_format="seconds", for the external
    Generate Text path whose output feeds Accompaniment directly) — never by
    a stated total: a hardcoded total (the old snapshot's 239) forces the LLM
    to rescale boundaries to a foreign duration. Anti-generic rules are
    explicit: the previous wording's single strings/drone example and
    same-tempo / same-palette constraints made every plan converge to one
    template."""
    if end_format == "seconds":
        format_spec = "<end_timestamp>;<bpm>;<keyscale>;<English caption>"
        end_rules = (
            "The first field is the END timestamp of the last sentence in the segment, copied exactly from its "
            "[#n start-end] bracket (a segment ending at [#7 84.9-90.0] starts with 90.0); never invent, round or "
            "rescale seconds and never output a range. The last segment's first field is the end timestamp of the "
            "final transcript line, copied exactly. "
        )
    else:
        format_spec = "S<last_sentence_number>;<bpm>;<keyscale>;<English caption>"
        end_rules = (
            "The first field is S<number>, where <number> is the [#n] number of the LAST sentence in the segment "
            "(a segment ending at [#7 ...] starts with S7); do not output seconds at all. The last segment is "
            "S<the number printed on the final transcript line>. "
        )
    instr = (
        f"Split this dialogue scene {count_phrase} for instrumental backing music under recorded voices. "
        f"For each segment output one line exactly in this format: {format_spec}. "
        f"{end_rules}"
        "Do the analysis in your thinking, then output ONLY the segment lines. Keep the thinking COMPACT: a few short "
        "phrases per turning point, no sentence-by-sentence enumeration — long reasoning can exhaust the token budget "
        "before the segment lines are emitted, which loses the whole plan:\n"
        "1) READ THE SCENE. Read the whole transcript first. From vocabulary, places, objects, technology, actions "
        "and speech style infer: genre and setting/era; the conflict and stakes; each speaker's goal and emotional "
        "state; where the meaning turns (new danger, revelation, decision, reversal, relief, location or time shift). "
        "Rate each beat's tension 1-5 (1 ambient calm, 2 unease, 3 pressure, 4 crisis, 5 brief climax) and its kind — "
        "dread is not panic, grief is not urgency, wonder is not triumph; let harmony, timbre and register express the "
        "kind, let density and dynamics express the level. Concrete words in the dialogue (machines, weather, rooms, "
        "vehicles, tools, ceremonies) are musical material: they can become instruments, textures or pulse types.\n"
        "2) CHOOSE THIS SCENE'S SCORE. Pick a small, definite palette that belongs to the inferred world and era — "
        "e.g. dry analog electronics and spare piano for a spacecraft control room, close acoustic guitar and piano "
        "harmonics for a domestic interior, period folk instruments outdoors, muted brass and brushed percussion for "
        "a noir city night. These illustrate the method, not presets: derive the palette from THIS text. Add one "
        "recurring motif or pulse only if the scene supports it. Choose a home key and ONE home tempo for the whole "
        "scene from the genre and the opening speech pace; the tempo is a property of the scene, not of each segment's "
        "tension, and must stay playable under dialogue. TEMPO COHERENCE: use the same bpm in neighbouring segments — "
        "urgency at crisis comes from denser subdivision, sharper articulation and fuller texture at the SAME pulse, "
        "calm from sparser rhythm at the same pulse. Change the numeric bpm only at a major act turn, and then only "
        "to an exact metric relation of the previous bpm (half, double, 2:3 or 3:2) with the transition described in "
        "the caption (halftime feel, pulse doubling, a 3-against-2 shift); never arbitrary jumps like 90 -> 103 or "
        "128 -> 80, and never a tempo change at an ordinary segment boundary. Modulate key — preferably to the relative "
        "major/minor or the dominant — at hope or resolution turns. Neighbouring segments share the palette "
        "or motif so the score feels continuous, but at least two musical parameters (instrumentation, rhythm pattern, "
        "register, density, dynamics, harmony) must change at every boundary — otherwise merge the segments. Make "
        "transitions hearable (halftime feel, a pivot chord, the pulse stopping) instead of unexplained jumps.\n"
        "3) SEGMENTS. Boundaries go after sentences where goal, knowledge, danger or emotion actually shifts — "
        "unequal lengths, normally at least about 10 seconds each, never equal slices. Music sits UNDER speech: when "
        "sentences are dense and fast, keep the texture thin and low-density; when the text thins out or pauses, the "
        "music may open up. Do not cover emotional turns with unrelated grandeur.\n"
        "4) CAPTIONS. Each caption is 20-45 English words and must be concrete music, not emotion labels alone: name "
        "the instruments/texture, the rhythm (or 'no pulse, free time'), register and density, a dynamics word "
        "(soft/subdued/intense/loud), the specific emotional character, and how it connects to the previous segment "
        "(same motif/pulse/palette element, or a deliberate break). Include at least two details taken from this "
        "scene's world. Vary wording and musical means between segments; do not repeat a template.\n"
        "Anti-generic rules: do not use filler phrases such as 'low pulsing strings', 'deep drone', 'driving ostinato', "
        "'cinematic underscore', 'epic swell' or 'triumphant resolution' unless the scene evidence justifies that exact "
        "sound — replace them with the concrete instruments and pattern this scene needs. Sparse/quiet wording for low "
        "tension, sharp/full wording for high tension. Output ONLY the segment lines, nothing else."
    )
    if listen:
        instr += ("\nThe audio of the scene is attached. Listen to the voices and noises; where the sound "
                  "and the words disagree about tension, trust the sound.")
    if context.strip():
        instr += f"\nScene briefing: {context.strip()}"
    return instr


class AceFlashSegmentPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Text LLM (Qwen3.5-9B from CLIPLoader, type stable_diffusion works \\u2014 the weights are auto-detected). It reads the timestamped transcript and writes the mood segments."}),
                "asr_model": ("QWEN3_ASR_MODEL", {"tooltip": "Qwen3-ASR model from this pack's ACE Music Flash Qwen3-ASR Loader (e.g. qwen3_asr_1.7b_bf16.safetensors in models/asr; Drama3-Studio's loader works too). Transcribes the audio."}),
                "audio": ("AUDIO", {"tooltip": "Voice/premix track to analyse. The same audio you will feed the Accompaniment node."}),
                "context": ("STRING", {"default": "", "multiline": True,
                                       "tooltip": "Optional scene briefing for the planner: genre, setting, what should happen musically (e.g. 'spacecraft landing, radio dialogue, escalating crisis then relief'). Inserted into the planner prompt."}),
                "target_segments": ("INT", {"default": 0, "min": 0, "max": 12,
                                            "tooltip": "0 = auto: the LLM chooses the segment count from meaning/tension shifts in the dialogue (lengths will be unequal). 1-12 = ask for exactly that many."}),
            },
            "optional": {
                "aligner_model": ("QWEN3_ASR_MODEL", {"tooltip": "Optional Qwen3-ForcedAligner (same loader node, qwen3_forced_aligner_0.6b file). Without it, sentence times are estimated by word proportion."}),
                "max_new_tokens": ("INT", {"default": 4096, "min": 128, "max": 16384,
                                           "tooltip": "Planner generation budget (like Generate Text max_length). Raise it when thinking is on \\u2014 reasoning tokens share this budget."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                                 "tooltip": "Generation seed. With temperature 0 decoding is greedy/deterministic; higher temperature samples."}),
                "listen": ("BOOLEAN", {"default": False,
                                       "tooltip": "Also give the planner the audio itself. Needs an audio-capable model in clip (Gemma 4 E2B/E4B); leave off for Qwen3.5."}),
                "thinking": ("BOOLEAN", {"default": True,
                                         "tooltip": "Let the model reason before answering (standard Generate Text thinking mode; uses the model's own chat template). Slower and needs a larger max_new_tokens, but planning quality is much better. Off = empty-think direct answer."}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "Sampling temperature like Generate Text (top_k 64, top_p 0.95, min_p 0.05, repetition_penalty 1.05). 0 = greedy deterministic."}),
                "generate_segments": ("BOOLEAN", {"default": True,
                                                  "tooltip": "On: plan segments internally as before. Off: only transcribe + align and return the timestamped transcript (segments output empty) \\u2014 for driving a separate standard Generate Text node with its own system prompt."}),
            },
        }

    DESCRIPTION = "Plans Accompaniment segments with an LLM that understands the scene: Qwen3-ASR transcribes the voice, the forced aligner (optional) times every word, and a text LLM (Qwen3.5-9B CLIP) first analyses the transcript in thinking — genre/setting, stakes, tension intensity and kind per beat — then derives a score palette from the scene's own world and splits it into mood segments by meaning shifts, answering in the Accompaniment 'end;bpm;keyscale;caption' format. Output segments are normalised (monotonic ends, last end = audio length, instrumental/no-vocals suffix). Connect segments to the Accompaniment node and edit them freely."
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("segments", "transcript")
    OUTPUT_TOOLTIPS = ("Accompaniment segment lines: 'end_seconds;bpm;[keyscale;]caption' per line (sentence-number ends from the LLM are already mapped to exact seconds) \\u2014 wire straight into AceFlashAccompaniment's segments input (and edit by hand any time).",
                       "Timestamped transcript the segments were planned from, for review.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, asr_model, audio, context, target_segments,
            aligner_model=None, max_new_tokens=4096, seed=42, listen=False,
            thinking=True, temperature=0.7, generate_segments=True):
        transcribe, align, align_words = _asr_modules()
        waveform = asr_waveform(audio["waveform"])
        rate = audio["sample_rate"]
        total = waveform.shape[-1] / rate
        with torch.inference_mode():
            text, _lang = transcribe(asr_model, waveform, rate)
            aligned = []
            if aligner_model is not None:
                try:
                    aligned = align(aligner_model, waveform, rate, text)
                except Exception:
                    logging.warning("[ACE Segment Planner] aligner failed, estimating sentence times", exc_info=True)
                    aligned = []
        transcript_ts = timestamped_transcript(text, aligned, total, align_words)
        if not generate_segments:
            return ("", transcript_ts)

        if target_segments and target_segments > 0:
            count_phrase = f"into exactly {target_segments} consecutive mood segments"
        else:
            auto_max = max(2, min(12, int(total // 20) or 2))
            count_phrase = (
                "into consecutive mood segments \\u2014 choose the number yourself from the meaning shifts in the "
                f"dialogue (2 to {auto_max} segments for a scene this length): one segment per clear tension or "
                "topic change, each at least about 10 seconds long. Lengths must follow the meaning and will "
                "typically be unequal; do NOT divide the scene into equal parts"
            )
        instr = build_instruction(count_phrase, total, listen=listen, context=context)
        # Standard Generate Text pathway: the model's own chat template with our
        # system prompt (thinking on/off per field), audio attached only in listen mode.
        tokens = clip.tokenize(f"{instr}\n\n{transcript_ts}", system_prompt=SYSTEM, thinking=thinking,
                               min_length=1, skip_template=False, audio=audio if listen else None)
        # Thinking shares the token budget with the answer: a small budget ends
        # generation mid-reasoning and the parser finds nothing (silent 1-segment fallback).
        budget = max(int(max_new_tokens), 8192) if thinking else int(max_new_tokens)
        with torch.inference_mode():
            mm.load_models_gpu([clip.patcher], force_full_load=True)
            raw_ids = clip.generate(tokens, do_sample=temperature > 0, max_length=budget,
                                    temperature=max(float(temperature), 0.01), top_k=64, top_p=0.95,
                                    min_p=0.05, repetition_penalty=1.05, seed=seed)
        raw_full = clip.decode(raw_ids)
        truncated_thinking = thinking and "</think>" not in raw_full
        raw = "" if truncated_thinking else _strip_thinking(raw_full)
        boundaries = sentence_boundaries(transcript_ts, total)
        segments = parse_llm_segments(raw, total, boundaries)
        parsed_count = len(segments)
        if segments:
            segments = snap_segments(segments, boundaries, total)
        print(f"[ACE Segment Planner] generated {len(raw_ids)} tokens (thinking={thinking}, budget={budget}), "
              f"parsed {parsed_count} segment(s)")
        if not segments:
            hint = "\nOutput looks truncated inside thinking - raise max_new_tokens." if truncated_thinking else ""
            logging.warning("[ACE Segment Planner] no usable segment lines, using one segment.%s LLM output:\n%s", hint, raw_full)
            caption = context.strip() or "Cinematic instrumental backing music, no vocals, no singing"
            if "no vocals" not in caption.lower():
                caption += ", instrumental only, no vocals, no singing"
            segments = [(total, 100, caption, "")]
        lines = [f"{end:.1f};{bpm};{keyscale};{caption}" if keyscale else f"{end:.1f};{bpm};{caption}"
                 for end, bpm, caption, keyscale in segments]
        return ("\n".join(lines), transcript_ts)
