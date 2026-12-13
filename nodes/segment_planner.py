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
import re

import torch

import comfy.model_management as mm

SYSTEM = ("You are a film music supervisor. You answer with segment lists only, "
          "in the exact format requested.")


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
    sentences = [m.group(0).strip() for m in re.finditer(r"[^.!?…]+[.!?…]+|[^.!?…]+$", text) if m.group(0).strip()]
    return sentences


def timestamped_transcript(text, aligned, total, align_words):
    sentences = sentence_spans(text, aligned, total)
    counts = [len(align_words(sentence)) for sentence in sentences]
    if aligned:
        lines, index = [], 0
        for sentence, n in zip(sentences, counts):
            if index + n > len(aligned):
                break
            lines.append(f"[{aligned[index][1]:.1f}-{aligned[index + n - 1][2]:.1f}] {sentence}")
            index += n
        return "\n".join(lines)
    # No aligner: estimate sentence starts by word proportion over the file.
    weights = counts if sum(counts) else [1] * len(sentences)
    total_weight = sum(weights) or 1
    lines, seen = [], 0
    for sentence, weight in zip(sentences, weights):
        lines.append(f"[{total * seen / total_weight:.1f}-] {sentence}")
        seen += weight
    return "\n".join(lines)


def parse_llm_segments(raw, total):
    """Extract 'end;bpm;caption' lines, normalise ends, or return []."""
    segments = []
    for line in raw.splitlines():
        match = re.match(r"\s*(\d+(?:\.\d+)?)\s*;\s*(\d+)\s*;\s*(.+?)\s*$", line)
        if not match:
            continue
        end, bpm, caption = float(match.group(1)), int(match.group(2)), match.group(3).strip().strip("\"'")
        if end <= 0 or not caption:
            continue
        caption = caption.rstrip(".")
        if "no vocals" not in caption.lower():
            caption += ", instrumental only, no vocals, no singing"
        segments.append((end, bpm, caption))
    segments.sort(key=lambda s: s[0])
    if not segments:
        return []
    fixed, last = [], 0.0
    for end, bpm, caption in segments:
        end = min(max(end, last + 1.0), total)
        if end <= last:
            continue
        fixed.append((end, bpm, caption))
        last = end
    if fixed and fixed[-1][0] < total - 1.0:
        fixed[-1] = (total, fixed[-1][1], fixed[-1][2])
    elif fixed:
        fixed[-1] = (total, fixed[-1][1], fixed[-1][2])
    return fixed


def sentence_boundaries(transcript_ts, total):
    """Sentence end times parsed from the timestamped transcript ([start-end] lines)."""
    starts, ends = [], []
    for line in transcript_ts.splitlines():
        match = re.match(r"\[(\d+(?:\.\d+)?)-(\d*(?:\.\d+)?)\]", line.strip())
        if not match:
            continue
        starts.append(float(match.group(1)))
        ends.append(float(match.group(2)) if match.group(2) else None)
    bounds = [end if end is not None else (starts[i + 1] if i + 1 < len(starts) else total)
              for i, end in enumerate(ends)]
    if not bounds or bounds[-1] < total:
        bounds.append(total)
    return bounds


def snap_segments(segments, boundaries, total):
    """Move interior segment ends to the nearest sentence boundary (meaning shifts, not round numbers)."""
    if not boundaries or len(segments) < 2:
        return segments
    snapped, last = [], 0.0
    for index, (end, bpm, caption) in enumerate(segments):
        if index < len(segments) - 1:
            candidates = [b for b in boundaries if last + 1.0 < b < total - 1.0]
            if candidates:
                end = min(candidates, key=lambda b: abs(b - end))
            end = min(max(end, last + 1.0), total - 1.0) if total > 2.0 else end
            snapped.append((end, bpm, caption))
            last = end
        else:
            snapped.append((end, bpm, caption))
    return snapped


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
                "max_new_tokens": ("INT", {"default": 1024, "min": 128, "max": 4096,
                                           "tooltip": "Planner generation budget. The empty-think prefill makes it answer directly; 1024 is plenty for segment lists."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff,
                                 "tooltip": "Generation seed (greedy decoding is deterministic; kept for workflow reproducibility)."}),
            },
        }

    DESCRIPTION = "Plans Accompaniment segments with an LLM that understands the scene: Qwen3-ASR transcribes the voice, the forced aligner (optional) times every word, and a text LLM (Qwen3.5-9B CLIP) splits the timestamped transcript into mood segments by meaning and tension, answering directly in the Accompaniment 'end;bpm;caption' format. Output segments are normalised (monotonic ends, last end = audio length, instrumental/no-vocals suffix). Connect segments to the Accompaniment node and edit them freely."
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("segments", "transcript")
    OUTPUT_TOOLTIPS = ("Accompaniment segment lines: 'end_seconds;bpm;caption' per line \\u2014 wire straight into AceFlashAccompaniment's segments input (and edit by hand any time).",
                       "Timestamped transcript the segments were planned from, for review.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, asr_model, audio, context, target_segments,
            aligner_model=None, max_new_tokens=1024, seed=42):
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
                    aligned = []
        transcript_ts = timestamped_transcript(text, aligned, total, align_words)

        if target_segments and target_segments > 0:
            count_phrase = f"into exactly {target_segments} consecutive mood segments"
        else:
            auto_max = max(2, min(8, int(total // 20) or 2))
            count_phrase = (
                "into consecutive mood segments \\u2014 choose the number yourself from the meaning shifts in the "
                f"dialogue (2 to {auto_max} segments for a scene this length): one segment per clear tension or "
                "topic change, each at least about 10 seconds long. Lengths must follow the meaning and will "
                "typically be unequal; do NOT divide the scene into equal parts"
            )
        instr = (
            f"Split this dialogue scene {count_phrase} for film backing music. "
            "For each segment output one line exactly in this format: <end_seconds>;<bpm>;<short English mood caption "
            "for instrumental backing music, no vocals>. Ends are cumulative seconds from the start; the last end must be "
            f"{total:.0f}. Base the segments on the meaning and tension of the dialogue, and place boundaries at "
            "the sentence timestamps where the meaning shifts. Output ONLY the segment lines, nothing else."
        )
        if context.strip():
            instr += f"\nScene briefing: {context.strip()}"
        prompt = ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
                  f"<|im_start|>user\n{instr}\n\n{transcript_ts}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        tokens = clip.tokenize(prompt)
        with torch.inference_mode():
            mm.load_models_gpu([clip.patcher], force_full_load=True)
            raw_ids = clip.generate(tokens, do_sample=False, max_length=max_new_tokens, seed=seed)
        raw = clip.decode(raw_ids)
        segments = parse_llm_segments(raw, total)
        if segments:
            segments = snap_segments(segments, sentence_boundaries(transcript_ts, total), total)
        if not segments:
            caption = context.strip() or "Cinematic instrumental backing music, no vocals, no singing"
            if "no vocals" not in caption.lower():
                caption += ", instrumental only, no vocals, no singing"
            segments = [(total, 100, caption)]
        lines = [f"{end:.1f};{bpm};{caption}" for end, bpm, caption in segments]
        return ("\n".join(lines), transcript_ts)
