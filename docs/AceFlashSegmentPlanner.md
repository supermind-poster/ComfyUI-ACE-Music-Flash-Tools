# ACE Music Flash Segment Planner (LLM mood segmentation)

![AceFlashSegmentPlanner](../assets/AceFlashSegmentPlanner.png)

Writes the Accompaniment node's segment list for you: it transcribes the
voice with Qwen3-ASR, times every word with the forced aligner (optional),
and a text LLM reads the timestamped transcript and splits it into mood
segments by meaning and tension, answering directly in the
`end_seconds;bpm;keyscale;caption` format. The planner first analyses the
scene in thinking — genre/setting/era, stakes, and per-beat tension
intensity *and kind* (dread vs panic vs grief vs wonder…) — then derives
the score palette from that scene's own world (its objects, technology,
places and actions), so different scenes get different instrumentation
instead of one generic string score. Continuity comes from a shared
palette/motif, but every boundary must change at least two musical
parameters (instrumentation, rhythm, register, density, dynamics,
harmony), and filler phrases ("low pulsing strings", "deep drone",
"driving ostinato", "triumphant resolution"…) are banned unless the text
justifies that exact sound. Tempo is one home pulse for the whole scene:
neighbouring segments keep the same BPM (tension is played by density and
articulation, not by jumping numbers); a numeric change is allowed only
at major act turns and only as an exact metric relation (half, double,
2:3, 3:2). The parser additionally confines LLM tempo jumps to a ±10%
corridor around the previous segment (exact metric snaps pass through),
so a stray 90 → 128 → 80 plan comes out smoothed instead of jumpy.

Backtest finding (measured on a 239 s Russian dialogue scene): Qwen3-ASR as a
chat model ignores instructions and emits its ASR format, so planning is done
by a separate text LLM (Qwen3.5-9B CLIP — load it with CLIPLoader, any type;
the weights are auto-detected) over the timestamped transcript, with an
standard Generate Text pathway: the prompt goes through the model's own chat
template with our system prompt (`clip.tokenize(..., system_prompt=..., thinking=...)`),
sampled like core's Generate Text (temperature/top_k/top_p/min_p defaults).
`thinking` defaults on: the scene analysis (genre, stakes, tension arc,
palette derivation) happens in the thinking channel and only the segment
lines are the final answer — with a direct answer the model pattern-matches
to a generic template within a few tokens. Off closes thinking immediately
(fast, generic); on needs a larger `max_new_tokens` (reasoning shares the
budget; the node already floors it at 4096 when thinking). Segment ends are normalised
(monotonic, last end = audio length, snapped to sentence boundaries) and
captions get an "instrumental only, no vocals, no singing" suffix if missing.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | Text LLM for planning (Qwen3.5-9B recommended; 32B-class models excluded by design choice) |
| `asr_model` | QWEN3_ASR_MODEL | This pack's [Qwen3-ASR Loader](AceFlashQwen3ASRLoader.md) output (e.g. `qwen3_asr_1.7b_bf16.safetensors`; Drama3-Studio's loader works too) |
| `audio` | AUDIO | Voice/premix track to analyse |
| `context` | STRING | Scene briefing inserted into the planner prompt (genre, setting, musical direction) |
| `target_segments` | INT | `0` (default) = auto: LLM picks the count from meaning/tension shifts (unequal lengths expected); `1`–`12` asks for exactly that many. Interior ends are snapped to the nearest sentence boundary from the transcript |
| `aligner_model` (optional) | QWEN3_ASR_MODEL | Forced aligner (`qwen3_forced_aligner_0.6b...`) for exact word times; without it sentence times are estimated by word proportion |
| `max_new_tokens` (optional) | INT | Planner generation budget (default 4096; thinking shares it) |
| `seed` (optional) | INT | Generation seed |
| `listen` (optional) | BOOLEAN | Attach the audio itself for audio-capable models (Gemma 4); trust sound over words on tension |
| `thinking` (optional) | BOOLEAN | Let the model reason before answering (Generate Text thinking mode); slower, better plans, needs bigger budget |
| `temperature` (optional) | FLOAT | Sampling temperature (0.7 default, 0 = greedy) |
| `generate_segments` (optional) | BOOLEAN | `False` = transcript-only mode: skip internal generation, return empty `segments` + timestamped `transcript` for an external standard Generate Text node (the example workflow uses Transcribe + Align nodes instead, but this mode does the same job in one node) |

Uses the Qwen3-ASR engine bundled in this pack (`qwen3_asr/` folder); if that folder is removed it falls back to ComfyUI-Drama3-Studio's copy. Model files live in `models/asr`.

## Outputs

- `segments` — Accompaniment-format lines (`end;bpm;[keyscale;]caption`; keyscale included when the LLM modulates tonality at a turn), wire straight into [Accompaniment](AceFlashAccompaniment.md) and edit freely
- `transcript` — timestamped transcript the plan was based on, for review

If the LLM output cannot be parsed into segments, the node falls back to a
single whole-file segment (caption from `context` or a generic epic line) so
the graph never breaks. Used in `accompaniment.json` (experimental).
