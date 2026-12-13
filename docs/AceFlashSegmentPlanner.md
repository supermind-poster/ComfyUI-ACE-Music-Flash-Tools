# ACE Music Flash Segment Planner (LLM mood segmentation)

![AceFlashSegmentPlanner](../assets/AceFlashSegmentPlanner.png)

Writes the Accompaniment node's segment list for you: it transcribes the
voice with Qwen3-ASR, times every word with the forced aligner (optional),
and a text LLM reads the timestamped transcript and splits it into mood
segments by meaning and tension, answering directly in the
`end_seconds;bpm;caption` format.

Backtest finding (measured on a 239 s Russian dialogue scene): Qwen3-ASR as a
chat model ignores instructions and emits its ASR format, so planning is done
by a separate text LLM (Qwen3.5-9B CLIP — load it with CLIPLoader, any type;
the weights are auto-detected) over the timestamped transcript, with an
empty `<think>` prefill so it answers directly. Segment ends are normalised
(monotonic, last end = audio length) and captions get an
"instrumental only, no vocals, no singing" suffix if missing.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | Text LLM for planning (Qwen3.5-9B recommended; 32B-class models excluded by design choice) |
| `asr_model` | QWEN3_ASR_MODEL | This pack's [Qwen3-ASR Loader](AceFlashQwen3ASRLoader.md) output (e.g. `qwen3_asr_1.7b_bf16.safetensors`; Drama3-Studio's loader works too) |
| `audio` | AUDIO | Voice/premix track to analyse |
| `context` | STRING | Scene briefing inserted into the planner prompt (genre, setting, musical direction) |
| `target_segments` | INT | `0` (default) = auto: LLM picks the count from meaning/tension shifts (unequal lengths expected); `1`–`12` asks for exactly that many. Interior ends are snapped to the nearest sentence boundary from the transcript |
| `aligner_model` (optional) | QWEN3_ASR_MODEL | Forced aligner (`qwen3_forced_aligner_0.6b...`) for exact word times; without it sentence times are estimated by word proportion |
| `max_new_tokens` (optional) | INT | Planner generation budget (default 1024) |
| `seed` (optional) | INT | Generation seed (greedy decode) |

Uses the Qwen3-ASR engine bundled in this pack (`qwen3_asr/` folder); if that folder is removed it falls back to ComfyUI-Drama3-Studio's copy. Model files live in `models/asr`.

## Outputs

- `segments` — Accompaniment-format lines (`end;bpm;caption`), wire straight into [Accompaniment](AceFlashAccompaniment.md) and edit freely
- `transcript` — timestamped transcript the plan was based on, for review

If the LLM output cannot be parsed into segments, the node falls back to a
single whole-file segment (caption from `context` or a generic epic line) so
the graph never breaks. Used in `accompaniment.json` (experimental).
