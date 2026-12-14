# ACE Music Flash Align Transcript

![AceFlashAlign](../assets/AceFlashAlign.png)

Times a transcript against its audio with Qwen3-ForcedAligner and returns a
timestamped transcript (`[start-end] sentence` lines) — the timing backbone
for segment planning: feed it (with an instruction) into a Generate Text
node that writes Accompaniment segments, as in `accompaniment.json`.

Uses the same forced-alignment engine as the Segment Planner
(`AceFlashSegmentPlanner` in transcript-only mode does the same job inline);
this node exists so the example workflow needs no planner node at all.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `audio` | AUDIO | Audio the text belongs to (same clip the transcript was made from) |
| `text` | STRING | Plain transcript (e.g. from [Qwen3-ASR Transcribe](AceFlashQwen3ASRTranscribe.md)) |
| `aligner_model` | QWEN3_ASR_MODEL | Forced aligner from [Qwen3-ASR Loader](AceFlashQwen3ASRLoader.md) (`qwen3_forced_aligner_0.6b...` in `models/asr`) |

## Outputs

- `transcript` — timestamped transcript, one `[start-end] sentence` line per sentence (on aligner failure, sentence starts fall back to word-proportion estimates)
