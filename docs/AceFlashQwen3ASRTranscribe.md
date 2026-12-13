# ACE Music Flash Qwen3-ASR Transcribe

![AceFlashQwen3ASRTranscribe](../assets/AceFlashQwen3ASRTranscribe.png)

Speech-to-text with Qwen3-ASR via this pack's bundled `qwen3_asr/` engine:
30 languages and 22 Chinese dialects, singing included. Audio over
20 minutes is cut at quiet points and transcribed in pieces. Batched
audio is transcribed per item and joined with newlines.

For mood segmentation of a scoring scene use
[Segment Planner](AceFlashSegmentPlanner.md) instead — it transcribes,
word-aligns and writes Accompaniment segments in one node.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `model` | QWEN3_ASR_MODEL | From [Qwen3-ASR Loader](AceFlashQwen3ASRLoader.md) (forced-aligner files are rejected here) |
| `audio` | AUDIO | Audio to transcribe |
| `language` | COMBO | `auto` detects; naming a language skips detection |
| `context` | STRING | Optional recognition context: names, terms, topic |
| `max_new_tokens` | INT | Generation budget per 20-minute piece (default 4096) |

## Outputs

- `text` — transcribed text
- `language` — detected/named language
