# ACE Music Flash Qwen3-ASR Loader

![AceFlashQwen3ASRLoader](../assets/AceFlashQwen3ASRLoader.png)

Loads converted Qwen3-ASR / Qwen3-ForcedAligner safetensors from
`models/asr` using the engine bundled in this pack (`qwen3_asr/` folder —
same implementation as ComfyUI-Drama3-Studio's copy, same files and same
`QWEN3_ASR_MODEL` output type, so models/loaders are interchangeable
between the packs).

## Inputs

| Input | Type | Notes |
|---|---|---|
| `model_name` | COMBO | File in `models/asr`: `qwen3_asr_1.7b_bf16.safetensors` (transcription) or `qwen3_forced_aligner_0.6b_bf16.safetensors` (word timestamps, Segment Planner only) |

## Outputs

- `model` — loaded ASR/aligner, for [Segment Planner](AceFlashSegmentPlanner.md) (`asr_model`/`aligner_model`) or [Qwen3-ASR Transcribe](AceFlashQwen3ASRTranscribe.md)
