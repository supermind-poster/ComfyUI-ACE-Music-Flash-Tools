# ACE Music Flash Mashup Conditioning

![AceFlashMashup](../assets/AceFlashMashup.png)

Fuses two songs at the conditioning level. Important background: the music
tokens fix melody, rhythm and arrangement, so prompt blending alone barely
changes the render (measured: token-identical render is ~0.015 latent-distance
from the codes' song vs ~0.33 between different songs). The modes below are
ordered from "which song plays" to "both songs take turns".

## Inputs

| Input | Type | Notes |
|---|---|---|
| `first` / `second` | CONDITIONING | The two songs' conditionings |
| `mode` | combo | See modes below |
| `weight` | FLOAT | Blend weight (0 = first, 1 = second) or splice cut fraction |
| `section_seconds` | FLOAT | `alternate_sections`: block length in seconds |
| `prompt_source` | combo | Splice/alternate only: `first`, `second`, or `blend` (by `weight`) prompt+lyrics conditioning |

## Modes

- `codes_from_first` — first song's tokens with second song's prompt/lyrics
- `codes_from_second` — second song's tokens with first song's prompt/lyrics
- `blend_prompts` — interpolated prompt+lyrics (truncated to the shorter), first song's tokens
- `splice_at_fraction` — tokens of the first song up to `weight` of the overlap, then the second song's; result length = second song's length
- `alternate_sections` — blocks of `section_seconds` alternate first/second over the common length

## Outputs

- `conditioning` — hybrid conditioning for one KSampler + Empty Latent (take `seconds` from here)
- `seconds` — length of the resulting token stream

For timbre-level morphing use [Mashup Latents](AceFlashLatentMashup.md);
for finished files use [Mix Two Audios](AceFlashAudioMix.md).
Used in `mashup.json` (default: splice at 0.5 with blended prompts).
