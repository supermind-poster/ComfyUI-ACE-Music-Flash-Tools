# ACE Music Flash Mix Two Audios

![AceFlashAudioMix](../assets/AceFlashAudioMix.png)

Mixes two finished audio files directly — no model, no generation. This is
the classic mashup/DJ tool: play both, or transition from one to the other.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `audio_a` / `audio_b` | AUDIO | Loaded files (Load Audio). Sample rates are aligned to A's; mono is duplicated to stereo, wider inputs are channel-cropped |
| `mode` | combo | `mix`, `crossfade_a_to_b`, `crossfade_b_to_a` |
| `gain_a_db` / `gain_b_db` | FLOAT | Per-input gain in decibels (−60…+24) |
| `normalize` | BOOLEAN | Scale down to 0.99 peak if the mix clips |

## Modes

- `mix` — both files summed from time zero; output length = longer input
- `crossfade_a_to_b` — equal-power fade from A to B across the overlap; a longer tail continues alone
- `crossfade_b_to_a` — reverse direction

## Outputs

- `audio` — mixed AUDIO
- `seconds` — output length

Used in `two_audio_mix.json`. For a classic vocals-vs-instrumental mashup,
render stems elsewhere and mix them here with gains.
