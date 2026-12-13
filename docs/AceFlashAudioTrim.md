# ACE Music Flash Trim Reference Audio

![AceFlashAudioTrim](../assets/AceFlashAudioTrim.png)

Cleans a reference recording before SheetSage2 transcription. Leading/hailing
silence otherwise becomes empty bars and a shifted first downbeat in the score,
which every downstream node then has to repair.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `audio` | AUDIO | Reference or hum recording |
| `mode` | combo | `range` (explicit seconds), `silence_head`, `silence_tail`, `silence_both` (above threshold, ± pad) |
| `start_seconds` / `end_seconds` | FLOAT | Range mode; `end_seconds = 0` means to the end |
| `threshold_db` | FLOAT | Silence modes; default −40 dB |
| `pad_seconds` | FLOAT | Audio kept around the loud part in silence modes |
| `normalize_peak` | BOOLEAN | Scale the result to 0.99 peak if it clips |

## Outputs

- `audio` — trimmed AUDIO (same sample rate/channels)
- `seconds` — trimmed length

Chain it before SheetSage2 in hum and cover workflows.
