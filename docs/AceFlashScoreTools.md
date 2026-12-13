# ACE Music Flash Score Tools

![AceFlashScoreTools](../assets/AceFlashScoreTools.png)

Pure ABC score surgery — this is where you decide how strictly a cover follows
its reference. No model is involved; the transformation is deterministic text
processing.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `abc` | STRING | Score from SheetSage2, Generate ABC, or pasted by hand |
| `mode` | combo | See below |
| `bars` | INT | `first_bars` mode: number of bars to keep (per voice) |
| `tempo_factor` | FLOAT | `tempo_scale` mode: multiply the Q: tempo (also changes the estimate) |

## Modes

- `passthrough` — cleaned copy (code fences / `<abc>` tags removed)
- `melody_only` — keep the **lead voice only** (whichever of Vocal/Ins actually
  carries the notes — a hum is Vocal, a cowbell line is Ins), chords removed.
  This is the loosest faithful option: accompaniment and harmony are free.
- `vocal_only` — keep the Vocal voice only, chords kept
- `strip_chords` — remove `"..."` chord annotations, keep both voices
- `trim_trailing_silence` — drop trailing rest-only bars, same count from every
  voice so the score stays aligned (removes the empty bars a hum's silent tail
  produces)
- `first_bars` — keep the first N bars of every voice (short excerpts, quick tests)
- `tempo_scale` — multiply the tempo by `tempo_factor`

## Outputs

- `abc` — transformed score
- `bars` — bar count of the (first) voice
- `seconds` — estimated duration from bars × metre at the score tempo

Voice definition lines (`V: Vocal clef=... name="..."`) are preserved intact;
chord stripping only touches music lines.
