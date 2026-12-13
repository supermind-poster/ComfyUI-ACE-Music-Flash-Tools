# ACE Music Flash Continue Hum

![AceFlashHumContinue](../assets/AceFlashHumContinue.png)

Continues an open ABC score — typically a SheetSage2 transcription of a hum —
into a complete score, with a plan whose tempo/key/metre are locked to the hum.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder |
| `hum_abc` | STRING | Open score: needs a `K:` line and at least one complete bar |
| `caption` / `lyrics` | STRING | The full song you want around the hum |
| `duration` | FLOAT | Target song length in seconds |
| `seed` | INT | Plan + continuation seed |
| `plan` (optional) | STRING | Supplied plan; empty = generate one, then lock metas from the hum |
| `loop_depth` (optional) | INT | LM loop passes |
| `max_abc_tokens` (optional) | INT | Score continuation budget for the whole song |
| `trim_silence_bars` (optional) | BOOLEAN | Drop trailing rest-only bars (silence after the hum) before continuing |

## Outputs

- `abc` — completed score (your head + LM continuation, trimmed to a bar line)
- `plan` — plan body for Generate Music

The continuation is a fresh LM completion conditioned on your opening bars —
it keeps pitch/rhythm from the hum but does not guarantee where phrases land
afterwards. Edit the returned score and feed it back for tighter control.
Used in `hum_to_song.json`.
