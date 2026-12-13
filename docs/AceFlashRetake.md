# ACE Music Flash Retake

![AceFlashRetake](../assets/AceFlashRetake.png)

Keeps the first `keep_seconds` of a generated song (token-exact) and writes
the rest again with a new seed. This is the classic "great intro, wrong
ending" fix. It is a compatibility alias of
[Edit Tokens](AceFlashTokenEdit.md) in to-the-end mode — existing workflows
keep working unchanged.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder |
| `source` | CONDITIONING | Song to retake (from Generate Music) |
| `caption` / `lyrics` | STRING | Same as the source generation |
| `duration` | FLOAT | Target total length |
| `original_seed` | INT | Seed the source was generated with — do not change between original and retake runs |
| `retake_seed` | INT | Seed for the new ending (change only this to try endings) |
| `keep_seconds` | FLOAT | Seconds preserved from the source |
| `use_abc` | BOOLEAN | Whether the source used a score |
| `plan` / `abc` (optional) | STRING | Source plan/score for token identity |
| `loop_depth` (optional) | INT | Must match the source generation |

## Outputs

- `conditioning` — retaken conditioning
- `seconds` — resulting length (wire to Empty Latent Audio)

Used in `retake.json`, which renders and saves both the original and the
retake for comparison.
