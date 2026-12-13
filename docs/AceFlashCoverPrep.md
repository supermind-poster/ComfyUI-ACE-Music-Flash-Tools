# ACE Music Flash Cover Prep

![AceFlashCoverPrep](../assets/AceFlashCoverPrep.png)

Prepares a cover: cleans the reference score and builds a plan for the NEW
song whose tempo, key and metre are taken from the reference score (unless you
unlock them). Feed `abc` + `plan` into the Generate Music node in
supplied-plan mode.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder |
| `abc` | STRING | Reference score (SheetSage2 output or hand-written) |
| `caption` / `lyrics` | STRING | The NEW song's description and words |
| `duration` | FLOAT | Target length; ignored when `auto_duration` finds a score length |
| `seed` | INT | Plan seed |
| `plan` (optional) | STRING | Supplied plan instead of generating one |
| `loop_depth` (optional) | INT | Must match the Generate node |
| `lock_metas` (optional) | BOOLEAN | Overwrite tempo/key/metre in the plan from the score (default on) |
| `auto_duration` (optional) | BOOLEAN | Take duration from score bars × metre at its tempo |

## Outputs

- `abc` — cleaned score, ready for Generate Music
- `plan` — plan body (no `<think>` tags)
- `seconds` — estimated score length (the value `auto_duration` uses)

For looser, approximate covers, turn `lock_metas` off and/or run the score
through Score Tools `melody_only` first.
