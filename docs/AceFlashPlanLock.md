# ACE Music Flash Plan Lock

![AceFlashPlanLock](../assets/AceFlashPlanLock.png)

Builds the LM plan (tempo, keyscale, timesignature, duration, language, caption)
that every later stage follows — and hard-locks the lines you care about.
Words in the caption only *hint* at tempo/key; the plan lines are what the
score and music stages actually obey, so locking them is the precision lever
for covers and remixes.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder |
| `caption` / `lyrics` | STRING | Song description and sung text |
| `duration` | FLOAT | Target length in seconds (written into the plan when `lock_duration` is on) |
| `seed` | INT | Plan generation seed |
| `plan` (optional) | STRING | Supplied plan to start from; empty = generate one |
| `abc` (optional) | STRING | Reference score whose tempo/key/metre can fill unset locks |
| `bpm` | FLOAT | Explicit tempo lock; 0 = unset |
| `keyscale` | STRING | Explicit key, e.g. `B♭ minor`, `F# major`; empty = unset |
| `timesignature` | INT | Beats per bar lock; 0 = unset |
| `use_score_metas` | BOOLEAN | Fill unset locks from `abc` (default on) |
| `lock_duration` | BOOLEAN | Write `duration` into the plan (default on) |
| `loop_depth` | INT | LM loop passes; must match the Generate node for token-identical plans |

Precedence: explicit widgets > score metas > generated plan.
Connect the output to the `plan` input of Continue Hum / Cover Prep /
Generate Music (supplied-plan mode), or use it standalone.
