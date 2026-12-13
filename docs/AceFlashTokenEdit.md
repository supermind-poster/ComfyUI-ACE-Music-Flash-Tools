# ACE Music Flash Edit Tokens (Retake/Section)

![AceFlashTokenEdit](../assets/AceFlashTokenEdit.png)

Edits a generated song at the **music-token** level (25 tokens = 1 second).
Everything before `start_seconds` is forced token-by-token from the source
conditioning; the LM then continues from that exact prefix with a new seed.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder |
| `source` | CONDITIONING | The generated song to edit |
| `caption` / `lyrics` | STRING | Must match the source generation (plus your intended changes) |
| `duration` | FLOAT | Target total length |
| `original_seed` | INT | Seed the source was generated with |
| `edit_seed` | INT | Seed for the new material |
| `start_seconds` | FLOAT | Keep source tokens before this point, exactly |
| `end_seconds` | FLOAT | Replace up to this point, then splice the original suffix back. `<= start` (or 0) = replace to the end (retake) |
| `use_abc` | BOOLEAN | Whether the source song used a score |
| `plan` / `abc` (optional) | STRING | The source's plan/score — strongly recommended for token identity |
| `loop_depth` (optional) | INT | Must match the source generation |
| `music_*` (optional, advanced) | | Music sampling overrides (temperature/top_k/top_p/repetition penalty/window) |

## Outputs

- `conditioning` — edited conditioning (rebuilt prompt/lyrics embeddings + edited codes)
- `seconds` — resulting length; wire it to Empty Latent Audio

Notes: the kept part is token-identical but the DiT re-renders the whole song,
so it should sound the same with slight breathing. Section joins are hard
token cuts — choose boundaries at section changes. Used in
`section_replace.json`; the older [Retake](AceFlashRetake.md) node is the
to-the-end special case.
