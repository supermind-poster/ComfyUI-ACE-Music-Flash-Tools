# ACE Music Flash Accompaniment (chunked backing)

![AceFlashAccompaniment](../assets/AceFlashAccompaniment.png)

Scores an existing voice/premix track with generated instrumental backing,
chunk by chunk. Your voice audio is kept untouched; for each segment the LM
writes instrumental music tokens from that segment's mood caption, the DiT
renders them, and the pieces are laid on the voice timeline with equal-power
crossfades and duck-mixed underneath (see [Duck Mix](AceFlashDuckMix.md)).

Alignment is **chunk-level** (duration, tempo and mood per chunk), not
word-level: the model has no audio input channel (the VAE is decode-only),
so it cannot follow exact syllable timing. Measured on a sung reference,
onset alignment to the original was weak (correlation ≈0.1 at best lag) —
use this for narration/film scoring where mood arc and duration matter,
not for sample-accurate lip-sync to singing.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` / `model` / `vae` | CLIP / MODEL / VAE | From the same Flash checkpoint |
| `audio` | AUDIO | Voice/premix track to score (kept byte-for-byte in the mix) |
| `segments` | STRING | One chunk per line: `end_seconds;bpm;mood caption`. Ends are cumulative seconds; the last end should equal the audio length. Read a transcript first (e.g. this pack's [Qwen3-ASR Transcribe](AceFlashQwen3ASRTranscribe.md) or Segment Planner) and place mood changes at sentence boundaries |
| `seed` | INT | Base seed; chunk *i* uses seed+*i* |
| `steps` | INT | DiT steps per chunk (15 = native template; lower for previews) |
| `keyscale` | STRING | One key for all chunks (score coherence), e.g. `D minor` |
| `crossfade_seconds` | FLOAT | Join crossfade length between chunks |
| `music_gain_db` / `duck_depth` / `voice_gain_db` | FLOAT | Final duck-mix gains (see Duck Mix) |
| `unify_second_pass` | BOOLEAN | Optional second pass (below); off by default |
| `unify_strength` | FLOAT | Second-pass strength, like KSampler denoise (0.45 default) |
| `unify_caption` | STRING | Whole-scene caption for the `whole_plan` mode; empty auto-builds it from the segment arc (unused in `concat_conditioning`) |
| `unify_mode` | COMBO | `concat_conditioning` (default): pass-1 codes/caption embeddings glued onto the latent timeline, latent joins crossfaded over `crossfade_seconds`. `whole_plan`: one regenerated whole-scene plan/codes |

## Outputs

- `audio` — voice with generated backing ducked underneath
- `seconds` — voice track length
- `backing` — generated backing only (no voice), 48 kHz stereo, before duck
  mixing; unify pass already applied when enabled. Save it separately to
  reuse/remix the score under another voice take

The default `segments` text is the 5-chunk arc of the bundled test dialogue
(alert → crisis → hope → blackout → triumph); replace boundaries/captions
for your own audio. Used in `accompaniment.json` (experimental).

## Unify second pass (optional)

Chunk-by-chunk generation can sound like a patchwork: every chunk has its
own rendering timbre and the joins are audible despite crossfades. With
`unify_second_pass` ticked, the node keeps the pass-1 chunk **latents** and
re-renders the whole backing in a single SDEdit-style pass (partial denoise
at `unify_strength`, sigma schedule truncated exactly like KSampler's
denoise). The DiT now attends across the entire timeline, so joins dissolve
and timbre/quality become one piece. Only the backing is re-rendered — the
voice track is never regenerated; the unified backing is duck-mixed under
it as usual. ~0.3 stays close to pass 1, 0.45 balances smoothing vs
fidelity, 0.7+ mostly follows the pass-2 conditioning. Costs one extra
full-length sampling pass.

Two conditioning modes (`unify_mode`):

- **`concat_conditioning`** (default): pass-1 conditioning is glued onto
  the same timeline as the latents — per-chunk audio codes concatenated
  frame-by-frame (codes switch at the overlap midpoint, where the latent
  blend is 50/50), prompt/lyrics
  caption embeddings concatenated along the sequence, and chunk latents
  overlap-added with an equal-power crossfade over the joins
  (`crossfade_seconds`). Each chunk's mood codes survive intact; only the
  joins are blended, then the single pass renders them continuously.
- **`whole_plan`**: one fresh whole-scene plan/codes from `unify_caption`
  (auto-built from the segment arc when empty) drives the re-render — more
  "one new performance of the whole scene", less faithful to chunk detail.
