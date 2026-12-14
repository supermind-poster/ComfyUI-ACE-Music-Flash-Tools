# ACE Music Flash Accompaniment (ABC-continuous backing)

![AceFlashAccompaniment](../assets/AceFlashAccompaniment.png)

Scores an existing voice/premix track with generated instrumental backing,
prepared ABC-continuously so segment joins have identical notation on both
sides and stitch seamlessly:

1. For each mood segment the LM writes an **ABC score fragment** from that
   segment's plan (bpm / keyscale / caption).
2. Every segment after the first **opens with the previous segment's closing
   bars prepended verbatim**.
3. Every segment is **encoded first** (prompt/lyrics embeddings + music
   codes from its ABC; each following segment's codes inherit the previous
   segment's tail codes over the shared region), and the conditioning is
   **assembled on one timeline before any generation** (codes switch at the
   overlap midpoint, embeddings concatenated). ABC only serves to produce
   the codes — the DiT never sees it, so there is no merged score.
4. Generation is either `single_pass` (one render from full noise over the
   assembled conditioning on a full-length latent) or `chunked` (each
   segment rendered separately, latents overlap-added on the same timeline,
   then one weld render at `blend_strength` melts the joins).

Your voice audio is kept untouched; the backing is duck-mixed underneath
(see [Duck Mix](AceFlashDuckMix.md)). Backing loudness also follows
per-segment **tension** (explicit `tension` field, else read from caption
words: calm/sparse quieter, urgent/driving louder — wider dynamics
independent of the voice sidechain). Chunked joins additionally glue on
**detected downbeats** in each segment's own meter (read from its ABC
`M:` header — 3/4, 6/8, 7/8, ...), not just on the nominal second.
Alignment is **chunk-level** (duration, tempo and mood per chunk), not
word-level: the model has no audio input channel (the VAE is decode-only),
so it cannot follow exact syllable timing.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` / `model` / `vae` | CLIP / MODEL / VAE | From the same Flash checkpoint |
| `audio` | AUDIO | Voice/premix track to score (kept byte-for-byte in the mix) |
| `segments` | STRING | One chunk per line: `end_seconds;bpm;[keyscale;][tension;]mood caption` (keyscale field optional — segments without it use the `keyscale` input; give segments their own key like `D minor`/`F major` to modulate tonality across acts. Optional tension field 0..1 or calm/low/medium/high/tense sets backing loudness; without it tension is estimated from caption words). Ends are cumulative seconds; the last end should equal the audio length. Read a transcript first (e.g. this pack's [Qwen3-ASR Transcribe](AceFlashQwen3ASRTranscribe.md) or Segment Planner) and place mood changes at sentence boundaries |
| `seed` | INT | Base seed; ABC fragment and render of segment *i* use seed+*i*, the weld uses seed+1000 |
| `steps` | INT | DiT steps per segment render and for the weld (15 = native template; lower for previews) |
| `keyscale` | STRING | Default key for segments without their own keyscale field |
| `blend_strength` | FLOAT | Weld denoise strength, chunked only (0.75 default — best joins in testing; ~0.3 stays close to per-segment renders, 1.0 = full re-render from assembled conditioning). `single_pass` renders once and has no weld |
| `blend_seconds` | FLOAT | Join blend length (3.0s default), placed by `window`: whole shared ABC bars nearest to half the blend at the respective segment's tempo/meter (exact from its M:/Q: header; per-segment bar counts and nominal durations are printed to console). Latents crossfade over the window, codes switch inside it, and the next segment's head codes inherit the previous segment's tail codes. 0 = hard switch |
| `window` | COMBO | Blend-window placement: `centered` (default, window `[b−W/2, b+W/2]`, previous segment rendered past the boundary playing this segment's opening bars, 50/50 on the boundary), `anticipation` (window `[b−W, b]`, new material starts at `b−W/2`), `centered_anticipation` (segment placed W/2 earlier and previous segment stops its own material at `b−W/2`, playing the new opening bars to the boundary) |
| `generation` | COMBO | `chunked` (default): per-segment renders from pre-assembled conditioning, latents assembled on one timeline, then weld. `single_pass`: one full-noise render over the assembled conditioning timeline (no merged ABC score, no weld) |
| `music_gain_db` / `duck_depth` / `voice_gain_db` | FLOAT | Final duck-mix gains (see Duck Mix) |

## Outputs

- `audio` — voice with generated backing ducked underneath
- `seconds` — voice track length
- `backing` — generated backing only (no voice), 48 kHz stereo, before duck
  mixing (weld already applied). Leading/trailing near-silence is cleaned up
  (head trimmed, tail loop-filled, edge fades — see console prints). Save it
  separately to reuse/remix the score under another voice take

The default `segments` text is the 5-chunk arc of the bundled test dialogue
(alert → crisis → hope → blackout → triumph); replace boundaries/captions
for your own audio. Used in `accompaniment.json` (experimental).
