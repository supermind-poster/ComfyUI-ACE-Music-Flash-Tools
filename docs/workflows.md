# Workflows

All workflows live in [`../example_workflows/`](../example_workflows/) — drag a
file into ComfyUI. Every workflow contains a Markdown note (top-left) with the
same instructions. Common skeleton: CheckpointLoaderSimple → (Generate ABC) →
TextEncodeAceMusicFlash → EmptyAceMusicFlashLatentAudio (**seconds always from
the conditioning output**) → KSampler (`ab3`, 15 steps, cfg 1) → VAEDecodeAudio
→ SaveAudioAdvanced. Save prefixes follow `audio/<workflow>/<variant>`, so
outputs land in clearly named files.

Models: `ace_music_v1_flash_*.safetensors` in `models/checkpoints/`;
`sheetsage2.safetensors` in `models/audio_encoders/` (transcription workflows).
Load Audio files must sit in ComfyUI's `input/` folder.

## hum_to_song.json — song from a hum

Trim Reference Audio (silence both ends) → SheetSage2 transcription →
Score Tools (trim trailing empty bars) → Continue Hum → Generate Music →
sample → save to `audio/hum_to_song/song`.

Set: hum file, Caption, Lyrics, Duration (well above the hum), Seed.
The finished score is previewed — edit it and regenerate to steer the melody.

## cover.json — exact cover

Load Audio (reference) → SheetSage2 (`full`) → Cover Prep (plan locked to the
score's tempo/key/metre) → Generate Music → save to `audio/cover/cover_version`.
New Caption/Lyrics describe the new arrangement; the melody and chords stay.

## style_replace.json — style replacement with precision levers

Trim → SheetSage2 → Score Tools (`melody_only`: lead voice, no chords) →
Plan Lock → Generate Music → save to `audio/style_replace/result`.
Precision: SheetSage2 `full` vs `melody`; Score Tools mode; Plan Lock
`use_score_metas` on (exact tempo/key) or off (approximate, free plan).

## approximate_reference.json — approximate reference (SDEdit)

Two-stage generation. Stage 1 renders the reference (transcribed score, free
plan) to a latent and saves it (`audio/approximate_reference/reference_render`).
Stage 2 partially denoises that latent under a brand-new song's conditioning
and saves `audio/approximate_reference/result`. The second KSampler's
`denoise` is the approximation strength (0.35 close · 0.55 loose · 0.8 very
loose). Both branches share one Duration.

## word_replace.json — replace the words only

Generate the song once (Generate ABC → Generate Music), then Replace Lyrics
swaps in the edited lyrics primitive. Both versions render at the same seed:
`audio/word_replace/original` and `audio/word_replace/edited`. Music tokens
are identical; keep new line lengths close to the originals.

## retake.json — rewrite the ending

Generate ABC + Generate Music, then Retake keeps the first `keep_seconds`
(token-exact) and continues with `retake_seed`. Saves
`audio/retake/original` and `audio/retake/retake`. Change only `retake_seed`
between attempts; the shared Seed identifies the song.

## section_replace.json — replace a middle section

Like retake, but Edit Tokens replaces only `start_seconds`–`end_seconds` and
splices the original suffix back. Saves `audio/section_replace/original` and
`audio/section_replace/replaced_section`. Cut at section boundaries.

## mashup.json — conditioning mashup of two songs

Two full generations (song A: post-punk, song B: phonk, separate seeds) feed
Mashup Conditioning — default `splice_at_fraction` 0.5 with blended prompts:
first half song A, second half song B. Switch the node mode for token swaps,
prompt blending or A/B section alternation. Output: `audio/mashup/result`.
Note: prompt-only blending barely changes the render because music tokens
dominate — splice/alternate are the audible modes.

## latent_mashup.json — latent-space mashup

Both songs are sampled to latents (KSampler outputs tapped, not decoded),
then Mashup Latents blends or crossfades them (default: blend 0.5) and the
hybrid is decoded once: `audio/latent_mashup/result`. The smoothest morph;
a 50/50 blend can sound ghostly.

## two_audio_mix.json — mix two finished files (no model)

Two Load Audio nodes → Mix Two Audios (default: equal-power crossfade A→B,
B at −6 dB) → `audio/two_audio_mix/mix`. Defaults point at
`hum_to_song_00005.mp3` / `hum_to_song_00006.mp3` in `input/`; replace with
your own files. No checkpoint is loaded in this workflow.
