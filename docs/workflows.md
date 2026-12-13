# Workflows

All workflows live in [`../example_workflows/`](../example_workflows/) — drag a
file into ComfyUI. Every workflow contains a Markdown note (top-left) with the
same instructions. Common skeleton: CheckpointLoaderSimple → (Generate ABC) →
TextEncodeAceMusicFlash → EmptyAceMusicFlashLatentAudio (**seconds always from
the conditioning output**) → KSampler (`ab3`, 15 steps, cfg 1) → VAEDecodeAudio
→ SaveAudioAdvanced. Save prefixes follow `acemusic/<workflow>/<variant>`, so
outputs land in clearly named files.

Models: `ace_music_v1_flash_*.safetensors` in `models/checkpoints/`;
`sheetsage2.safetensors` in `models/audio_encoders/` (transcription workflows).
Load Audio files must sit in ComfyUI's `input/` folder.

## hum_to_song.json — song from a hum

Trim Reference Audio (silence both ends) → SheetSage2 transcription →
Score Tools (trim trailing empty bars) → Continue Hum → Generate Music →
sample → save to `acemusic/hum_to_song`.

Set: hum file, Caption, Lyrics, Duration (well above the hum), Seed.
The finished score is previewed — edit it and regenerate to steer the melody.

## cover.json — exact cover

Load Audio (reference) → SheetSage2 (`full`) → Cover Prep (plan locked to the
score's tempo/key/metre) → Generate Music → save to `acemusic/cover`.
New Caption/Lyrics describe the new arrangement; the melody and chords stay.

## style_replace.json — style replacement with precision levers

Trim → SheetSage2 → Score Tools (`melody_only`: lead voice, no chords) →
Plan Lock → Generate Music → save to `acemusic/style_replace/result`.
Precision: SheetSage2 `full` vs `melody`; Score Tools mode; Plan Lock
`use_score_metas` on (exact tempo/key) or off (approximate, free plan).

## approximate_reference.json — approximate reference (SDEdit)

Two-stage generation. Stage 1 renders the reference (transcribed score, free
plan) to a latent and saves it (`acemusic/approximate_reference/reference_render`).
Stage 2 partially denoises that latent under a brand-new song's conditioning
and saves `acemusic/approximate_reference/result`. The second KSampler's
`denoise` is the approximation strength (0.35 close · 0.55 loose · 0.8 very
loose). Both branches share one Duration.

## word_replace.json — replace the words only

Generate the song once (Generate ABC → Generate Music), then Replace Lyrics
swaps in the edited lyrics primitive. Both versions render at the same seed:
`acemusic/word_replace/original` and `acemusic/word_replace/edited`. Music tokens
are identical; keep new line lengths close to the originals.

## retake.json — rewrite the ending

Generate ABC + Generate Music, then Retake keeps the first `keep_seconds`
(token-exact) and continues with `retake_seed`. Saves
`acemusic/retake/original` and `acemusic/retake/retake`. Change only `retake_seed`
between attempts; the shared Seed identifies the song.

## section_replace.json — replace a middle section

Like retake, but Edit Tokens replaces only `start_seconds`–`end_seconds` and
splices the original suffix back. Saves `acemusic/section_replace/original` and
`acemusic/section_replace/replaced_section`. Cut at section boundaries.

## mashup.json — conditioning mashup of two songs

Two full generations (song A: post-punk, song B: phonk, separate seeds) feed
Mashup Conditioning — default `splice_at_fraction` 0.5 with blended prompts:
first half song A, second half song B. Switch the node mode for token swaps,
prompt blending or A/B section alternation. Output: `acemusic/mashup/result`.
Note: prompt-only blending barely changes the render because music tokens
dominate — splice/alternate are the audible modes.

## latent_mashup.json — latent-space mashup

Both songs are sampled to latents (KSampler outputs tapped, not decoded),
then Mashup Latents blends or crossfades them (default: blend 0.5) and the
hybrid is decoded once: `acemusic/latent_mashup/result`. The smoothest morph;
a 50/50 blend can sound ghostly.

## accompaniment.json — generated score under a voice track

Load Audio (voice/narration) → Trim Reference Audio → Segment Planner
(this pack's bundled Qwen3-ASR Loader + forced aligner, Qwen3.5-9B CLIP reads the
timestamped transcript and writes mood segments by meaning/tension; the
timestamped transcript is previewed next to it) → Accompaniment node
(generates instrumental backing per segment at its tempo, crossfades the
joins, duck-mixes under your untouched voice) → `acemusic/accompaniment/result`;
the node's `backing` output (score alone, no voice) is saved next to it as
`acemusic/accompaniment/backing`.
Edit the planner's segment lines or its context/target_segments for your
scene; defaults are the 5-chunk alert→crisis→hope→blackout→triumph arc of
the bundled test dialogue. Optional `unify_second_pass` tick: pass-1 chunk
latents are assembled into one timeline and re-rendered whole (SDEdit-style
partial denoise), dissolving joins into one continuous backing.
`unify_mode=concat_conditioning` (default) glues the per-chunk codes/caption
embeddings onto that timeline with crossfaded latent joins; `whole_plan`
regenerates one whole-scene plan instead. Alignment is chunk-level, not word-level. Experimental.

## two_audio_mix.json — mix two finished files (no model)

Two Load Audio nodes → Mix Two Audios (default: equal-power crossfade A→B,
B at −6 dB) → `acemusic/two_audio_mix/result`. Defaults point at
`hum_to_song_00005.mp3` / `hum_to_song_00006.mp3` in `input/`; replace with
your own files. No checkpoint is loaded in this workflow.
