# ComfyUI-ACE-Flash-Tools

Extra nodes for [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) in
ComfyUI. ComfyUI itself ships song generation, ABC scores and SheetSage2 transcription
(PR #18379); this pack adds reference handling, plan locking, token/latent/audio-level
editing and mashups — the precision levers the native path does not expose.

Per-node documentation lives in [`docs/`](docs/), workflow documentation in
[`docs/workflows.md`](docs/workflows.md), and node screenshots in [`assets/`](assets/).

> Requires ComfyUI 0.48+ with ACE Music Flash support and a Flash checkpoint in
> `models/checkpoints/`; SheetSage2 (`models/audio_encoders/`) is needed for
> transcription-based workflows.

**BF16 checkpoint (unquantized weights):**
[supermind/ACE-Music-V1-Flash-BF16-comfyui](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui)
— direct download:
[`ace_music_v1_flash_bf16.safetensors`](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/ace_music_v1_flash_bf16.safetensors)
(10.6 GB, put it in `ComfyUI/models/checkpoints/`).

## Status: what actually works

**Reliable** (verified with real weights, start here):

- `hum_to_song.json` — song from a hum
- `cover.json` — exact cover from a reference score
- `style_replace.json` — style replacement with score/plan precision levers

**Experimental / unverified** — most other modes in this pack are tests at this
point: they may not work at all, crash after a ComfyUI update, or produce
musically wrong results. Treat them as experiments, not features:

- Replace Lyrics / `word_replace.json`
- Retake and Edit Tokens / `retake.json`, `section_replace.json`
- Mashup Conditioning (all modes) / `mashup.json`
- Mashup Latents / `latent_mashup.json`
- Approximate Reference (SDEdit) / `approximate_reference.json`
- Mix Two Audios / `two_audio_mix.json`
- Accompaniment (chunked backing under a voice track) / `accompaniment.json`, Duck Mix

The utility nodes used inside the reliable workflows (Trim Reference Audio,
Score Tools, Plan Lock, Cover Prep, Continue Hum) are exercised by those
workflows; the remaining nodes have had automated/unit-level checks but no
verified audible results.

## Audio examples

MP3 examples hosted in the
[Hugging Face repo](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/tree/main/examples)
— GitHub strips external audio/video embeds, so these link straight to the
files (your browser plays them inline):

- **Style replacement** (`replace_style_00013.mp3`, 1:50) — [▶ Play](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/replace_style_00013.mp3)
- **Approximate reference / SDEdit** (`approximate_reference_00018.mp3`, 1:55 — experimental mode) — [▶ Play](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/approximate_reference_00018.mp3)
- **Hum to song** — test render (`hum_to_song_00003.mp3`, 3:54): [▶ Play](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/hum_to_song_00003.mp3)

## Nodes

All in the `model/conditioning/ace` category except audio utilities
(`audio/ace_music_flash`). Details: one file per node in [`docs/`](docs/).

| Node | What it does | Outputs |
|---|---|---|
| ACE Music Flash Trim Reference Audio | Clean a reference before transcription: time range or silence trim (threshold dB + pad), optional peak normalize | `audio`, `seconds` |
| ACE Music Flash Score Tools | ABC score surgery: `melody_only` (lead voice, no chords), `vocal_only`, `strip_chords`, trim trailing empty bars, first N bars, tempo scale | `abc`, `bars`, `seconds` (estimate) |
| ACE Music Flash Plan Lock | Build a plan and hard-lock tempo/keyscale/timesignature/duration lines from widgets or from the reference score | `plan` |
| ACE Music Flash Cover Prep | Score + plan for a cover with tempo/key/metre taken from the score; optional supplied plan, `lock_metas`, `auto_duration`, `loop_depth` | `abc`, `plan`, `seconds` |
| ACE Music Flash Continue Hum | Finish an ABC score from a transcribed hum; optional supplied plan, silence-bar trim, `loop_depth`, token budget | `abc`, `plan` |
| ACE Music Flash Replace Lyrics | Swap the sung words while keeping the music tokens untouched: re-encode new lyrics and replace them in the conditioning | `conditioning`, `seconds` |
| ACE Music Flash Mashup Conditioning | Conditioning-level mashups: swap codes↔style, blend prompts, splice tokens at a fraction, or alternate A/B sections | `conditioning`, `seconds` |
| ACE Music Flash Mashup Latents | Blend or crossfade two rendered latents before decoding | `latent` |
| ACE Music Flash Mix Two Audios | Mix or crossfade two finished audio files directly, gains in dB, no model involved | `audio`, `seconds` |
| ACE Music Flash Duck Mix (voice sidechain) | Duck music under a voice track: music gain follows the smoothed voice envelope and drops under speech | `audio`, `seconds` |
| ACE Music Flash Accompaniment (ABC-continuous backing) | Score a voice/premix track with generated instrumental backing per mood segment (`end;bpm;[keyscale;]caption`): ABC fragments per segment, each opening with the previous segment's closing bars (identical notation at the join) and inheriting its tail music codes, all conditioning assembled on one timeline before generation — `single_pass` renders once over it, `chunked` renders per segment and welds | `audio`, `seconds`, `backing` |
| ACE Music Flash Segment Planner (LLM mood segmentation) | Transcribe + word-align the voice (Qwen3-ASR), then a text LLM (Qwen3.5-9B) splits the timestamped transcript into mood segments in Accompaniment format | `segments`, `transcript` |
| ACE Music Flash Qwen3-ASR Loader | Load converted Qwen3-ASR / forced-aligner safetensors from `models/asr` via the bundled `qwen3_asr/` engine (same files/type as Drama3-Studio's loader) | `model` |
| ACE Music Flash Qwen3-ASR Transcribe | Speech-to-text with Qwen3-ASR, 30 languages + 22 Chinese dialects, batch-aware | `text`, `language` |
| ACE Music Flash Align Transcript | Word-time a transcript with Qwen3-ForcedAligner → `[start-end] sentence` lines for segment planning | `transcript` |
| ACE Music Flash Edit Tokens (Retake/Section) | Token-level editing: exact kept prefix, new continuation (retake to the end, or replace a middle section and splice the suffix back) | `conditioning`, `seconds` |
| ACE Music Flash Retake | Compatibility alias of Edit Tokens in retake-to-end mode; old workflows keep working | `conditioning`, `seconds` |

## Reference precision levers

Flash references are symbolic: the VAE is decode-only (no encoder) and the DiT vocal-ref
slot is a single learned null token with no timbre encoder. Closeness to a reference is
therefore controlled at three layers:

1. **Score** — SheetSage2 mode (full = melody + chords, melody = no chords), then
   Score Tools (`melody_only` keeps the lead voice only).
2. **Plan** — Plan Lock / Cover Prep fix tempo, key, metre and duration from the score
   or explicitly; unlocked lines are free for the LM to choose.
3. **Tokens** — Edit Tokens forces an exact token prefix; Replace Lyrics changes no
   tokens at all.

**Approximate references** (inspired by, not copied): SDEdit in latent space
(`approximate_reference.json`, KSampler `denoise` 0.35–0.8) and free-plan score
following (`style_replace.json` with `use_score_metas` off).

**Why mashup blending sounded like one song:** music tokens fix melody, rhythm and
arrangement, so blending only prompt embeddings barely changes the render. The audible
modes are token splicing/alternation, latent blending/crossfades, and direct audio mixing.

## Workflows

In [`example_workflows/`](example_workflows/), drag into ComfyUI. Every workflow carries
a note block explaining its inputs and expected output; full descriptions are in
[`docs/workflows.md`](docs/workflows.md). Common skeleton: CheckpointLoaderSimple →
Generate ABC (optional) → TextEncodeAceMusicFlash → EmptyAceMusicFlashLatentAudio
(**always take seconds from the conditioning output**) → KSampler (`ab3`, 15 steps,
cfg 1) → VAEDecodeAudio → SaveAudioAdvanced.

## Installation

1. Update ComfyUI to a build with ACE Music Flash nodes (0.48+).
2. Copy this folder into `ComfyUI/custom_nodes/` (or `git clone` it there).
3. Restart ComfyUI. No extra Python packages needed (yaml ships with ComfyUI).

## Models

| File | Folder | Needed for |
|---|---|---|
| `ace_music_v1_flash_*.safetensors` (int8_convrot or bf16) | `models/checkpoints/` | everything |
| `sheetsage2.safetensors` | `models/audio_encoders/` | hum and covers |
| `qwen3_asr_1.7b_bf16.safetensors` | `models/asr/` | Segment Planner, Qwen3-ASR nodes (converted ASR file; same files Drama3-Studio uses) |
| `qwen3_forced_aligner_0.6b_bf16.safetensors` | `models/asr/` | Segment Planner word timestamps (optional) |

A BF16 checkpoint can be built from the original `lm/ dit/ decoder/` release folder
with the converter script (`convert_ace_flash_to_comfy.py`) shipped with the weights.

## Limitations

- No latent audio reference: the Flash VAE decodes only, so audio cannot be
  re-styled directly; references go through scores and tokens.
- Retake/token edits preserve music **tokens**, not audio: the DiT re-renders the
  whole song, so the kept part should sound the same but is not bit-identical.
- For token-identical plans/scores between Generate and Retake/Edit Tokens, wire
  `plan`/`abc`, the original seed, `loop_depth` and sampling explicitly, as in the
  example workflows.
- Replace Lyrics works at DiT conditioning level; keep new line lengths close to
  the originals or vocals may rush/drag.
- Prompt blending truncates sequences to the shorter length; splice keeps the
  second song's length, alternate keeps the common length, latent mashup crops to
  the shorter latent.
- Output lengths: token splice joins can be abrupt — cut at section boundaries.
- The nodes use ComfyUI internals (`_plan`, `_run_stage`, `encode_token_weights`)
  and may need updates after ComfyUI changes.

## Tests

```sh
COMFYUI_PATH=/path/to/ComfyUI python tests/test_nodes.py
```

The tests run the real ComfyUI text-encoder code with stub LM/towers (hum
continuation, retake, section replacement, plan locking, score tools, mashups,
latent mashup, audio mixing, lyric replacement, audio trimming).

## Licenses

Pack code: GPL-3.0, like ComfyUI. Models have their own terms: ACE Music v1 Flash
Community License; SheetSage2 is CC BY-NC 4.0 (non-commercial use only).
