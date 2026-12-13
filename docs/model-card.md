---
license: other
license_name: ace-music-v1-flash-community-license
license_link: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE
tags:
- comfyui
- diffusion-single-file
- text-to-audio
- music-generation
base_model:
- ACE-Music/ACE-Music-V1-Flash
pipeline_tag: text-to-audio
library_name: diffusion-single-file
---

# ACE Music v1 Flash — BF16 checkpoint for ComfyUI (unofficial)

Unquantized **BF16** repackaging of [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
as a single all-in-one ComfyUI checkpoint, plus a companion custom-node pack and
example workflows. Converted from the original release layout (`lm/`, `dit/`,
`decoder/`) with the included `convert_ace_flash_to_comfy.py` — no training, no
quantization, no quality loss beyond the original BF16 weights.

> Unofficial community conversion. ACE Music v1 Flash is by TimeDomain (ACE Studio);
> ComfyUI support landed in [ComfyUI PR #18379](https://github.com/Comfy-Org/ComfyUI/pull/18379).
> The official quantized checkpoint stays at
> [Comfy-Org/ACE-Music-V1-Flash](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash).

## Files

| File | Size | What it is |
|---|---|---|
| `ace_music_v1_flash_bf16.safetensors` | 10.6 GB | All-in-one checkpoint: looped Qwen3.5 LM + DiT + audio decoder, 1403 tensors |
| `convert_ace_flash_to_comfy.py` | 8 KB | Converter from the original release folder to this checkpoint |
| `ComfyUI-ACE-Music-Flash-Tools/` | — | Companion custom-node pack (source, docs/, assets/, example_workflows/) |
| `examples/replace_style_00013.mp3` | 1:50 | Example output: style replacement |
| `examples/approximate_reference_00018.mp3` | 1:55 | Example output: approximate-reference (SDEdit) generation |

## Quick start

Requirements: ComfyUI 0.48+ (native ACE Music Flash nodes), ~11 GB disk for the
checkpoint. Tested on an RTX 3070 Ti (8 GB) with ComfyUI's dynamic VRAM offloading.

1. Put `ace_music_v1_flash_bf16.safetensors` in `ComfyUI/models/checkpoints/`.
2. Open the built-in template **ACE Music V1 Flash: Text to Music** (or any
   workflow in `ComfyUI-ACE-Music-Flash-Tools/example_workflows/`).
3. Core chain: `CheckpointLoaderSimple` → `TextEncodeAceMusicFlash`
   (caption + lyrics + duration + seed) → `EmptyAceMusicFlashLatentAudio`
   (**seconds ← the Generate node's `seconds` output**, not a hand-set value) →
   `KSampler` (`ab3`, 15 steps, cfg 1) → `VAEDecodeAudio` → save.

Output: stereo 48 kHz audio, up to 600 s per song, 30 languages. Empty lyrics =
instrumental. There is no negative prompt; use `[Verse]`/`[Chorus]` tags and
arrangement notes like `[Chorus - Full Band, Stacked Harmonies]`.

Optional: SheetSage2 (`sheetsage2.safetensors` in `models/audio_encoders/`,
from [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2)) enables the
transcription-based workflows below.

## Included node pack: ComfyUI-ACE-Music-Flash-Tools

Copy the `ComfyUI-ACE-Music-Flash-Tools/` folder into `ComfyUI/custom_nodes/`
and restart ComfyUI. Source: https://github.com/supermind-poster/ComfyUI-ACE-Music-Flash-Tools
— per-node docs in its `docs/`, node screenshots in its `assets/`.

Status (be honest before you rely on a mode):

- **Reliable:** `hum_to_song.json`, `cover.json`, `style_replace.json`
  (hum→song, exact cover, style replacement with score/plan precision levers)
- **Experimental / unverified:** word replacement, retake/section replacement,
  all mashup modes, latent mashup, approximate-reference SDEdit, audio mixing —
  they may not work or may sound wrong; treat them as experiments.

The pack's 10 workflows cover: hum→song, cover, style replace, approximate
reference (SDEdit), word replace, retake, section replace, conditioning mashup,
latent mashup, and direct two-audio mixing. Each workflow has an instruction
note in-graph.

### Audio examples (pack workflows)

Original MP3 examples, embedded below with playable audio players:

**Style replacement** (`examples/replace_style_00013.mp3`, 1:50):

<audio controls src="https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/replace_style_00013.mp3"></audio>

**Approximate reference / SDEdit** (`examples/approximate_reference_00018.mp3`, 1:55 — experimental mode):

<audio controls src="https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/approximate_reference_00018.mp3"></audio>

**Hum to song** — test render (`examples/hum_to_song_00003.mp3`, 3:54):

<audio controls src="https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/resolve/main/examples/hum_to_song_00003.mp3"></audio>

## BF16 vs the official INT8 checkpoint

| | This repo (BF16) | Official Comfy-Org INT8 convrot |
|---|---|---|
| File size | 10.6 GB | 6.9 GB |
| Transformer weights | BF16, unquantized | INT8 convrot + scales |
| Tensor count | 1403 | 2603 (incl. quant scales) |
| VRAM | needs offloading on ≤12 GB cards | lighter |

Dtype layout (verified against the official checkpoint's key/shape set —
identical keys and shapes): transformer weights BF16; the VAE decoder,
`silence_latents` buffer and `refiner_scale` scalars F32 (as ComfyUI defines
them); tokenizer JSONs as uint8 tensors; safetensors metadata carries
`format: pt` and a `modelspec.title`. No `weight_scale` / `comfy_quant` keys.

## How the checkpoint was built

`convert_ace_flash_to_comfy.py --models <folder with lm/ dit/ decoder/> --output ace_music_v1_flash_bf16.safetensors`

- LM → `text_encoders.lm.*`, plus loop parameters merged in
  (`projection`, `scale = softplus(dt_bias)`, `decay`, and the
  `initial_state` table regenerated with seed 42 exactly like the reference
  PyTorch backend, since the release ships no table);
- DiT → `model.diffusion_model.*` (token embeddings renamed
  `ace_music_*` → `hk_music_*`, 1×1 conv `proj_in` squeezed to Linear,
  `proj_out` ConvTranspose transposed, text towers → `text_encoders.*`);
- decoder → `vae.*` (channels-last weights permuted to standard layout,
  1×1 Conv2d projections expanded to `[out, in, 1, 1]`);
- optional `--reference <official int8 checkpoint>` cross-checks every key,
  shape and unquantized value before saving.

## License

Weights: [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
(read its acceptable-use exhibit before commercial use). LM is derived from
Qwen3.5-2B-Base (Apache-2.0). The node pack and converter in this repo are
GPL-3.0 like ComfyUI; SheetSage2 (not included) is CC BY-NC 4.0.
