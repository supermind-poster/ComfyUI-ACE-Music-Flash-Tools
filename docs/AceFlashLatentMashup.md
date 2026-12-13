# ACE Music Flash Mashup Latents

![AceFlashLatentMashup](../assets/AceFlashLatentMashup.png)

Blends two **rendered** latents (same shape, e.g. from two KSampler branches)
before decoding. Unlike conditioning tricks, this directly interpolates the
audio content: a 0.5 blend is measurably halfway between the two songs, and
crossfades morph one song into the other over their full length.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `latent_a` / `latent_b` | LATENT | Both songs sampled to latents (KSampler outputs, not decoded) |
| `mode` | combo | `blend`, `crossfade_a_to_b`, `crossfade_b_to_a`, `equal_power_a_to_b` |
| `weight` | FLOAT | `blend` only: 0 = A, 1 = B |

Both latents are cropped to the shorter frame count; batch/channel dims must match.
Use the same Duration (and Empty Latent `seconds` from each branch) so frames align.

## Outputs

- `latent` — mixed latent, ready for VAEDecodeAudio

A mid blend can sound ghostly/phasy — that is the nature of latent
interpolation. Crossfades are usually the most musical. Used in
`latent_mashup.json`.
