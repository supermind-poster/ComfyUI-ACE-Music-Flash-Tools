# ACE Music Flash Duck Mix (voice sidechain)

![AceFlashDuckMix](../assets/AceFlashDuckMix.png)

Sidechain ducking mix for narration, dialogue or vocals over generated
music. The music gain follows the smoothed envelope of the voice track and
drops by up to `duck_depth` exactly while the voice is loud, recovering in
pauses. This is the standard film/narration trick and matters more for
intelligibility than sample-accurate alignment.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `voice` | AUDIO | Speech/vocal track; its envelope drives the ducking |
| `music` | AUDIO | Backing track, resampled/channel-aligned to the voice |
| `music_gain_db` | FLOAT | Static music gain before ducking (−12 dB is a good narration start) |
| `voice_gain_db` | FLOAT | Voice gain (0 = untouched) |
| `duck_depth` | FLOAT | 0 = static mix · 0.65 = music falls to 35% under speech · 0.95 = almost silent under speech |
| `normalize` | BOOLEAN | Scale to 0.99 peak if the mix would clip |

## Outputs

- `audio` — ducked mix
- `seconds` — output length (the longer of voice/music)

Used inside [Accompaniment](AceFlashAccompaniment.md) and usable standalone
with any generated backing (e.g. from Style Replace with instrumental
caption) under any voice recording.
