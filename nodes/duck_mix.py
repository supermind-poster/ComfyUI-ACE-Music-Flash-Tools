"""Sidechain-style ducking mix: music that automatically gets quieter under speech.

The accompaniment is gain-ridden by the smoothed envelope of the voice track:
where the voice is loud the music ducks down by up to `duck_depth`, in pauses
it comes back up. This is the standard narration/dialogue-under-score trick
and matters more for intelligibility than sample-accurate alignment.
"""
import torch

from .audio_mix import _prepare


def duck_waveforms(voice_wave, voice_rate, music_wave, music_rate,
                   music_gain_db, voice_gain_db, duck_depth, normalize=True):
    if music_wave.device != voice_wave.device:
        music_wave = music_wave.to(voice_wave.device)
    channels = max(voice_wave.shape[1], music_wave.shape[1])
    rate = voice_rate
    voice = _prepare(voice_wave, voice_rate, rate, channels) * (10 ** (voice_gain_db / 20.0))
    music = _prepare(music_wave, music_rate, rate, channels) * (10 ** (music_gain_db / 20.0))
    length = max(voice.shape[-1], music.shape[-1])
    if voice.shape[-1] < length:
        voice = torch.nn.functional.pad(voice, (0, length - voice.shape[-1]))
    if music.shape[-1] < length:
        music = torch.nn.functional.pad(music, (0, length - music.shape[-1]))

    hop = 512
    mono = voice.float().mean(dim=1)  # [B, T]
    rms = torch.nn.functional.avg_pool1d(mono.pow(2).unsqueeze(1), kernel_size=hop, stride=hop)[:, 0].sqrt()
    window = max(1, int(0.4 * rate / hop))
    smooth = torch.nn.functional.avg_pool1d(rms.unsqueeze(1), kernel_size=window, stride=1,
                                            padding=window // 2, count_include_pad=False)[:, 0]
    if smooth.shape[-1] > rms.shape[-1]:
        smooth = smooth[..., :rms.shape[-1]]
    elif smooth.shape[-1] < rms.shape[-1]:
        smooth = torch.nn.functional.pad(smooth, (0, rms.shape[-1] - smooth.shape[-1]), mode="replicate")
    level = torch.quantile(smooth.float(), 0.95) if smooth.numel() else torch.tensor(1.0)
    norm = (smooth / (level + 1e-9)).clamp(0, 1)
    gain_frames = 1.0 - duck_depth * norm
    gain = gain_frames.repeat_interleave(hop, dim=-1)[:, :length]
    if gain.shape[-1] < length:
        gain = torch.nn.functional.pad(gain, (0, length - gain.shape[-1]), mode="replicate")
    mix = voice + music * gain.to(music.dtype).unsqueeze(1)
    if normalize:
        peak = mix.abs().max()
        if peak > 0.99:
            mix = mix * (0.99 / peak)
    return mix.contiguous()


class AceFlashDuckMix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "voice": ("AUDIO", {"tooltip": "Speech/vocal track. Its envelope drives the ducking (sidechain)."}),
            "music": ("AUDIO", {"tooltip": "Music/backing track to duck under the voice. Resampled and channel-aligned to the voice."}),
            "music_gain_db": ("FLOAT", {"default": -12.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                        "tooltip": "Static music gain in decibels before ducking. -12 dB is a good narration starting point."}),
            "voice_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                        "tooltip": "Voice gain in decibels (0 = unity)."}),
            "duck_depth": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 0.95, "step": 0.01,
                                     "tooltip": "How much the music drops under loud speech: 0 = static mix, 0.65 = music falls to 35% under speech, 0.95 = almost silent under speech."}),
            "normalize": ("BOOLEAN", {"default": True,
                                      "tooltip": "Scale the mix to 0.99 peak if it would clip."}),
        }}

    DESCRIPTION = "Sidechain ducking mix for narration, dialogue or vocals over generated music: the music gain follows the smoothed voice envelope and drops by up to duck_depth exactly while the voice is loud, recovering in pauses. Use it for film/narration scores instead of a static mix."
    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "seconds")
    OUTPUT_TOOLTIPS = ("Ducked mix ready to save or preview.", "Output length in seconds (the longer of voice/music).")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, voice, music, music_gain_db, voice_gain_db, duck_depth, normalize):
        waveform = duck_waveforms(voice["waveform"], voice["sample_rate"],
                                  music["waveform"], music["sample_rate"],
                                  music_gain_db, voice_gain_db, duck_depth, normalize)
        return ({"waveform": waveform, "sample_rate": voice["sample_rate"]},
                waveform.shape[-1] / voice["sample_rate"])
