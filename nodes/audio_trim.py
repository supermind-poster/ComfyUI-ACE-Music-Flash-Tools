"""Trim reference audio before transcription: range, silence, peak level.

SheetSage2 turns trailing silence into empty bars and leading silence into a
late first downbeat, both of which the score tools then have to repair.
Trimming here keeps the reference clean before it becomes symbolic.
"""
import torch


def trim_waveform(waveform, sample_rate, mode, start_sec, end_sec, threshold_db, pad_sec):
    total = waveform.shape[-1] / sample_rate
    if mode == "range":
        start = min(max(start_sec, 0.0), total)
        end = total if end_sec <= 0 else min(max(end_sec, 0.0), total)
    else:
        level = waveform.float().abs().amax(dim=tuple(range(waveform.ndim - 1)))
        threshold = 10 ** (threshold_db / 20.0)
        loud = torch.nonzero(level > threshold).flatten()
        if loud.numel() == 0:
            raise ValueError("The audio is silent at this threshold")
        pad = int(pad_sec * sample_rate)
        first = max(int(loud[0].item()) - pad, 0)
        last = min(int(loud[-1].item()) + 1 + pad, waveform.shape[-1])
        start = first / sample_rate if mode in ("silence_head", "silence_both") else 0.0
        end = last / sample_rate if mode in ("silence_tail", "silence_both") else total
    if end <= start:
        raise ValueError("The trimmed range is empty: check start/end seconds")
    i0, i1 = int(round(start * sample_rate)), int(round(end * sample_rate))
    return waveform[..., i0:i1].contiguous()


class AceFlashAudioTrim:
    DESCRIPTION = "Trims a reference or hum recording before SheetSage2 transcription: explicit time range, or silence removal at the head/tail/both ends (threshold in dB plus padding), with optional peak normalization. Prevents leading silence from shifting the first downbeat and trailing silence from creating empty bars in the score."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "Input audio (reference song or hum recording) from Load Audio."}),
            "mode": (["range", "silence_head", "silence_tail", "silence_both"], {"tooltip": "range: explicit start/end seconds. silence_head/tail/both: cut everything below threshold_db around the loud part."}),
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01, "tooltip": "Range mode only: trim start in seconds."}),
            "end_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.01,
                                      "tooltip": "Range mode only. 0 means to the end of the audio."}),
            "threshold_db": ("FLOAT", {"default": -40.0, "min": -80.0, "max": 0.0, "step": 1.0,
                                       "tooltip": "Silence modes only."}),
            "pad_seconds": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01,
                                      "tooltip": "Silence modes only. Audio kept around the loud part."}),
            "normalize_peak": ("BOOLEAN", {"default": False, "tooltip": "Scale the trimmed audio to 0.99 peak if it would clip."}),
        }}

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "seconds")
    OUTPUT_TOOLTIPS = ("Trimmed audio, ready for SheetSage2 transcription.", "Length of the trimmed audio in seconds.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, audio, mode, start_seconds, end_seconds, threshold_db, pad_seconds, normalize_peak):
        waveform = trim_waveform(audio["waveform"], audio["sample_rate"], mode,
                                 start_seconds, end_seconds, threshold_db, pad_seconds)
        if normalize_peak:
            peak = waveform.abs().max()
            if peak > 0:
                waveform = waveform * (0.99 / peak)
        return ({"waveform": waveform, "sample_rate": audio["sample_rate"]},
                waveform.shape[-1] / audio["sample_rate"])
