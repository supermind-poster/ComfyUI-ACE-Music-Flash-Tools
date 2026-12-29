"""Qwen3-ASR loader/transcribe nodes backed by the bundled qwen3_asr/ engine.

Converted Qwen3-ASR (1.7B/0.6B) and Qwen3-ForcedAligner (0.6B) safetensors
live in ComfyUI/models/asr (same folder Drama3-Studio uses, so files are
shared between the packs). The loader output type QWEN3_ASR_MODEL is the
same string Drama3 uses, so models are interchangeable between packs.
"""
import os

import torch

import folder_paths

from ..qwen3_asr.asr import LANGUAGES, load_qwen3_asr, transcribe
from .segment_planner import _asr_modules, asr_waveform, timestamped_transcript

if "asr" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path("asr", os.path.join(folder_paths.models_dir, "asr"))
    folder_paths.folder_names_and_paths["asr"] = (
        folder_paths.folder_names_and_paths["asr"][0], folder_paths.supported_pt_extensions)


class AceFlashQwen3ASRLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("asr"), {
                    "tooltip": "Converted Qwen3-ASR file from models/asr (e.g. qwen3_asr_1.7b_bf16.safetensors for transcription, qwen3_forced_aligner_0.6b_bf16.safetensors for word timing). Same files Drama3-Studio's loader uses."}),
            }
        }

    DESCRIPTION = "Loads a converted Qwen3-ASR or Qwen3-ForcedAligner safetensors from models/asr, using this pack's bundled qwen3_asr engine. Use the ASR file for transcription (Segment Planner / Transcribe node) and the forced-aligner file for exact word timestamps."
    RETURN_TYPES = ("QWEN3_ASR_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("Loaded Qwen3-ASR/aligner model. Wire into AceFlashSegmentPlanner (asr_model/aligner_model) or AceFlashQwen3ASRTranscribe (model).",)
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, model_name):
        return (load_qwen3_asr(folder_paths.get_full_path_or_raise("asr", model_name)),)


class AceFlashQwen3ASRTranscribe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QWEN3_ASR_MODEL", {"tooltip": "Qwen3-ASR model from ACE Music Flash Qwen3-ASR Loader (a forced-aligner file will be rejected here)."}),
                "audio": ("AUDIO", {"tooltip": "Audio to transcribe. Batched audio is transcribed per item and joined with newlines."}),
                "language": (["auto", *LANGUAGES], {"default": "auto",
                                                     "tooltip": "auto detects the language; naming it writes the text without detecting."}),
                "context": ("STRING", {"default": "", "multiline": True,
                                        "tooltip": "Optional text that helps recognition: names, terms, the topic (Qwen3-ASR system context)."}),
                "max_new_tokens": ("INT", {"default": 4096, "min": 1, "max": 32768,
                                            "tooltip": "At most this many tokens per 20 minutes of audio."}),
            }
        }

    DESCRIPTION = "Transcribes audio to text with Qwen3-ASR (30 languages and 22 Chinese dialects, singing included) via this pack's bundled qwen3_asr engine. For mood segmentation of a score scene use AceFlashSegmentPlanner instead, which also timestamps every sentence."
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "language")
    OUTPUT_TOOLTIPS = ("Transcribed text (batch items joined with newlines).",
                       "Detected/named language.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, model, audio, language="auto", context="", max_new_tokens=4096):
        results = [transcribe(model, waveform, audio["sample_rate"],
                              None if language == "auto" else language, context, max_new_tokens)
                   for waveform in audio["waveform"]]
        return ("\n".join(text for text, _ in results),
                ",".join(dict.fromkeys(found for _, found in results if found)))


class AceFlashAlign:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Audio the text belongs to (same clip the transcript was made from)."}),
                "text": ("STRING", {"tooltip": "Plain transcript text (e.g. from ACE Music Flash Qwen3-ASR Transcribe)."}),
                "aligner_model": ("QWEN3_ASR_MODEL", {"tooltip": "Qwen3-ForcedAligner from ACE Music Flash Qwen3-ASR Loader (qwen3_forced_aligner_0.6b file in models/asr). Times every word; on failure sentence times fall back to word-proportion estimates."}),
            }
        }

    DESCRIPTION = "Times a transcript against its audio with Qwen3-ForcedAligner and returns a numbered timestamped transcript ('[#n start-end] sentence' lines) \\u2014 the timing backbone for segment planning (e.g. feeding a Generate Text node that writes Accompaniment segments by copying sentence-end timestamps). Without a working aligner, sentence starts are estimated by word proportion and are only approximate."
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("transcript",)
    OUTPUT_TOOLTIPS = ("Timestamped transcript: one '[#n start-end] sentence' line per sentence, ready to feed a planner/Generate Text prompt.",)
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, audio, text, aligner_model):
        _, align_fn, align_words = _asr_modules()
        waveform = asr_waveform(audio["waveform"])
        rate = audio["sample_rate"]
        total = waveform.shape[-1] / rate
        aligned = []
        try:
            with torch.inference_mode():
                aligned = align_fn(aligner_model, waveform, rate, text)
        except Exception:
            aligned = []
        return (timestamped_transcript(text, aligned, total, align_words),)
