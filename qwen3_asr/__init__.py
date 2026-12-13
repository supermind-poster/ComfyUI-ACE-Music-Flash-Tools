"""Qwen3-ASR engine bundled with ComfyUI-ACE-Music-Flash-Tools.

Same implementation style as ComfyUI-Drama3-Studio's qwen3_asr package:
converted Qwen3-ASR / Qwen3-ForcedAligner safetensors from models/asr,
16 kHz mono log-mel features, chat-prompt decoding for transcription and
timestamp classification for forced alignment. Bundled here so the ACE
pack's Segment Planner works without ComfyUI-Drama3-Studio installed
(Planner falls back to Drama3's copy if this folder is removed).
"""
