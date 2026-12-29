"""ComfyUI-ACE-Flash-Tools: extra nodes for ACE Music v1 Flash."""
from .nodes import anchor_server  # registers the tile-UI upload/preview routes
from .nodes.accompaniment import AceFlashAccompaniment
from .nodes.audio_mix import AceFlashAudioMix
from .nodes.audio_trim import AceFlashAudioTrim
from .nodes.create_anchors import AceFlashCreateAnchors
from .nodes.duck_mix import AceFlashDuckMix
from .nodes.cover import AceFlashCoverPrep
from .nodes.hum_continue import AceFlashHumContinue
from .nodes.latent_mashup import AceFlashLatentMashup
from .nodes.mashup import AceFlashMashup
from .nodes.plan_lock import AceFlashPlanLock
from .nodes.qwen_asr import AceFlashAlign, AceFlashQwen3ASRLoader, AceFlashQwen3ASRTranscribe
from .nodes.relyric import AceFlashReplaceLyrics
from .nodes.retake import AceFlashRetake
from .nodes.segment_planner import AceFlashSegmentPlanner
from .nodes.score_tools import AceFlashScoreTools
from .nodes.token_edit import AceFlashTokenEdit

NODE_CLASS_MAPPINGS = {
    "AceFlashHumContinue": AceFlashHumContinue,
    "AceFlashRetake": AceFlashRetake,
    "AceFlashCoverPrep": AceFlashCoverPrep,
    "AceFlashPlanLock": AceFlashPlanLock,
    "AceFlashScoreTools": AceFlashScoreTools,
    "AceFlashAudioTrim": AceFlashAudioTrim,
    "AceFlashMashup": AceFlashMashup,
    "AceFlashReplaceLyrics": AceFlashReplaceLyrics,
    "AceFlashTokenEdit": AceFlashTokenEdit,
    "AceFlashLatentMashup": AceFlashLatentMashup,
    "AceFlashAudioMix": AceFlashAudioMix,
    "AceFlashDuckMix": AceFlashDuckMix,
    "AceFlashAccompaniment": AceFlashAccompaniment,
    "AceFlashCreateAnchors": AceFlashCreateAnchors,
    "AceFlashSegmentPlanner": AceFlashSegmentPlanner,
    "AceFlashQwen3ASRLoader": AceFlashQwen3ASRLoader,
    "AceFlashQwen3ASRTranscribe": AceFlashQwen3ASRTranscribe,
    "AceFlashAlign": AceFlashAlign,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AceFlashHumContinue": "ACE Music Flash Continue Hum",
    "AceFlashRetake": "ACE Music Flash Retake",
    "AceFlashCoverPrep": "ACE Music Flash Cover Prep",
    "AceFlashPlanLock": "ACE Music Flash Plan Lock",
    "AceFlashScoreTools": "ACE Music Flash Score Tools",
    "AceFlashAudioTrim": "ACE Music Flash Trim Reference Audio",
    "AceFlashMashup": "ACE Music Flash Mashup Conditioning",
    "AceFlashReplaceLyrics": "ACE Music Flash Replace Lyrics",
    "AceFlashTokenEdit": "ACE Music Flash Edit Tokens (Retake/Section)",
    "AceFlashLatentMashup": "ACE Music Flash Mashup Latents",
    "AceFlashAudioMix": "ACE Music Flash Mix Two Audios",
    "AceFlashDuckMix": "ACE Music Flash Duck Mix (voice sidechain)",
    "AceFlashAccompaniment": "ACE Music Flash Accompaniment (ABC-continuous backing)",
    "AceFlashCreateAnchors": "ACE Music Flash Create Anchors (seamless bridges)",
    "AceFlashSegmentPlanner": "ACE Music Flash Segment Planner (LLM mood segmentation)",
    "AceFlashQwen3ASRLoader": "ACE Music Flash Qwen3-ASR Loader",
    "AceFlashQwen3ASRTranscribe": "ACE Music Flash Qwen3-ASR Transcribe",
    "AceFlashAlign": "ACE Music Flash Align Transcript",
}

WEB_DIRECTORY = "./web"
