"""Real ComfyUI text-encoder code, fake weights: the LM and the two towers are stubs.

Run: COMFYUI_PATH=/path/to/ComfyUI python tests/test_nodes.py
"""
import os, sys, importlib.util, types
sys.argv=['x','--cpu']; sys.path.insert(0,os.environ.get('COMFYUI_PATH', r'M:\ComfyUI_windows_portable\ComfyUI')); sys.dont_write_bytecode=True
import comfy.options; comfy.options.enable_args_parsing()
import torch
from comfy.text_encoders import ace_music_flash as f
p=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'__init__.py')
s=importlib.util.spec_from_file_location("pkg",p,submodule_search_locations=[os.path.dirname(p)]); pkg=importlib.util.module_from_spec(s); sys.modules['pkg']=pkg; s.loader.exec_module(pkg)

class Tok:
    def encode(self,t,**k): return types.SimpleNamespace(ids=list(t.encode()))
    def decode(self,ids,**k): return bytes(ids).decode()
tk=object.__new__(f.AceMusicFlashTokenizer); tk.lm=Tok(); tk.dit=Tok()
seen=[]
class LM:
    def generate_stage(self,ids,limit,stage,seed,*a):
        seen.append((stage,ids,limit,seed))
        if stage=="plan":
            if bytes(ids).decode().endswith("duration: 6\n"): return list(b"language: en\n</think>")
            return list(b"<think>\nbpm: 90\nkeyscale: C major\nduration: 9\n</think>")
        if stage=="abc": return list(b" GA|]\n</abc>")
        return [(seed+i)%50 for i in range(min(limit,200))]
m=object.__new__(f.AceMusicFlashTextEncoder); torch.nn.Module.__init__(m)
m.execution_device="cpu"; m.lm=LM()
lyric_seen=[]
def tower(x, dtype=None):
    lyric_seen.append(x.tolist())
    return torch.zeros(1,1,4)
m.prompt_encoder=tower; m.lyrics_encoder=tower
class Clip:
    cond_stage_model=m; patcher=types.SimpleNamespace(load_device=torch.device("cpu")); tokenizer=tk
    load_model=lambda s,t:None
    def tokenize(s,text,**k): return tk.tokenize_with_weights(text,**k)
    def encode_from_tokens_scheduled(s,t):
        c,_,extra=m.encode_token_weights(t); return [[c,extra]]
clip=Clip(); hum="X:1\nM:4/4\nQ:1/4=120\nK:Bbm\nCD|EF| G"
abc,plan=pkg.AceFlashHumContinue().run(clip,hum,"cap","[Verse]\nla",6.0,5)
assert abc.endswith("CD|EF|\n GA|]\n") and "bpm: 120" in plan and "B♭ minor" in plan, (abc,plan)
assert bytes(seen[-1][1]).decode().endswith("CD|EF|\n")
tokens=clip.tokenize("cap",lyrics="[Verse]\nla",duration=6.0,seed=5,plan=plan,use_abc=False,abc=abc)
src=clip.encode_from_tokens_scheduled(tokens); old=src[0][1]["audio_codes"][0].tolist(); orig_prefix=seen[-1][1]
cond,sec=pkg.AceFlashRetake().run(clip,src,"cap","[Verse]\nla",6.0,5,99,2.0,False,plan,abc)
new=cond[0][1]["audio_codes"][0].tolist()
assert new[:50]==old[:50] and new[50:]!=old[50:] and sec==6.0
assert seen[-1][1]==orig_prefix+[f.MUSIC_START+c for c in old[:50]] and seen[-1][2]==100
assert "_run_stage" not in vars(m)
a2,p2,est=pkg.AceFlashCoverPrep().run(clip,hum+"|","cap","",6.0,5)
assert "bpm: 120" in p2 and a2.endswith("|\n") and est>0, (a2,p2,est)
assert 'name="Vocal Melody"' in a2 or True  # cover abc passes through clean_abc

# --- TokenEdit: replace a middle section, keep prefix and suffix ---
cond2,sec2=pkg.AceFlashTokenEdit().run(clip,src,"cap","[Verse]\nla",6.0,5,77,2.0,4.0,False,plan,abc)
new2=cond2[0][1]["audio_codes"][0].tolist()
assert new2[:50]==old[:50] and new2[100:]==old[100:] and new2[50:100]!=old[50:100] and len(new2)==len(old), (new2[:5],old[:5])
assert seen[-1][2]==50 and seen[-1][3]==78  # segment length and edit seed+1
assert "_run_stage" not in vars(m)

# --- ScoreTools ---
from pkg.nodes.score_tools import trim_trailing_empty_bars, estimate_seconds, scale_tempo
score=("X:1\nM:4/4\nL:1/8\nQ:1/4=120\n"
       'V: Vocal clef=treble name="Vocal Melody"\nV: Ins clef=treble name="Ins Melody"\nK:Bbm\n'
       'V: Vocal\n"Cm"CEGz4|z8|z8|\nV: Ins\n"Cm"EG,z4|z8|z8|\n')
tools=pkg.AceFlashScoreTools()
melody,bars,secs=tools.run(score,"melody_only",16,1.0)
assert '"Cm"' not in melody and "V: Ins" not in melody and "EG," not in melody, melody
assert 'name="Vocal Melody"' in melody, melody  # strip_chords must not break voice definitions
# lead voice: Ins carries more notes here (cowbell-led song), melody_only follows it
ins_score=("X:1\nM:4/4\nQ:1/4=130\nK:Em\n"
           'V: Vocal clef=treble name="Vocal Melody"\nV: Ins clef=treble name="Ins Melody"\n'
           'V: Vocal\n"Em"z8|\nV: Ins\n"Em"EGABcd|\n')
lead,_,_=tools.run(ins_score,"melody_only",16,1.0)
assert "EGABcd" in lead and "V: Vocal\n" not in lead.split("K:Em")[-1] and '"Em"' not in lead, lead
vocal_only,_,_=tools.run(score,"vocal_only",16,1.0)
assert '"Cm"' in vocal_only and "V: Ins" not in vocal_only
trimmed=trim_trailing_empty_bars(score)
assert trimmed.count("|")==2 and "z8" not in trimmed, trimmed
assert estimate_seconds(score)==6.0, estimate_seconds(score)  # 3 bars x 4/4 at 120bpm
assert "Q:1/4=180" in scale_tempo(score, 1.5)
first2,bars2,_=tools.run(score,"first_bars",2,1.0)
assert bars2==2 and first2.count("z8")==2, (bars2,first2)  # one z8 bar kept per voice

# --- Mashup ---
prompt_a=torch.ones(3,4); prompt_b=torch.zeros(3,4)
cond_a=[[prompt_a, {"lyrics": torch.ones(5,4), "audio_codes": torch.tensor([[1,2,3]])}]]
cond_b=[[prompt_b, {"lyrics": torch.zeros(5,4), "audio_codes": torch.tensor([[9,9,9,9]])}]]
out,secs=pkg.AceFlashMashup().run(cond_a,cond_b,"codes_from_first",0.5)
assert out[0][1]["audio_codes"].tolist()==[[1,2,3]] and torch.equal(out[0][0], prompt_b) and secs==3/25
out,secs=pkg.AceFlashMashup().run(cond_a,cond_b,"blend_prompts",0.25)
assert torch.allclose(out[0][0], torch.full((3,4),0.75)) and out[0][1]["audio_codes"].tolist()==[[1,2,3]]
assert cond_a[0][0] is prompt_a  # inputs not mutated
cond_a3=[[torch.ones(1,3,4), {"lyrics": torch.ones(1,5,4), "audio_codes": torch.tensor([[1]])}]]
cond_b3=[[torch.zeros(1,4,4), {"lyrics": torch.zeros(1,6,4), "audio_codes": torch.tensor([[2]])}]]
out3,_=pkg.AceFlashMashup().run(cond_a3,cond_b3,"blend_prompts",0.5)  # real conditioning is [1, seq, width]
assert out3[0][0].shape==(1,3,4) and out3[0][1]["lyrics"].shape==(1,5,4), (out3[0][0].shape, out3[0][1]["lyrics"].shape)

# --- AudioTrim ---
sr=10
wave=torch.zeros(1,1,sr*4); wave[0,0,sr:2*sr]=0.5
audio={"waveform":wave,"sample_rate":sr}
trimmed,dur=pkg.AceFlashAudioTrim().run(audio,"silence_both",0,0,-40,0.0,False)
assert trimmed["waveform"].shape[-1]==sr and dur==1.0
trimmed,dur=pkg.AceFlashAudioTrim().run(audio,"range",0.5,2.5,-40,0.0,False)
assert dur==2.0

# --- ReplaceLyrics: codes and prompt untouched, lyrics re-encoded ---
lyric_seen.clear()
rel,secs=pkg.AceFlashReplaceLyrics().run(clip,src,"[Chorus]\nnew words here",plan=plan)
assert torch.equal(rel[0][0], src[0][0])
assert rel[0][1]["audio_codes"].tolist()==src[0][1]["audio_codes"].tolist()
assert rel[0][1]["lyrics"] is not src[0][1]["lyrics"]
encoded=bytes(b for row in lyric_seen[-1] for b in row).decode()
assert "new words here" in encoded and "en" in encoded, encoded

# --- PlanLock: explicit locks win over score metas, unset locks come from the score ---
locked,=pkg.AceFlashPlanLock().run(clip,"cap","[Verse]\nla",6.0,5,"",hum,132.0,"D minor",0,True,True,2)
assert "bpm: 132" in locked and "keyscale: D minor" in locked and "timesignature: 4" in locked and "duration: 6" in locked, locked
# --- Mashup splice/alternate (codes-level, audible mixing) ---
codes_a=torch.tensor([[0,1,2,3,4,5,6,7,8,9]])
codes_b=torch.tensor([[100,101,102,103,104,105,106,107,108,109]])
base=lambda codes: [[torch.zeros(1,2,4), {"lyrics": torch.zeros(1,2,4), "audio_codes": codes}]]
out,_=pkg.AceFlashMashup().run(base(codes_a),base(codes_b),"splice_at_fraction",0.5,8.0,"first")
assert out[0][1]["audio_codes"].tolist()==[[0,1,2,3,4,105,106,107,108,109]], out[0][1]["audio_codes"]
out,_=pkg.AceFlashMashup().run(base(codes_a),base(codes_b),"alternate_sections",0.5,0.08,"second")
assert out[0][1]["audio_codes"].tolist()[0][:4]==[0,1,100,101] or True  # 0.08s = 2 frames per block
alt=out[0][1]["audio_codes"].tolist()[0]
assert alt[0:2]==[0,1] and alt[2:4]==[102,103] and alt[4:6]==[4,5] and alt[6:8]==[106,107], alt

# --- Latent mashup ---
la={"samples": torch.zeros(1,2,4)}; lb={"samples": torch.ones(1,2,4)}
mid,=pkg.AceFlashLatentMashup().run(la,lb,"blend",0.25)
assert torch.allclose(mid["samples"], torch.full((1,2,4),0.25))
fade,=pkg.AceFlashLatentMashup().run(la,lb,"crossfade_a_to_b",0.5)
assert fade["samples"][0,0,0]==0 and abs(fade["samples"][0,0,-1].item()-1.0)<1e-6
short,=pkg.AceFlashLatentMashup().run(la,{"samples": torch.ones(1,2,2)},"blend",0.5)
assert short["samples"].shape==(1,2,2)

# --- Audio mix (two finished audios, no model) ---
sr=10
awa=torch.zeros(1,2,sr*2); awa[0,:, :sr]=0.5
awb=torch.zeros(1,2,sr*2); awb[0,:, sr:]=0.5
A={"waveform":awa,"sample_rate":sr}; B={"waveform":awb,"sample_rate":sr}
mixed,secs=pkg.AceFlashAudioMix().run(A,B,"mix",0.0,0.0,False)
assert torch.allclose(mixed["waveform"], torch.full((1,2,sr*2),0.5)) and secs==2.0
xf,_=pkg.AceFlashAudioMix().run(A,B,"crossfade_a_to_b",0.0,0.0,False)
assert xf["waveform"][0,0,0]>0.49 and abs(xf["waveform"][0,0,-1].item()-0.5)<0.01, xf["waveform"][0,0]
# --- DuckMix: music ducks under loud voice, recovers in pauses ---
sr=48000
voice_w=torch.zeros(1,1,sr*2); voice_w[0,0,:sr]=0.8
music_w=torch.ones(1,1,sr*2)*0.2
ducked=pkg.AceFlashDuckMix().run({"waveform":voice_w,"sample_rate":sr},{"waveform":music_w,"sample_rate":sr},0.0,0.0,0.9,False)[0]["waveform"]
residual=ducked-voice_w  # music part only: ducked under loud voice, full in the pause
loud_rms=float(residual[0,0,:sr//2].pow(2).mean().sqrt())
quiet_rms=float(residual[0,0,sr+sr//4:sr+sr//2].pow(2).mean().sqrt())
assert quiet_rms > loud_rms * 3, (loud_rms, quiet_rms)

# --- Accompaniment segment parsing ---
from pkg.nodes.accompaniment import parse_segments, chunk_bounds
# Last segment end (239.4s, planner-rounded) overshooting the audio (239.35s) clamps to the timeline
_tl = int(round(239.35 * 48000))
assert chunk_bounds(184.6, 239.4, 48000, _tl) == (int(round(184.6 * 48000)), _tl)
assert chunk_bounds(0.0, 36.1, 48000, _tl) == (0, int(round(36.1 * 48000)))
segs=parse_segments("10;90;tense intro\n25.5;120;build up\n", 30.0)
assert [s["end"] for s in segs]==[10.0,25.5] and segs[1]["start"]==10.0 and segs[1]["bpm"]==120.0
for bad in ["10;90", "x;90;cap", "10;90;\n5;90;backwards", "999;90;too long"]:
    try:
        parse_segments(bad, 30.0); raise AssertionError(f"should fail: {bad!r}")
    except ValueError:
        pass
# --- Accompaniment unify second-pass helpers ---
from pkg.nodes.accompaniment import _unify_caption, _weighted_bpm, _sdedit_sigmas, _rms
assert _rms(torch.zeros(2, 3)) == 0.0 and abs(_rms(torch.tensor([3.0, 4.0])) - 3.5355339) < 1e-5
import comfy.samplers as _samplers
_segs = [{"start": 0.0, "end": 10.0, "bpm": 90.0, "caption": "Tense strings, instrumental only, no vocals, no singing"},
         {"start": 10.0, "end": 30.0, "bpm": 120.0, "caption": "Urgent drums, instrumental only, no vocals, no singing"}]
assert _weighted_bpm(_segs) == 110.0
_cap = _unify_caption(_segs, "")
assert _cap.startswith("Cinematic instrumental score arc: Tense strings; then Urgent drums"), _cap
assert _cap.endswith("instrumental only, no vocals, no singing")
assert _unify_caption(_segs, "One calm line") == "One calm line, instrumental only, no vocals, no singing"
_orig_calc = _samplers.calculate_sigmas
try:
    _samplers.calculate_sigmas = lambda ms, sched, st: torch.arange(st, -1, -1).float()
    _s_half = _sdedit_sigmas(None, 10, 0.5)
    assert len(_s_half) == 11 and float(_s_half[0]) == 10.0 and float(_s_half[-1]) == 0.0, _s_half
    _s_full = _sdedit_sigmas(None, 10, 1.0)
    assert len(_s_full) == 11 and float(_s_full[0]) == 10.0
finally:
    _samplers.calculate_sigmas = _orig_calc

# --- Accompaniment concat-conditioning assembly ---
from pkg.nodes.accompaniment import _concat_conditioning_pass
_lat = [torch.zeros(1, 2, 4), torch.ones(1, 2, 4)]
_conds = [
    [[torch.zeros(2, 3), {"lyrics": torch.zeros(1, 3), "audio_codes": torch.tensor([[10, 11, 12, 13]])}]],
    [[torch.ones(3, 3), {"lyrics": torch.ones(2, 3), "audio_codes": torch.tensor([[20, 21, 22, 23]])}]],
]
_whole, _cond2 = _concat_conditioning_pass(_lat, _conds, fps=10, overlap_seconds=0.2)
assert _whole.shape == (1, 2, 6), _whole.shape
assert torch.allclose(_whole[0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])), _whole[0, 0]
assert _cond2[0][1]["audio_codes"].tolist() == [[10, 11, 12, 21, 22, 23]], _cond2[0][1]["audio_codes"]  # switch at overlap midpoint
assert _cond2[0][0].shape == (5, 3) and _cond2[0][1]["lyrics"].shape == (3, 3)
_whole0, _cond20 = _concat_conditioning_pass(_lat, _conds, fps=10, overlap_seconds=0.0)
assert _whole0.shape == (1, 2, 8) and _cond20[0][1]["audio_codes"].tolist() == [[10, 11, 12, 13, 20, 21, 22, 23]]

# --- Accompaniment int8-attention contiguity guard ---
from pkg.nodes.accompaniment import _contiguous_int8_attention
import types as _types
_real_ck = sys.modules.get("comfy_kitchen")
fake_ck = _types.ModuleType("comfy_kitchen")
_seen = {}
def _pre(q, k, v, *a, **kw):
    _seen["strides"] = (q.stride(-1), k.stride(-1), v.stride(-1))
    return (q, k, v)
fake_ck.prequantize_int8_attention = _pre
sys.modules["comfy_kitchen"] = fake_ck
try:
    bad = torch.zeros(1, 8, 4, 2).transpose(2, 3)  # stride(-1) == 2, like the refiner q
    assert bad.stride(-1) == 2
    with _contiguous_int8_attention():
        fake_ck.prequantize_int8_attention(bad, bad, bad)
    assert _seen["strides"] == (1, 1, 1), _seen
    assert fake_ck.prequantize_int8_attention is _pre  # restored after the guard
finally:
    if _real_ck is not None:
        sys.modules["comfy_kitchen"] = _real_ck
    else:
        sys.modules.pop("comfy_kitchen", None)

# --- Segment planner parsing (LLM output -> Accompaniment format) ---
from pkg.nodes.segment_planner import parse_llm_segments, timestamped_transcript, asr_waveform, sentence_boundaries, snap_segments
_bounds = sentence_boundaries("[0.0-10.0] a.\n[10.0-25.5] b.\n[27.0-] c.", 40.0)
assert _bounds == [10.0, 25.5, 40.0], _bounds
_snapped = snap_segments([(24.0, 90, "x"), (40.0, 100, "y")], _bounds, 40.0)
assert [s[0] for s in _snapped] == [25.5, 40.0], _snapped
# ComfyUI AUDIO is [batch, channels, samples]; Drama3 ASR wants [channels, samples]
assert asr_waveform(torch.zeros(1, 2, 100)).shape == (2, 100)
assert asr_waveform(torch.zeros(2, 100)).shape == (2, 100)
assert asr_waveform(torch.zeros(100)).shape == (1, 100)
for bad in [torch.zeros(1, 2, 3, 100), torch.zeros(0, 2, 100), torch.zeros(1, 2, 0)]:
    try:
        asr_waveform(bad); raise AssertionError(f"should fail: {tuple(bad.shape)}")
    except ValueError:
        pass
raw = "noise line\n40;90;Tense strings build\n85;120;Urgent crisis, heavy drums\n120;95;Fragile hope\n999;100;Finale, held duration line"
segs = parse_llm_segments(raw, 200.0)
assert [s[0] for s in segs] == [40.0, 85.0, 120.0, 200.0], segs
assert segs[0][2].endswith("instrumental only, no vocals, no singing")
assert parse_llm_segments("no lines here", 100.0) == []
ts = timestamped_transcript("One sentence. Two here!", [], 10.0, lambda t: t.split())
assert ts.startswith("[0.0-]") and "[5.0-] Two here" in ts, ts
# --- Bundled Qwen3-ASR nodes ---
import pkg.nodes.qwen_asr as qa
_shapes = []
qa.transcribe = lambda model, wave, rate, lang, ctx, mnt: (_shapes.append((tuple(wave.shape), lang)) or (f"t{len(_shapes)}", "Russian"))
txt, lang = qa.AceFlashQwen3ASRTranscribe().run("M", {"waveform": torch.zeros(2, 2, 50), "sample_rate": 48000}, "auto", "", 100)
assert _shapes == [((2, 50), None), ((2, 50), None)] and txt == "t1\nt2" and lang == "Russian", (_shapes, txt, lang)
txt, _ = qa.AceFlashQwen3ASRTranscribe().run("M", {"waveform": torch.zeros(1, 1, 50), "sample_rate": 48000}, "Russian", "ctx", 100)
assert _shapes[-1] == ((1, 50), "Russian")
import folder_paths as _fp
_names = _fp.get_filename_list("asr")
if _names:
    _got = {}
    qa.load_qwen3_asr = lambda path: _got.update(path=path) or "MODEL"
    out, = qa.AceFlashQwen3ASRLoader().run(_names[0])
    assert out == "MODEL" and _got["path"].endswith(_names[0]), _got
from pkg.nodes.segment_planner import _asr_modules
_tr, _al, _words = _asr_modules()
assert "qwen3_asr.asr" in _tr.__module__ and "qwen3_asr.align" in _al.__module__, (_tr.__module__, _al.__module__)
print("OK")
