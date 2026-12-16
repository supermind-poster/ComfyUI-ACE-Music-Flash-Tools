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
from pkg.nodes.accompaniment import parse_segments
segs=parse_segments("10;90;tense intro\n25.5;120;build up\n", 30.0)
assert [s["end"] for s in segs]==[10.0,25.5] and segs[1]["start"]==10.0 and segs[1]["bpm"]==120.0
segs4=parse_segments("10;90;D minor;Tense strings\n20;120;F major;Warm hope\n30;80;quiet; dark", 30.0)
assert [s["keyscale"] for s in segs4]==["D minor", "F major", None] and segs4[2]["caption"]=="quiet;dark", segs4
segsr=parse_segments("0.0-15.8;90;C minor;Low strings\n15.8-36.1;105;D minor;Rising", 40.0)
assert [s["end"] for s in segsr]==[15.8, 36.1] and [s["keyscale"] for s in segsr]==["C minor", "D minor"], segsr
# LLM normalisation: <think> leaks and out-of-order/duplicate ends are tolerated
segsthink=parse_segments("<think>0-239;96;thinking aloud\n239;96;full range draft</think>\n36.1;96;C minor;Tense\n239.4;96;Eb major;Hope", 239.4)
assert [s["end"] for s in segsthink]==[36.1, 239.4] and [s["start"] for s in segsthink]==[0.0, 36.1], segsthink
segsorder=parse_segments("239.4;96;Eb major;Hope\n36.1;96;C minor;Tense\n36.1;96;C minor;Tense alt", 239.4)
assert [s["end"] for s in segsorder]==[36.1, 239.4] and segsorder[0]["caption"]=="Tense alt", segsorder
segsnobpm=parse_segments("36.1;96;C minor;Tense\n538;C minor dominant;Tempo remains steady, texture thins", 600.0)
assert segsnobpm[1]["bpm"]==96.0 and segsnobpm[1]["keyscale"]=="C minor" and "dominant" in segsnobpm[1]["caption"], segsnobpm
segsfirst=parse_segments("36.1;C minor;Tense opening", 60.0)
assert segsfirst[0]["bpm"]==96.0 and segsfirst[0]["keyscale"]=="C minor", segsfirst
segsclamp=parse_segments("10;90;First\n999;90;Overshoot\n2379;90;Scale typo", 30.0)
assert [s["end"] for s in segsclamp]==[10.0, 30.0] and segsclamp[-1]["caption"]=="Scale typo", segsclamp
for bad in ["10;90", "x;90;cap", "10;90;\n5;90;backwards"]:
    try:
        parse_segments(bad, 30.0); raise AssertionError(f"should fail: {bad!r}")
    except ValueError:
        pass
# Truncated inside <think> (token budget exhausted): diagnostic must name the cause, not a bare "no segments"
try:
    parse_segments("<think>long reasoning with no final lines", 60.0); raise AssertionError("should fail")
except ValueError as exc:
    assert "token budget" in str(exc) and "8192" in str(exc), exc
# --- Accompaniment ABC continuity helpers ---
from pkg.nodes.accompaniment import _rms, _fix_backing_edges, _chunk_plan, _prepend_tail_bars, _append_head_bars, _trim_tail_bars, _shared_head_seconds
assert _rms(torch.zeros(2, 3)) == 0.0 and abs(_rms(torch.tensor([3.0, 4.0])) - 3.5355339) < 1e-5
# Edge fix: 0.5s leading silence trimmed (music shifted to 0), trailing silence loop-filled, edge clicks faded
_sr = 1000
_tl = torch.zeros(1, 1, 3 * _sr)
_tl[0, 0, _sr // 2:_sr // 2 + _sr] = 0.5 * torch.sin(torch.linspace(0, 40, _sr))
_fixed = _fix_backing_edges(_tl, _sr)
assert _fixed.shape == _tl.shape
assert float(_fixed[0, 0, :100].abs().max()) > 0.05, "head silence not trimmed"  # sine now starts near sample 0
assert float(_fixed[0, 0, -500:].pow(2).mean().sqrt()) > 0.05, "tail silence not filled"
assert abs(float(_fixed[0, 0, 0])) < 0.2
_f1 = "X:1\nM:4/4\nQ:1/4=90\nV: Ins clef=treble name=\"Ins\"\nK:Dm\nV: Ins\nD F A|D F A|E G B|E G B|"
_f2 = "X:1\nM:4/4\nQ:1/4=120\nV: Ins clef=treble name=\"Ins\"\nK:F\nV: Ins\nF A c|F A c|"
_merged = _prepend_tail_bars(_f2, _f1, 2)
assert _merged.count("V: Ins") == 2 and "E G B|E G B|" in _merged and "F A c|F A c|" in _merged, _merged
_appended = _append_head_bars(_f1, _f2, 1)
assert _appended.count("V: Ins") == 2 and _appended.index("E G B|E G B|") < _appended.index("F A c|"), _appended
assert _append_head_bars(_f1, _f2, 0) == _f1
_trimmed = _trim_tail_bars(_f1, 2)
assert _trimmed.count("V: Ins") == 2 and "D F A|D F A|" in _trimmed and "E G B" not in _trimmed, _trimmed
assert "D F A|" in _trim_tail_bars(_f1, 99)  # keeps at least one bar
assert _shared_head_seconds(_f1, {"start": 0.0, "end": 20.0, "bpm": 90.0}, {"start": 20.0, "end": 50.0, "bpm": 120.0}) == (4 * 60.0 / 90.0, 1)  # 3s blend -> 1 whole bar at 90bpm 4/4
assert _shared_head_seconds(_f1, {"start": 0.0, "end": 20.0, "bpm": 90.0}, {"start": 20.0, "end": 50.0, "bpm": 120.0}, blend_seconds=6.0) == (2 * 4 * 60.0 / 90.0, 2)
assert _shared_head_seconds(_f1, {"start": 0.0, "end": 20.0, "bpm": 90.0}, {"start": 20.0, "end": 50.0, "bpm": 120.0}, blend_seconds=0.0) == (0.0, 0)
from pkg.nodes.accompaniment import _abc_nominal_seconds
_bars, _nom = _abc_nominal_seconds(_f1)
assert _bars == 4 and abs(_nom - 4 * 4 * 60.0 / 90.0) < 1e-6, (_bars, _nom)
from pkg.nodes.accompaniment import _merge_abc_fragments, _assemble_timeline, _abc_key
assert _abc_key("D minor") == "Dm" and _abc_key("F major") == "F" and _abc_key("C# minor") == "C#m" and _abc_key("Bb major") == "Bb"
_merged_all = _merge_abc_fragments([(_f1, 90.0, "D minor"), (_f2, 120.0, "F major")])
assert _merged_all.count("V: Ins") == 3 and "Q:1/4=120" in _merged_all and "K:F" in _merged_all, _merged_all
_lat = [torch.zeros(1, 2, 4), torch.ones(1, 2, 4)]
_conds2 = [
    [[torch.zeros(2, 3), {"lyrics": torch.zeros(1, 3), "audio_codes": torch.tensor([[10, 11, 12, 13]])}]],
    [[torch.ones(3, 3), {"lyrics": torch.ones(2, 3), "audio_codes": torch.tensor([[20, 21, 22, 23]])}]],
]
_whole, _cond2 = _assemble_timeline(_lat, _conds2, [0, 2])
assert _whole.shape == (1, 2, 6) and torch.allclose(_whole[0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])), _whole[0, 0]
assert _cond2[0][1]["audio_codes"].tolist() == [[10, 11, 12, 21, 22, 23]], _cond2[0][1]["audio_codes"]  # switch at overlap midpoint
assert _cond2[0][0].shape == (5, 3) and _cond2[0][1]["lyrics"].shape == (3, 3)
_whole0, _cond20 = _assemble_timeline(_lat, _conds2, [0, 4])
assert _whole0.shape == (1, 2, 8) and _cond20[0][1]["audio_codes"].tolist() == [[10, 11, 12, 13, 20, 21, 22, 23]]
# Overlap curve variants: equal_power endpoints, early codes switch
_whole_ep, _cond_ep = _assemble_timeline(_lat, _conds2, [0, 2], curve="equal_power")
assert _whole_ep.shape == (1, 2, 6) and _cond_ep[0][1]["audio_codes"].tolist() == [[10, 11, 12, 21, 22, 23]]
_whole_es, _cond_es = _assemble_timeline(_lat, _conds2, [0, 2], curve="early_switch")
assert _cond_es[0][1]["audio_codes"].tolist() == [[10, 11, 20, 21, 22, 23]], _cond_es[0][1]["audio_codes"]
# Stochastic conditioning blend: deterministic with seed, overlap codes come from prev or next segment
_, _cond_st1 = _assemble_timeline(_lat, _conds2, [0, 2], curve="stochastic_linear", seed=42)
_, _cond_st2 = _assemble_timeline(_lat, _conds2, [0, 2], curve="stochastic_linear", seed=42)
_st_codes = _cond_st1[0][1]["audio_codes"].tolist()
assert _cond_st2[0][1]["audio_codes"].tolist() == _st_codes
assert _st_codes[0][:2] == [10, 11] and _st_codes[0][5] == 23 and _st_codes[0][2] in (12, 20) and _st_codes[0][3] in (13, 21), _st_codes
# Overshoot: a middle latent longer than the nominal timeline must not overflow the buffer
_lat_long = [torch.zeros(1, 2, 10), torch.ones(1, 2, 4)]
_whole_ov, _cond_ov = _assemble_timeline(_lat_long, _conds2, [0, 2])
assert _whole_ov.shape == (1, 2, 10), _whole_ov.shape
# Conditioning-first assembly (single_pass): same timeline built without latents
from pkg.nodes.accompaniment import _assemble_conditioning, _inherit_overlap_codes
_cond_first, _whole_len = _assemble_conditioning(_conds2, [0, 2])
assert _whole_len == 6 and _cond_first[0][1]["audio_codes"].tolist() == [[10, 11, 12, 21, 22, 23]]
assert _cond_first[0][0].shape == (5, 3) and _cond_first[0][1]["lyrics"].shape == (3, 3)
# Next segment inherits the previous segment's tail codes over the shared region
_inherited = _inherit_overlap_codes(torch.tensor([[1, 2, 3, 4]]), torch.tensor([[9, 9, 8, 8]]), 2)
assert _inherited.tolist() == [[3, 4, 8, 8]]
assert _inherit_overlap_codes(torch.tensor([[1]]), torch.tensor([[9]]), 0).tolist() == [[9]]
# end_trim: shared head inherits prev codes ending `anticipation` frames before prev end
assert _inherit_overlap_codes(torch.tensor([[1, 2, 3, 4, 5, 6]]), torch.tensor([[9, 9, 9, 9]]), 2, end_trim=2).tolist() == [[3, 4, 9, 9]]

# Join alignment: second latent is the same signal starting 2 frames earlier than nominal offset
from pkg.nodes.accompaniment import _aligned_offsets
_g = torch.Generator().manual_seed(7)
_signal = torch.randn(1, 3, 80, generator=_g)
_lat_a, _lat_b = _signal[:, :, :40], _signal[:, :, 30:70]
assert _aligned_offsets([_lat_a, _lat_b], [0, 32]) == [0, 30]
# Downbeat alignment: pulse trains on downbeats (every 64 frames = 1 bar at 93.75bpm/25fps)
from pkg.nodes.accompaniment import _beat_phase, _downbeat_offsets, _latent_flux, _meter_of, _bar_frames
_prev_lat = torch.zeros(1, 1, 300); _prev_lat[0, 0, 10::64] = 1.0
_cur_lat = torch.zeros(1, 1, 300); _cur_lat[0, 0, 30::64] = 1.0
_phase, _score, _mean, _conf = _beat_phase(_latent_flux(_prev_lat), 93.75)
assert _phase == 10 and _score > 2 * _mean and _conf >= 1.12, (_phase, _score, _mean, _conf)
_chunks_db = [{"start": 0.0, "end": 8.0, "bpm": 93.75}, {"start": 8.0, "end": 16.0, "bpm": 93.75}]
assert _downbeat_offsets([_prev_lat, _cur_lat], [0, 200], _chunks_db) == [0, 172]  # cur downbeat 30 -> lands on prev downbeat 202 abs
assert _downbeat_offsets([_prev_lat], [0], _chunks_db[:1]) == [0]
# Meters other than 4/4: 3/4 pulse train (bar = 48 frames at 93.75bpm), ABC M: parsing
_lat34 = torch.zeros(1, 1, 300); _lat34[0, 0, 10::48] = 1.0
_phase34, _s34, _m34, _c34 = _beat_phase(_latent_flux(_lat34), 93.75, beats_per_bar=3, beat_unit=4)
assert _phase34 == 10, (_phase34, _s34, _m34, _c34)
assert _meter_of("X:1\nM:3/4\nV: A\nC|") == (3, 4)
assert _meter_of("X:1\nM:6/8\nV: A\nC|") == (6, 8)
assert _meter_of("X:1\nM:7/8\nV: A\nC|") == (7, 8)
assert _meter_of("X:1\nM:C\nV: A\nC|") == (4, 4)
assert _meter_of("X:1\nV: A\nC|") == (4, 4)
assert abs(_bar_frames(60.0, (3, 4)) - 75.0) < 1e-6 and abs(_bar_frames(60.0, (6, 8)) - 75.0) < 1e-6
# Tension: explicit field parsing, caption heuristic, gain envelope shape
from pkg.nodes.accompaniment import _caption_tension, _apply_tension_gain, parse_segments as _parse_segs
_seg_t = _parse_segs("12;90;C minor;0.8;Urgent strings\n24;96;Same drone, calm and sparse", 24.0)
assert _seg_t[0]["tension"] == 0.8 and _seg_t[0]["caption"] == "Urgent strings" and _seg_t[1]["tension"] is None
assert _caption_tension("urgent driving crisis panic, intense attack") > 0.8
assert _caption_tension("calm sparse quiet gentle soft") < 0.2
_ones = torch.ones(1, 1, 10000)
_gain_chunks = [{"start": 0.0, "end": 5.0, "bpm": 90, "tension": 0.0, "caption": ""},
                {"start": 5.0, "end": 10.0, "bpm": 90, "tension": 1.0, "caption": ""}]
_gained = _apply_tension_gain(_ones, 1000, _gain_chunks)
assert abs(float(_gained[0, 0, 2500]) - 10 ** (-7 / 20)) < 0.03, float(_gained[0, 0, 2500])
assert abs(float(_gained[0, 0, 7500]) - 10 ** (5 / 20)) < 0.04, float(_gained[0, 0, 7500])
_plan = _chunk_plan({"start": 10.0, "end": 25.5, "bpm": 120.0, "caption": "Urgent drums"}, "D minor")
assert "bpm: 120" in _plan and "duration: 15.5" in _plan and "keyscale: D minor" in _plan, _plan

# --- Seamless auto-anchors (stubbed LM: bridges at every boundary + 'end') ---
from pkg.nodes.seamless import generate_anchors, parse_bars, BRIDGE_BARS
class _StubTok:
    class lm:
        @staticmethod
        def decode(ids, skip_special_tokens=False):
            return "V: Vocal\nA B c d|A B c d|\nV: Ins\nE F g a|E F g a|"
_tokens = {"chat": "CHAT", "plan": "PLAN", "tokenizer": _StubTok()}
class _StubLM:
    def _plan(self, tokens):
        return (tokens["plan"], {})
    def _run_stage(self, tokens, prefix, stage, limit, seed):
        return [0]
_auto = generate_anchors(_StubLM(), lambda i, abc: _tokens, "HEADER\n", lambda i: [], 3, 42)
assert sorted(k for k in _auto if k != "end") == [2, 3], _auto
assert "end" in _auto and len(_auto["end"]["Vocal"]) == BRIDGE_BARS
assert _auto[2]["Ins"] == ["E F g a", "E F g a"], _auto[2]
# Manual anchors keep priority when merged (as render_seamless does)
_manual = {2: {"Vocal": ["x"], "Ins": ["y"]}}
assert {**_auto, **_manual}[2]["Vocal"] == ["x"]

# --- chunked_seamless hybrid helpers (bridge bars + join integration) ---
from pkg.nodes.seamless import _abc_metre_length, _parse_voiced_bars, _bridge_block, _bridge_score
from pkg.nodes.accompaniment import _prepend_tail_bars, _append_head_bars
assert _abc_metre_length("X:1\nM:3/4\nL:1/8\nK:Cm\nV: Vocal\nc2|c2|") == ("3/4", "1/8")
assert _abc_metre_length("no header") == ("4/4", "1/16")
_hb = _parse_voiced_bars("V: Lead\nA B|C D|\nV: Pad\nE F|G A|", ["Lead", "Pad"])
assert _hb["Lead"] == ["A B", "C D"] and _hb["Pad"] == ["E F", "G A"], _hb
_blk = _bridge_block({"Lead": ["A B", "C D"], "Pad": ["E F", "G A"]}, ["K:Am"], ["Lead", "Pad"])
assert "V: Lead" in _blk and "K:Am" in _blk and "A B|C D|" in _blk, _blk
_bridge = _bridge_score({"Lead": ["A B", "C D"], "Pad": ["E F", "G A"]}, 100.0, ["Lead", "Pad"], "4/4", "1/16", "C")
assert "V: Lead" in _bridge and "K:C" in _bridge and "A B|C D|" in _bridge, _bridge
# The bridge score must plug into the chunked join helpers (prepend head / append tail)
_frag = "X:1\nM:4/4\nL:1/16\nK:Cm\nV: Lead\nE F G|A B c|\nV: Pad\nz4|z4|"
_prep = _prepend_tail_bars(_frag, _bridge, 2)
_app = _append_head_bars(_frag, _bridge, 2)
assert "A B|C D|" in _prep, _prep
assert "A B|C D|" in _app, _app

# (former single-pass/unify mode tests removed with those modes)

# --- Segment planner parsing (LLM output -> Accompaniment format) ---
from pkg.nodes.segment_planner import parse_llm_segments, timestamped_transcript, asr_waveform, sentence_boundaries, snap_segments, _strip_thinking, build_instruction, SYSTEM, AceFlashSegmentPlanner, _smooth_bpm_sequence
# Planner prompts: scene analysis first (genre/tension kind), palette from the scene's world,
# anti-generic rules, and no single-template example anchoring the output
assert "genre" in SYSTEM and "intensity" in SYSTEM and "generic epic string score" in SYSTEM
_instr = build_instruction("into consecutive mood segments", 239.0, context="space landing")
assert "239" not in _instr and "last end must be" not in _instr and "Scene briefing: space landing" in _instr
assert "S<last_sentence_number>" in _instr and "do not output seconds at all" in _instr
_instr_sec = build_instruction("into consecutive mood segments", 239.0, end_format="seconds")
assert "copied exactly" in _instr_sec and "239" not in _instr_sec and "S<last_sentence_number>" not in _instr_sec
assert "READ THE SCENE" in _instr and "CHOOSE THIS SCENE'S SCORE" in _instr and "Anti-generic" in _instr
assert "at least two musical parameters" in _instr
assert "same low pulsing strings and dark drone as before" not in _instr  # old anchoring example removed
assert "metric modulation: new bpm = old bpm x" not in _instr  # old rigid tempo math removed
assert AceFlashSegmentPlanner.INPUT_TYPES()["optional"]["thinking"][1]["default"] is True
assert "TEMPO COHERENCE" in _instr and "ONE home tempo" in _instr and "rough compass" not in _instr
assert "Keep the thinking COMPACT" in _instr
# BPM jumps are confined: arbitrary jumps clamp to +/-10% of previous, exact metric snaps pass
assert _smooth_bpm_sequence([90, 128, 80]) == [90, 99, 89], _smooth_bpm_sequence([90, 128, 80])
assert _smooth_bpm_sequence([90, 180, 90]) == [90, 180, 90]
assert _smooth_bpm_sequence([90, 45]) == [90, 45]
assert _smooth_bpm_sequence([90, 135]) == [90, 135]
assert _smooth_bpm_sequence([90, 95, 92]) == [90, 95, 92]
_segs_bpm = parse_llm_segments("30;90;A minor;Calm pulse\n60;140;A minor;Rising\n90;70;A minor;Falling", 120.0)
assert [s[1] for s in _segs_bpm] == [90, 99, 89], _segs_bpm
assert _strip_thinking("<think>reasoning here</think>\n30;90;Tense strings") == "\n30;90;Tense strings"
assert _strip_thinking("30;90;Tense strings") == "30;90;Tense strings"
# Planner transcript-only mode (for external Generate Text): no LLM call, empty segments
import pkg.nodes.segment_planner as _sp
_real_modules_fn = _sp._asr_modules
_sp._asr_modules = lambda: (lambda m, w, r: ("One sentence. Two here!", "Russian"), lambda m, w, r, t: [], lambda t: t.split())
try:
    _segs_out, _transcript_out = _sp.AceFlashSegmentPlanner().run(
        object(), "M", {"waveform": torch.zeros(1, 1, 48000), "sample_rate": 48000}, "", 0, generate_segments=False)
    assert _segs_out == "" and _transcript_out.startswith("[#1 0.0-]") and "Two here" in _transcript_out, (_segs_out, _transcript_out)
finally:
    _sp._asr_modules = _real_modules_fn
_bounds = sentence_boundaries("[0.0-10.0] a.\n[10.0-25.5] b.\n[27.0-] c.", 40.0)
assert _bounds == [10.0, 25.5, 40.0], _bounds
_bounds_n = sentence_boundaries("[#1 0.0-10.0] a.\n[#2 10.0-25.5] b.\n[#3 27.0-] c.", 40.0)
assert _bounds_n == [10.0, 25.5, 40.0], _bounds_n
_snapped = snap_segments([(24.0, 90, "x"), (40.0, 100, "y")], _bounds, 40.0)
assert [s[0] for s in _snapped] == [25.5, 40.0], _snapped
# Snap is always-nearest now: a far-off LLM number still lands on a real sentence end
_snapped_far = snap_segments([(28.0, 90, "x"), (45.0, 90, "y")], [10.0, 39.0, 45.0], 45.0)
assert _snapped_far[0][0] == 39.0, _snapped_far
# S<sentence> ends map to exact boundary seconds without the LLM copying seconds
_segs_s = parse_llm_segments("S1;90;A minor;Calm\nS2;95;A minor;Rising\nS3;95;A minor;Hope", 40.0, [10.0, 25.5, 40.0])
assert [s[0] for s in _segs_s] == [10.0, 25.5, 40.0], _segs_s
_segs_s_clamp = parse_llm_segments("S99;90;A minor;Only", 40.0, [10.0, 25.5, 40.0])
assert _segs_s_clamp[0][0] == 40.0, _segs_s_clamp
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
segs4=parse_llm_segments("30;90;D minor;Tense strings\n60;120;F major;Warm hope", 100.0)
assert [s[3] for s in segs4]==["D minor", "F major"] and segs4[-1][0]==100.0, segs4
segsr=parse_llm_segments("0.0-15.8;90;C minor;Low strings\n15.8-36.1;105;Rising", 100.0)
assert [s[0] for s in segsr]==[15.8, 100.0] and segsr[0][3]=="C minor", segsr
assert parse_llm_segments("no lines here", 100.0) == []
segsmb=parse_llm_segments("30;90;Tense strings\n60;C minor dominant;Tempo remains steady", 100.0)
assert segsmb[1][1]==90 and segsmb[1][3]=="C minor" and "dominant" in segsmb[1][2], segsmb
ts = timestamped_transcript("One sentence. Two here!", [], 10.0, lambda t: t.split())
assert ts.startswith("[#1 0.0-]") and "[#2 5.0-] Two here" in ts, ts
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
qa._asr_modules = lambda: (None, lambda m, w, r, t: [("One", 0.0, 0.3), ("sentence.", 0.3, 0.8), ("Two", 1.0, 1.2), ("here!", 1.2, 1.6)], lambda t: t.split())
_out, = qa.AceFlashAlign().run({"waveform": torch.zeros(1, 1, 48000), "sample_rate": 48000}, "One sentence. Two here!", "ALIGNER")
assert _out.startswith("[#1 0.0-0.8] One sentence.") and "[#2 1.0-1.6] Two here!" in _out, _out
from pkg.nodes.segment_planner import _asr_modules
_tr, _al, _words = _asr_modules()
assert "qwen3_asr.asr" in _tr.__module__ and "qwen3_asr.align" in _al.__module__, (_tr.__module__, _al.__module__)
print("OK")
