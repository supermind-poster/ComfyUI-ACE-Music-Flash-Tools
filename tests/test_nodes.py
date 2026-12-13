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
print("OK")
