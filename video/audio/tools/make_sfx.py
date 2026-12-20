# usage: python3 video/audio/tools/make_sfx.py   (reads video/timing.json + video/audio/voice.wav, writes video/audio/sfx.wav)
from _common import *
# ---- SFX (each normalised to peak, cue = index of peak)
def thump():
    t=t_(0.7); f=90*np.exp(-t*6)+40; ph=2*np.pi*np.cumsum(f)/SR
    s=np.sin(ph)*np.exp(-t*7); s[:int(.004*SR)]*=np.linspace(0,1,int(.004*SR)); return norm(s)
def tick():
    t=t_(0.18); s=np.sin(2*np.pi*1900*t)*np.exp(-t*45)+0.5*np.sin(2*np.pi*3800*t)*np.exp(-t*60)
    s[:int(.001*SR)]*=np.linspace(0,1,int(.001*SR)); return norm(s)
def whoosh(dur=0.9,peakfrac=0.6,rev=False):
    n=int(dur*SR); t=np.arange(n)/SR; x=rng.standard_normal(n)
    # sweeping band: lowpass cutoff rises
    out=np.zeros(n); blocks=40; bl=n//blocks
    for b in range(blocks):
        fc=300+3500*(b/blocks)**1.5
        sl=slice(b*bl,(b+1)*bl if b<blocks-1 else n)
        out[sl]=bp(x,max(150,fc*0.5),min(20000,fc*1.5))[sl]
    env=np.sin(np.pi*np.clip(t/dur,0,1))**2
    env=np.interp(t/dur,[0,peakfrac,1],[0,1,0])**1.5
    return norm(out*env),int(peakfrac*dur*SR)
def lowhit():
    t=t_(1.1); f=55*np.exp(-t*3)+35; ph=2*np.pi*np.cumsum(f)/SR
    s=np.sin(ph)*np.exp(-t*3.5)+0.15*lp(rng.standard_normal(len(t)),300)*np.exp(-t*12)
    s[:int(.003*SR)]*=np.linspace(0,1,int(.003*SR)); return norm(s)
def shimmer():
    t=t_(2.2); s=np.zeros(len(t))
    for k,f in enumerate([1318.5,1760,2093,2637,3520]):
        d=0.04*k; env=np.clip((t-d)/0.02,0,1)*np.exp(-(t-d).clip(0)*2.2)
        s+=np.sin(2*np.pi*f*t)*env/(1+0.3*k)
    return norm(s)
sfx=np.zeros(N)
g=10**(-18/20)*vpk   # peak 18 dB under voice peak
place(sfx,thump()*g*1.0,0.0)
place(sfx,tick()*g*0.8,A['pct766']+0.15)
w,pk=whoosh(); place(sfx,w*g*0.9,A['l4'],pk/SR)
place(sfx,tick()*g*0.8,A['pct798']+0.15)
w,pk=whoosh(0.8,0.65); place(sfx,w*g*0.9,A['checked']-0.1,pk/SR)
place(sfx,lowhit()*g*1.0,A['forehead'])
place(sfx,tick()*g*0.8,A['pct766b']+0.15)
place(sfx,shimmer()*g*0.85,A['l7']+0.2)
sst=np.stack([sfx,sfx],1); w24('sfx.wav',sst)
print('sfx.wav written')
