# usage: python3 video/audio/tools/make_music.py   (reads video/timing.json + video/audio/voice.wav, writes video/audio/music.wav)
from _common import *
# ---- Music: pad + soft pulse, 96 BPM
bpm=96; beat=60/bpm
tt=np.arange(N)/SR
chords=[[57,60,64],[53,57,60],[48,52,55],[55,59,62]]  # Am F C G
bar=4*beat
pad=np.zeros(N)
for bi in range(int(D/bar)+2):
    ch=chords[bi%4]; i0=int(bi*bar*SR); i1=min(N,int((bi+1)*bar*SR+0.8*SR))
    if i0>=N: break
    tl=np.arange(i1-i0)/SR; seg=np.zeros(len(tl))
    for m in ch:
        f=440*2**((m-69)/12)
        for dt in (-0.12,0,0.12):
            fd=f*2**(dt/12*0.2)
            seg+=signal.sawtooth(2*np.pi*fd*tl)
        seg+=2*np.sin(2*np.pi*f/2*tl)
    e=np.clip(tl/1.2,0,1)*np.clip((bar+0.8-tl)/0.8,0,1)
    pad[i0:i1]+=seg*e
pad=lp(pad,900,3); pad=norm(pad)
# soft pulse: low sine blip each beat
pulse=np.zeros(N)
for b in range(int(D/beat)):
    t=np.arange(int(0.35*SR))/SR; s=np.sin(2*np.pi*110*t)*np.exp(-t*9)
    s[:int(.005*SR)]*=np.linspace(0,1,int(.005*SR)); i=int(b*beat*SR); e=min(N,i+len(s)); pulse[i:e]+=s[:e-i]
pulse=norm(pulse)
# gain curves (linear), breakpoints from anchors
def curve(pts): 
    x=[p[0] for p in pts]; y=[10**(p[1]/20) for p in pts]; return np.interp(tt,x,y)
l4=A['l4']; l7=A['l7']; l8=A['l8']; l5=A['l5']; l6=A['l6']
padg=curve([(0,-60),(2,-6),(l4-1.5,-6),(l4-0.5,-30),(l4,-40),(l4+0.6,-8),(l5,-3),(l6-0.5,-4),(l6+2,-7),(l7-0.5,-7),(l7+0.8,0),(l8,-1),(l8+1.5,-8),(D-6,-6),(D-1.5,-12),(D,-60)])
pulg=curve([(0,-60),(0.4,-4),(l4-1.5,-4),(l4-0.5,-60),(l4+1,-60),(l6,-60),(l6+1,-8),(l7-0.5,-8),(l7,-60),(D,-60)])
music=pad*padg+0.35*pulse*pulg
music=np.stack([music,np.roll(music,int(0.011*SR))],1)  # slight width
# duck under speech
env=np.abs(voice); env=lp(env,6,1); env=env/env.max()
duck=1-0.55*np.clip(env*4,0,1)
music*= duck[:,None]
# level music: ~24 dB below voice RMS while talking
sp=np.abs(voice)>0.01*vpk
vr=np.sqrt(np.mean(voice[sp]**2)); mr=np.sqrt(np.mean(music[sp]**2))
music*=vr/mr*10**(-24/20)
# fade out
music*=np.clip((D-tt)/0.8,0,1)[:,None]
w24('music.wav',music)
print('music.wav written')
