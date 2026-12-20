# usage: python3 video/audio/tools/mix.py   (run make_sfx.py and make_music.py first; writes voice_timeline.wav and mix.wav, 48 kHz stereo 24-bit, about -14 LUFS)
from _common import *
vst=np.stack([voice,voice],1); w24('voice_timeline.wav',vst)
def rd(fn):
    r,x=wavfile.read(fn); assert r==SR
    return x/2147483648.0 if x.dtype==np.int32 else x.astype(float)
m=rd('music.wav'); sf_=rd('sfx.wav')
if m.dtype!=float: m=m.astype(float)
mix=vst+m+sf_
wavfile.write('/tmp/_mix_raw.wav',SR,mix.astype(np.float32))
subprocess.run(['ffmpeg','-y','-loglevel','error','-i','/tmp/_mix_raw.wav','-af','volume=5.3dB,alimiter=limit=0.84:attack=5:release=80:level=0','-ar','48000','-c:a','pcm_s24le','-t',str(D),'mix.wav'],check=True)
os.remove('/tmp/_mix_raw.wav')
print('mix.wav written')
