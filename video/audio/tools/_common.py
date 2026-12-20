import json,numpy as np
from scipy.io import wavfile
from scipy import signal
SR=48000
import subprocess
def w24(fn,x):
    wavfile.write(fn,SR,x.astype(np.float32))
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',fn,'-c:a','pcm_s24le',fn+'.t.wav']); import os; os.replace(fn+'.t.wav',fn)
import os
HERE=os.path.dirname(os.path.abspath(__file__)); AUD=os.path.dirname(HERE); os.chdir(AUD)
T=json.load(open('../timing.json')); A=T['anchors']; D=T['duration']; N=int(round(D*SR))
rng=np.random.default_rng(7)
sr,v=wavfile.read('voice.wav'); v=v/ (32768.0 if v.dtype==np.int16 else 1.0) if v.dtype==np.int16 else v.astype(float)
if v.ndim>1: v=v.mean(1)
assert sr==SR
voice=np.zeros(N); o=int(0.5*SR); n=min(len(v),N-o); voice[o:o+n]=v[:n]
vpk=np.abs(voice).max()
def t_(x): return np.arange(int(x*SR))/SR
def place(buf,sig,t0,peak_at=0.0):
    i=int(round((t0-peak_at)*SR)); 
    if i<0: sig=sig[-i:]; i=0
    e=min(N,i+len(sig)); buf[i:e]+=sig[:e-i]
def lp(x,f,o=2): return signal.sosfilt(signal.butter(o,f,'low',fs=SR,output='sos'),x)
def bp(x,a,b,o=2): return signal.sosfilt(signal.butter(o,[a,b],'band',fs=SR,output='sos'),x)
def norm(x): return x/np.abs(x).max()
