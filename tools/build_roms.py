import sys; sys.path.insert(0,'tools')
from resynth import *
import numpy as np, soundfile as sf, scipy.signal as ss, struct
L='refs/lm1/'; D='refs/linndrum/'; V='refs/linn9000.wav'
P=lambda n: L+[f for f in os.listdir(L) if n in f][0]
on=[0.01,2.13,4.31,6.5,8.7,10.86,13.04,15.23,17.41,19.64,21.82,23.95,26.13,28.33,30.5,32.7,34.88,37.05,39.23,43.7]
lab=['Bass','Snare','Sidestick','Tom1','Tom2','Ride1','Tom3','Tom4','Ride2','Crash1','Crash2','HiConga','LoConga','Cowbell','Claps','Tambourine','Cabasa','HiHat','HiHatDecay']
def v9(name): i=lab.index(name); return (V,on[i]-0.03,on[i+1]-0.05)
BASS,SNARE,SIDE,HH,TH,TM,TL,RIDE,CRASH,CAB,TAMB,CGH,CGL,COW,CLAP=range(15)
# (engine, voice, variant): (source, maxlen, extra)
M={
 (0,BASS,0):('refs/75842__rossf__lm1-kick_1.wav',1.0,None),(0,SNARE,0):(P('snare'),1.0,None),(0,SIDE,0):(P('rim'),1.0,None),
 (0,HH,0):(P('hat-open'),1.2,None),(0,TH,0):(P('tom-high'),1.5,None),(0,TM,0):(P('tom-high'),1.5,('slow',1.22)),
 (0,TL,0):(P('tom-low'),1.5,None),(0,RIDE,0):(P('ride'),2.4,None),(0,CRASH,0):(D+'crash.wav',2.0,('lp',9000)),
 (0,CAB,0):(P('cabasa'),1.0,None),(0,TAMB,0):(P('tambourine'),1.0,None),(0,CGH,0):(P('conga-high'),1.0,None),
 (0,CGL,0):(P('conga-low'),1.0,None),(0,COW,0):(P('cowbell'),1.0,None),(0,CLAP,0):(P('clap'),1.0,None),
 (1,BASS,0):('refs/linndrum_bd_sd_clap.wav',2.93,3.42,1.0),(1,SNARE,0):('refs/linndrum_bd_sd_clap.wav',6.42,6.92,1.0,('hp',90)),(1,SIDE,0):(D+'sst.wav',1.0,None),
 (1,HH,0):(D+'chhl.wav',1.2,None),(1,TH,0):(D+'tomh.wav',1.5,None),(1,TM,0):(D+'tom.wav',1.5,None),
 (1,TL,0):(D+'toml.wav',1.5,None),(1,RIDE,0):(D+'ride.wav',2.4,None),(1,CRASH,0):(D+'crash.wav',2.4,None),
 (1,BASS,1):('refs/linn-synthetic-kick-a-sharp-key-41-Lsa.wav',1.0,None),(1,SNARE,1):(D+'sd.wav',1.0,None),(1,CLAP,1):(D+'clap.wav',1.0,None),
 (1,CAB,0):(D+'cabasa.wav',1.0,None),(1,TAMB,0):(D+'tamb.wav',1.0,None),(1,CGH,0):(D+'congah.wav',1.0,None),
 (1,CGL,0):(D+'congal.wav',1.0,None),(1,COW,0):(D+'cowb.wav',1.0,None),(1,CLAP,0):('refs/linndrum_bd_sd_clap.wav',5.42,5.92,1.0,('hp',90)),
 (2,BASS,0):('refs/linn-synthetic-kick-a-sharp-key-41-Lsa.wav',1.0,('slow',1.12)),(2,SNARE,0):v9('Snare')+(1.0,),(2,SIDE,0):v9('Sidestick')+(1.0,),
 (2,HH,0):v9('HiHatDecay')+(1.4,),(2,TH,0):v9('Tom1')+(1.5,),(2,TM,0):v9('Tom2')+(1.5,),(2,TL,0):v9('Tom3')+(1.5,),
 (2,RIDE,0):v9('Ride1')+(2.4,),(2,RIDE,1):v9('Ride2')+(2.4,),(2,CRASH,0):v9('Crash1')+(2.4,),(2,CRASH,1):v9('Crash2')+(2.4,),
 (2,CAB,0):v9('Cabasa')+(1.0,),(2,TAMB,0):v9('Tambourine')+(1.0,),(2,CGH,0):v9('HiConga')+(1.0,),(2,CGL,0):v9('LoConga')+(1.0,),
 (2,COW,0):v9('Cowbell')+(1.0,),(2,CLAP,0):v9('Claps')+(1.0,),
}
out={}; rep=[]
for key,spec in M.items():
    if len(spec)==3 and not isinstance(spec[1],float): pass
    if isinstance(spec[1],float) and len(spec) in (4,5):   # video segment
        path,t0,t1,ml=spec[:4]; x=load(path,t0,t1); extra=spec[4] if len(spec)==5 else None
    else:
        path,ml,extra=spec; x=load(path)
    if extra and extra[0]=='hp': x=ss.sosfiltfilt(ss.butter(4,extra[1],'hp',fs=SR,output='sos'),x)
    if extra and extra[0]=='lp': x=ss.sosfilt(ss.butter(4,extra[1],'lp',fs=SR,output='sos'),x)
    if extra and extra[0]=='slow': x=ss.resample(x,int(len(x)*extra[1]))
    x=trim(x,ml); x=x/np.abs(x).max()
    y,nt=resynth(x,seed=hash(key)%100000,tonal=key[1] in (0,4,5,6,11,12),body=(30,220) if key[1]==0 else None,gate=not (key[1]==0 and key[0] in (0,1)))
    y=finish(y)
    d=logmel_dist(x,y)
    out[key]=y; rep.append((key,len(y)/SR,nt,d))
    sf.write(f'tools/newroms/ref_{key[0]}_{key[1]}_{key[2]}.wav',x*0.5,SR)
# loudness match
Ls={k:loudness(y) for k,y in out.items()}; pks={k:np.abs(y).max() for k,y in out.items()}
tgt=min(0.97*Ls[k]/pks[k] for k in out)
print('target loudness',tgt, 'limited by', min(out,key=lambda k:0.97*Ls[k]/pks[k]))
for k in out: out[k]=out[k]*tgt/Ls[k]
for k,ln,nt,d in rep: print(k, f'{ln:.2f}s tracks={nt} specdiff={d:.2f}dB peak={np.abs(out[k]).max():.2f}')
with open('tools/newroms/roms.bin','wb') as f:
    f.write(b'KDR1'+struct.pack('<i',len(out)))
    for (e,v,var),y in sorted(out.items()):
        q=np.round(np.clip(y,-1,1)*32767).astype('<i2')
        f.write(struct.pack('<iiiii',e,v,var,SR,len(q))); f.write(q.tobytes())
for k,y in out.items(): sf.write(f'tools/newroms/new_{k[0]}_{k[1]}_{k[2]}.wav',y,SR)
