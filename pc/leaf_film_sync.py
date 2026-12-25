"""Score and picture edit for the 35.700 s reveal. Run with python -m pc.leaf_film_sync."""
import sys, math, subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from pc import leaf_film_cut as cut
from pc.leaf_film_cut import f, ROOT, cache, pic, txt, mid, line, bracket, rect, dot, prog, mix, clamp, blend, WHITE, MINT, BLUE, GOLD, SOFT, RED, INK, GRID, PANEL

ff=next((ROOT/'tmp/video_encoder').rglob('ffmpeg*.exe'))
source=Path('C:/Users/29335/Videos/2026-12-23 12-37-28.mp4')
file=ROOT/'artifacts/Tomato-Inference-Beat-35.7s.mp4'
rate=48000
fps=30
duration=112.2
beat=35.7
assert round(beat*fps)==1071
def ix(t):return int(round(t*rate))
def fade(t):
    return (np.sin(np.clip(t,0,1)*np.pi/2)**2).astype(np.float32)
def score():
    # Audio stream only. The video track of the music recording is never decoded.
    audio=subprocess.check_output([str(ff),'-loglevel','error','-i',str(source),'-vn','-map','0:a:0',
            '-ac','2','-ar',str(rate),'-f','f32le','pipe:1'])
    a=np.frombuffer(audio,dtype='<f4').reshape(-1,2)
    song=a.copy()
    def patch(start,end,delta,ramp):
        l,h=ix(start),ix(end)
        p=fade(np.minimum(np.arange(h-l),np.arange(h-l)[::-1])/ix(ramp))[:,None]
        q=a[l+ix(delta):h+ix(delta)]
        gain=min(1.2,max(.8,float(a[l:h].std()/q.std())))
        song[l:h]=(1-p)*a[l:h]+p*q*gain
    # Replace the two isolated mouse/recording clicks with correlated clean music.
    patch(4.27,4.79,62.42352,.052)
    patch(37.92,38.36,-8.50316,.062)
    # Pick up the quiet guitar phrase before the first beat so the opening is not silent.
    lead=ix(1.699)
    u=np.arange(lead)/rate
    song[:lead]=a[ix(17.00633):ix(17.00633)+lead]*(.78*fade(u/.38)*fade((1.699-u)/.11))[:,None]
    # Each sixteen-beat phrase occupies 8.50316 seconds. Repeat from the first
    # clean downbeat seven phrases later, before the broken source splice.
    period=ix(7*8.50316)
    total=ix(duration)
    out=np.empty((total,2),np.float32)
    start=period+ix(1.697)
    end=start+ix(.92)
    out[:end]=song[:end]
    start-=ix(.18)
    # Carry the existing harmony over the first downbeat, then release its tail.
    t=(np.arange(start,end)-start)/rate-.18
    wa=np.cos(fade((t+.04)/.96)*np.pi/2)
    wb=np.sin(fade((t+.012)/.052)*np.pi/2)
    normal=np.maximum(1.,np.sqrt(wa**2 + wb**2))
    out[start:end]=(song[start:end]*wa[:,None]+song[start-period:end-period]*wb[:,None])/normal[:,None]
    out[end:]=song[end-period:total-period]
    out[-ix(2.45):]*=fade(np.linspace(1,0,ix(2.45)))[:,None]
    rms=float(np.std(out))
    gain=min(.833/np.max(np.abs(out)),.124/rms)
    out*=gain
    print('Audio peak / rms / loop', np.max(abs(out)),np.std(out),period/rate)
    path=cache/'sync-master.wav'
    subprocess.run([str(ff),'-loglevel','error','-y','-f','f32le','-ac','2','-ar',str(rate),
                    '-i','pipe:0','-c:a','pcm_s24le',str(path)],input=out.astype('<f4').tobytes(),check=True)
    return path

def foot(s,_):
    line(76,775,1524,775)
    mid(800,825,s,26,WHITE,True)
    rect(76,879,1448,4,GRID,2)
    rect(76,879,1448*min(1,current/beat),4,RED,2)
cut.footer=foot
def open_title(t):
    k=prog(t,0,.45)
    pic(f.photos[0],913,145,615)
    bracket(913,145,615,615,MINT,42,5)
    scan=145+615*prog(t,0,1.7)
    line(913,scan,1528,scan,MINT,3)
    txt(80,196,'K230D BOX   /   MOBILENET V2',25,MINT,True,mono=True)
    txt(74,350,'番茄叶片',83,WHITE,True)
    txt(74,474,'健康识别',83,MINT,True)
    rect(79,585,680*k,4,MINT)
    txt(80,676,'从一次误判说起',34,SOFT,alpha=k)

drums=[33.32,33.58,33.85,34.11,34.38,34.64,34.91,35.31,35.46,35.7]
def runup(T):
    i=int(np.searchsorted(drums,T,side='right'))-1
    p=clamp((T-drums[i])/(drums[i+1]-drums[i]))
    k=min(i//3,2)
    labels=['像素矩阵','卷积运算','深层特征']
    codes=['RGB  /  224 × 224','KERNEL  /  3 × 3','FEATURE MAPS  /  112 → 28 → 7']
    col=[MINT,BLUE,GOLD][k]
    txt(84,94,'K230D BOX     /     MOBILENET V2',22,SOFT,True,mono=True)
    txt(80,341,'0%d'%(k+1),58,col,True,mono=True)
    txt(75,455,labels[k],74,WHITE,True)
    txt(82,565,codes[k],26,col,True,mono=True)
    for j in range(9):
        rect(82+j*56,734,44,9,(col if j<=i else GRID),3)
    x,y=855,120
    if k==0:
        f.matrix(x,y,f.gmat,94,'%d',MINT,sz=31,scale=255,guide=2*i)
        rect(x+188*i,y,282,282,None,5,GOLD,5)
    elif k==1:
        q,_,_=f.calc(i-3)
        f.matrix(x,y,q[1]*f.conv[1],219,'%.2f',BLUE,sz=45,scale=6)
        bracket(x,y,657,657,BLUE,34,5)
    else:
        key=['5','56','168'][i-6]
        for j in range(4):
            pic(f.maps[key][j][1],x+j%2*333,y+j//2*333,325,sample=Image.Resampling.NEAREST)
        bracket(x,y,658,658,GOLD,25,5)
    if k==2:line(x,y+660*p,x+657,y+660*p,col,2)
def reveal(t):
    u=prog(t,0,.47)
    w=mix(612,552,u)
    x=1226-w/2
    y=450-w/2
    pic(f.photos[2],x,y,w)
    bracket(x,y,w,w,MINT,45,6)
    if t<2.55:
        scan=y+w*clamp(t/2.55)
        line(x,scan,x+w,scan,MINT,3)
    txt(80,165,'K230D BOX    /    UINT8',27,MINT,True,mono=True)
    txt(72,303,'我们的方案',round(mix(94,85,u)),WHITE,True)
    rect(80,378,195+360*u,5,MINT)
    txt(76,472,'先判断健康状态',52,MINT,True,alpha=prog(t,.37,.82))
    txt(76,567,'再区分枯萎与病变',52,MINT,True,alpha=prog(t,1.,1.44))
    txt(80,708,'中心裁剪    /    卷积提取特征    /    双模型判定',25,SOFT,alpha=prog(t,1.56,2.06))
    if t<.155:f.im=Image.blend(f.im,Image.new('RGB',f.im.size,MINT),.105*(1-prog(t,0,.155)))

def render(n):
    global current
    T=current=n/fps
    if T>=39.95:
        starts=[39.95,48.45,55.9,65.46,72.9,81.4,88.84,95.22,104.79,duration]
        i=int(np.searchsorted(starts,T,side='right'))-1
        u=(T-starts[i])/(starts[i+1]-starts[i])
        return cut.base_render(mix(f.cuts[i+1],f.cuts[i+2],u))
    starts=[0,1.7,8.08,18.71,25.08,30.39,33.32,beat,39.95]
    i=int(np.searchsorted(starts,T,side='right'))-1
    u=T-starts[i]
    f.im=f.back.copy()
    f.draw=ImageDraw.Draw(f.im)
    if i==0:open_title(u)
    elif i==1:cut.hook(u*5.5/6.38)
    elif i==2:
        cut.trouble(u*6.5/10.63)
        for j,st in enumerate([3.9,5.6,7.6]):
            if st<u<st+1.7:
                k=prog(u,st,st+.35)*(1-prog(u,st+1.27,st+1.7))
                bracket(76+j*494,263,458,378,blend(GOLD,WHITE,k),22+41*k,3+k*3)
    elif i==3:cut.metric(u*8/6.37)
    elif i==4:cut.compare(u*5.5/5.31)
    elif i==5:cut.bridge(u*3.20/2.93)
    elif i==6:runup(T)
    else:reveal(u)
    if i in (2,4,5):
        p=min(prog(u,0,.115),prog(starts[i+1]-T,0,.125))
        if p<1:return Image.blend(f.back,f.im,p)
    return f.im
def encode(wav):
    target=cache/'sync-render.mp4'
    cmd=[str(ff),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','pipe:0',
         '-i',str(wav),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16',
         '-pix_fmt','yuv420p','-force_key_frames','35.700','-c:a','aac','-b:a','256k','-ar','48000','-movflags','+faststart',str(target)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for n in range(round(duration*fps)):
            p.stdin.write(render(n).tobytes())
            if not n%300:print('Rendered',n/fps,'s',flush=True)
    finally:
        p.stdin.close()
        result=p.wait()
    if result:raise RuntimeError(result)
    subprocess.run([str(ff),'-nostdin','-loglevel','error','-xerror','-i',str(target),'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
    target.replace(file)
    print(file,file.stat().st_size)
if __name__=='__main__':
    wav=score()
    if '--preview' in sys.argv:
        for n in [0,97,400,643,1009,1038,1062,1070,1071,1130,2199,3240]:
            render(n).resize((640,360),Image.Resampling.LANCZOS).save(cache/('sync-%d.png'%n))
    else:encode(wav)
