"""Build a presentation film using the user's screen capture and project weights.
Run from the project root. The display recording is a reconstruction, not raw KPU input.
"""
from pathlib import Path
import math, sys, csv, subprocess, time, functools
import numpy as np
import cv2, onnx, onnxruntime as ort
from onnx import numpy_helper
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
src=Path('C:/Users/29335/Videos/2026-12-23 10-41-56.mp4')
out=ROOT/'artifacts'/'Tomato-Inference.mp4'
cache=ROOT/'tmp'/'leaf-film'
cache.mkdir(exist_ok=True, parents=True)
cv2.setNumThreads(2)
def prepare():
    cap=cv2.VideoCapture(str(src))
    assert cap.isOpened() and cap.get(3)==1920 and cap.get(4)==1080
    for name,t in [('healthy',35),('wilt',42),('lesion',58)]:
        cap.set(0,t*1000)
        ok,frame=cap.read()
        assert ok
        np.save(cache/(name+'.npy'),cv2.cvtColor(frame[74:427,24:651],cv2.COLOR_BGR2RGB))
    # Short moving excerpts, no desktop, no microphone audio.
    for k,start,duration in [('A',31.5,2),('B',40,2),('C',50,8)]:
        cap.set(0,start*1000)
        frames=[]
        for f in range(duration*60):
            ok,arr=cap.read()
            if f%5==0:
                frames.append(cv2.cvtColor(arr[74:427,24:651],cv2.COLOR_BGR2RGB))
        np.save(cache/(k+'.npy'),np.stack(frames))
    cap.release()
    model=onnx.load(str(ROOT/'results/lamp/candidate/tomato.onnx'))
    m=onnx.shape_inference.infer_shapes(model)
    tensors={v.name:v for v in m.graph.value_info}
    indices=[1,2,5,168,169]
    for i,node in enumerate(m.graph.node):
        if node.op_type=='Clip':
            key=node.output[0]
            print(i,key.split('/')[2], [d.dim_value for d in tensors[key].type.tensor_type.shape.dim])
            if any(key.startswith('/features/features.%d/'%n) for n in (3,6,13)):
                indices.append(i)
    for i in indices:
        m.graph.output.append(tensors[m.graph.node[i].output[0]])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    ses=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider'])
    arr=np.load(cache/'lesion.npy')
    # UI crop uses the inside of the painted frame, avoiding the gold line.
    rgb=cv2.resize(arr[22:330,158:467],(224,224),interpolation=cv2.INTER_LINEAR)
    args=rgb.transpose(2,0,1)[None].astype(np.float32)
    vals=ses.run(None,{'rgb':args})
    print('PC logits',vals[0])
    data={str(i):v[0] for i,v in zip(indices,vals[1:])}
    wt={i.name:numpy_helper.to_array(i) for i in m.graph.initializer}
    w,b=[wt[k] for k in m.graph.node[2].input[1:]]
    np.savez(cache/'act.npz',rgb=rgb,w=w,b=b,**data)
    # Choose a high-contrast patch in the leaf, plus a channel with a visible
    # contribution from green and a positive nonsaturated activation.
    best=(-1,None)
    for oy in range(48,75):
      for ox in range(33,81):
        y,x=oy*2-1,ox*2-1
        g=rgb[y:y+7,x:x+7,1].astype(float)
        for c in range(32):
            a=data['5'][c,oy,ox:ox+3]
            if min(a)<.2 or max(a)>5.8:continue
            weight=w[c,1]
            vals=[(data['1'][1,y:y+3,x+j:x+j+3]*weight).sum() for j in (0,2,4)]
            quality=(g.std()**.7)*(np.std(a)+.1)*np.linalg.norm(weight)/(1+abs(np.mean(vals))*.15)
            if quality>best[0]:best=(quality,(oy,ox,c,a,weight,vals))
    print(best)
if __name__=='__main__' and '--prepare' in sys.argv:
    prepare()
    sys.exit()

# Draw on a 1600 x 900 design grid with native 1080p text.
S=1.2
W,H=1920,1080
FPS=24
cuts=(0,5.5,13.5,21,31,38,46.5,53.5,61.5,71.5,79.5)
D=cuts[-1]
F=Path('C:/Windows/Fonts')
MINT='#6ff4bc'; INK='#08151d'; WHITE='#f3f8f7'; SOFT='#a6bdc8'
BLUE='#76caff'; RED='#ff8977'; GOLD='#ffcf79'; GRID='#284451'; PANEL='#112631'
def I(x):return round(x*S)
def xy(x,y):return I(x),I(y)
def box(x,y,w,h):return I(x),I(y),I(x+w),I(y+h)
def clamp(p):return min(1.,max(0.,p))
def ease(p):
    p=clamp(p)
    return p*p*(3-2*p)
def prog(t,a,b):return ease((t-a)/(b-a))
def mix(a,b,p):return a+(b-a)*p
def rgb(c):return tuple(bytes.fromhex(c[1:])) if type(c)==str else c
def blend(a,b,p):return tuple(round(mix(i,j,p)) for i,j in zip(rgb(a),rgb(b)))
@functools.lru_cache(None)
def font(size,bold=False,mono=False):
    return ImageFont.truetype(str(F/(('consolab.ttf' if bold else 'consola.ttf') if mono else ('msyhbd.ttc' if bold else 'msyh.ttc'))),I(size))
@functools.lru_cache(2000)
def glyph(s,size,col,bold,mono):
    f=font(size,bold,mono)
    l,u,r,b=f.getbbox(s,anchor='lm')
    a=Image.new('RGBA',(r-l+6,b-u+6))
    ImageDraw.Draw(a).text((3-l,3-u),s,col,font=f,anchor='lm')
    return a,l-3,u-3
def txt(x,y,s,size=24,col=WHITE,bold=False,align='l',mono=False,alpha=1):
    if not s or alpha<=0:return
    a,l,u=glyph(str(s),size,col,bold,mono)
    x,y=xy(x,y)
    if align=='c':x-=a.width//2
    if align=='r':x-=a.width
    if alpha<1:
        mask=a.getchannel('A').point(lambda v:int(v*alpha))
    else:mask=a
    im.paste(a,(x+l,y+u),mask)
def mid(x,y,s,size=24,col=WHITE,bold=False,**k):txt(x,y,s,size,col,bold,'c',**k)
def rect(x,y,w,h,col=None,r=0,edge=None,width=1):
    if w>0 and h>0:
        draw.rounded_rectangle(box(x,y,w,h),radius=I(r),fill=col,outline=edge,width=I(width))
def line(x,y,x1,y1,c=GRID,w=1):
    draw.line([xy(x,y),xy(x1,y1)],fill=c,width=I(w))
def dot(x,y,r,c):
    draw.ellipse(box(x-r,y-r,r*2,r*2),fill=c)
def arrow(x,y,z,p=1,c=MINT):
    if p<=0:return
    end=mix(x,z,p)
    line(x,y,end,y,c,2)
    line(end-10,y-8,end,y,c,2)
    line(end-10,y+8,end,y,c,2)
def bracket(x,y,w,h,c=MINT,l=24,stroke=4):
    for dx in [0,1]:
        for dy in [0,1]:
            a,b=x+w*dx,y+h*dy
            line(a,b,a+l*(1-2*dx),b,c,stroke)
            line(a,b,a,b+l*(1-2*dy),c,stroke)
def pic(img,x,y,w,h=None,sample=Image.Resampling.BILINEAR):
    if h is None:h=w
    if w<1 or h<1:return
    tile=img.resize((I(w),I(h)),sample)
    im.paste(tile,xy(x,y),tile if tile.mode=='RGBA' else None)
def heat(a):
    n=np.uint8(np.clip(a*255/max(np.max(a),.0001),0,255))
    return Image.fromarray(lut[n])
def trace(poly,p,c,w=2):
    if p<=0:return
    q=clamp(p)*(len(poly)-1)
    j=int(q)
    points=poly[:j+1]
    if j<len(poly)-1:points=points+[(mix(a,b,q-j) for a,b in zip(poly[j],poly[j+1]))]
    if len(points)>1:draw.line([xy(*z) for z in points],fill=c,width=I(w),joint='curve')
def bg():
    y,x=np.mgrid[0:H,0:W].astype(np.float32)
    d=np.exp(-((x-1200)**2+(y-500)**2)/700000.)
    a=np.uint8(np.array([6,15,24])+d[:,:,None]*np.array([6,18,19]))
    a[::I(32),::I(32),:]+=15
    return Image.fromarray(a)
back=bg()
samples=['healthy','wilt','lesion']
names=['健康','枯萎','病变']
colors=[MINT,GOLD,RED]
cameras=[Image.fromarray(np.load(cache/(k+'.npy'))) for k in samples]
photos=[p.crop((158,22,467,330)) for p in cameras]
clips=[np.load(cache/(k+'.npy'),mmap_mode='r') for k in 'ABC']
def clip(k,t):
    a=clips[k]
    return Image.fromarray(a[min(len(a)-1,max(0,int(t*12)))])
A=dict(np.load(cache/'act.npz'))
leaf=Image.fromarray(A['rgb'])
lut=np.uint8(np.stack([np.interp(np.arange(256),[0,30,112,199,255],ch) for ch in zip(*map(rgb,['#071220','#163358','#1f908c','#68edb0','#fff1a8']))],1))
channel_imgs=[]
for j in range(3):
    f=np.zeros((224,224,3),np.float32)+.14
    f[:,:,j]=1
    channel_imgs.append(Image.fromarray(np.uint8(f*A['rgb'][:,:,j,None])))
maps={}
for k in ['5','27','56','124','168']:
    arr=A[k]
    order=list(map(int,np.argsort(-arr.std((1,2)))))
    if k=='5':order=[16]+[j for j in order if j!=16]
    maps[k]=[(j,heat(arr[j])) for j in order[:12]]
# Select a visibly active high-level channel and verify its pooling value.
pooled=A['169']
cid=int(np.argmax(pooled))
poolmap=A['168'][cid]
assert np.allclose(poolmap.mean(),pooled[cid])
conv=A['w'][16]
bias=A['b'][16]
gmat=A['rgb'][133:140,145:152,1]
def calc(j):
    window=A['1'][:,133:136,145+j*2:148+j*2]
    parts=(conv*window).sum((1,2))
    z=parts.sum()+bias
    assert abs(z-A['2'][16,67,73+j])<1e-4
    assert abs(np.clip(z,0,6)-A['5'][16,67,73+j])<1e-4
    return window,parts,z
records=list(csv.DictReader((ROOT/'results/pair360/fps_fast_20261223_104208.csv').open()))
rows=[records[n-1] for n in (167,215,384)]
assert [row['display'] for row in rows]==samples
gates=[float(r['unhealthy']) for r in rows]
probs=[1-gates[0],1-float(rows[1]['lesion']),float(rows[2]['lesion'])]
def pct(x):return '%.1f%%'%(100*x)
def header(i,t,cat,title,side):
    txt(74,54,'K230D BOX',21,MINT,True,mono=True)
    line(220,40,220,68,GRID,2)
    txt(245,54,'番茄叶片健康识别',20,SOFT)
    txt(1530,54,side,20,SOFT,False,'r')
    line(74,92,1526,92)
    txt(74,146,'%02d'%i,39,MINT,True,mono=True)
    txt(146,144,title,38,WHITE,True)
    txt(1528,146,cat,21,MINT,True,'r',True)
def foot(s,t):
    line(74,776,1526,776)
    mid(800,823,s,27,WHITE,True)
    for j in range(len(cuts)-1):
        x=74+j*146
        rect(x,877,138,4,GRID,2)
        rect(x,877,138*clamp((t-cuts[j])/(cuts[j+1]-cuts[j])),4,MINT,2)
def matrix(x,y,a,cell,fmt,base,active=-1,sz=23,scale=1,guide=None):
    for (i,j),val in np.ndenumerate(a):
        xx,yy=x+cell*j,y+cell*i
        col=(base if val>=0 else RED)
        selected=(active==i*a.shape[1]+j)
        if guide is not None:selected=(i<3 and guide<=j<guide+3)
        fill=blend('#10232f',col,.06+.32*min(1,abs(float(val))/scale))
        rect(xx+2,yy+2,cell-4,cell-4,fill,5,col if selected else None,2)
        mid(xx+cell/2,yy+cell/2+1,fmt%val,sz,WHITE,True,mono=True)
def bar(x,y,w,name,num,p,c):
    txt(x,y,name,25,WHITE,True)
    txt(x+w,y,pct(num*p),27,c,True,'r',True)
    rect(x,y+27,w,10,GRID,5)
    rect(x,y+27,w*num*p,10,c,5)
def title(t):
    u=.86+.14*prog(t,0,1)
    txt(85,111,'K230D BOX    /    MOBILENET V2',24,MINT,True,mono=True,alpha=u)
    rect(85,164,82*u,6,MINT,2)
    txt(79,294+30*(1-u),'一片番茄叶',82,WHITE,True,alpha=u)
    v=.82+.18*prog(t,.35,1.25)
    txt(79,410+35*(1-v),'如何被识别？',82,MINT,True,alpha=v)
    txt(85,550,'从像素矩阵到双模型判定',34,WHITE,False,alpha=prog(t,1,1.6))
    txt(85,627,'屏摄实录   /   卷积演算   /   板端结果',24,SOFT,alpha=prog(t,1.35,1.9))
    k=min(2,int(t/1.8))
    a=clip(k,t-1.8*k).crop((158,22,467,330))
    x=855+68*(1-u)
    pic(a,x,128,606)
    bracket(x-5,123,616,616,colors[k],36,5)
    y=128+605*((t%1.8)/1.8)
    line(x,y,x+605,y,colors[k],3)
    for j in range(3):
        dot(x+244+j*54,794,6 if j==k else 4,colors[j] if j==k else GRID)
    txt(85,800,'番茄叶片健康识别系统',22,SOFT)

# Outline traced over the demonstration frame only. It is never passed to the network.
contour=[(38,137),(53,123),(69,109),(95,98),(116,70),(134,48),(145,50),
 (160,66),(185,73),(203,89),(210,102),(222,118),(232,134),(251,127),
 (261,129),(252,151),(245,159),(260,153),(278,156),(266,165),(240,182),
 (230,199),(250,198),(284,192),(308,186),(294,206),(266,221),(230,230),
 (199,231),(170,248),(153,264),(157,253),(177,231),(145,229),(114,226),
 (83,212),(66,197),(47,181),(42,169),(64,171),(42,155),(38,137)]
def roi(t,T):
    header(1,t,'FRAME   /   ROI','从画面中取出叶片区域','实机录屏   ·   直拍模式')
    image=clip(2,t+1) if t<7 else cameras[2]
    x,y,w=74,238,870
    h=round(w*353/627)
    pic(image,x,y,w,h)
    p=prog(t,.2,1.35)
    left,top,sz=x+156*w/627,y+20*w/627,314*w/627
    if p>0:
        for ax,ay,aw,ah in [(x,y,left-x,h),(left+sz,y,x+w-left-sz,h),(left,y,sz,top-y),(left,top+sz,sz,y+h-top-sz)]:
            region=box(ax,ay,aw,ah)
            tile=im.crop(region)
            im.paste(Image.blend(tile,Image.new('RGB',tile.size,INK),.68*p),region)
        bracket(left,top,sz,sz,MINT,36*p,5)
    rect(x+15,y+15,205,44,INK,7)
    txt(x+30,y+37,'640 × 360 px',21,WHITE,True,mono=True)
    rect(left+65,top+sz-55,305,42,INK,6)
    mid(left+sz/2,top+sz-34,'中心裁剪   320 × 320',21,MINT,True)
    arrow(970,464,1040,prog(t,1,2))
    q=prog(t,1.5,2.7)
    if q>0:
        a,b,side=mix(left,1074,q),mix(top,244,q),mix(sz,410,q)
        pic(image.crop((158,22,467,330)),a,b,side)
        bracket(a,b,side,side,WHITE,18,3)
    if t>2.7:
        pts=[(1074+u/309*410,244+v/308*410) for u,v in contour]
        if t>5.55:
            # Dim the background only in this explicitly labelled illustration.
            mask=Image.new('L',(I(410),I(410)),int(176*prog(t,5.55,6.55)))
            ImageDraw.Draw(mask).polygon([xy(u*410/309,v*410/308) for u,v in contour],fill=0)
            im.paste(INK,box(1074,244,410,410),mask)
        if t>3.4:
            trace(pts,prog(t,3.4,5.5),GOLD,3)
        mid(1279,695,'224 × 224   /   RGB',26,MINT,True,mono=True)
        mid(1279,733,'轮廓分割示意  ·  仅用于讲解',19,GOLD,alpha=prog(t,3.4,4))
    foot('摄像头截取中心区域，AI2D 将它缩放到 224 × 224 像素。' if t<4 else '直拍模式保留框内背景，模型读取整块方形图像。',T)
def pixels(t,T):
    header(2,t,'RGB   /   UINT8','把彩色图像拆成三张数表','录屏重建   ·   像素取样')
    v=prog(t,.1,1.5)
    for i in (2,0,1):
        x=mix(204,[88,304,520][i],v)
        y=mix(290,[265,331,397][i],v)
        w=mix(400,278,v)
        tile=Image.blend(leaf,channel_imgs[i],v)
        pic(tile,x,y,w)
        bracket(x,y,w,w,[RED,MINT,BLUE][i],18,3)
        if v>.8:txt(x+(0 if i==0 else 116),y-29,['R   红','G   绿','B   蓝'][i],23,[RED,MINT,BLUE][i],True)
    if t>1.5:
        h=278/224
        a,b=304+145*h,331+133*h
        p=prog(t,1.5,2.35)
        rect(a-4,b-4,17,17,None,0,GOLD,3)
        line(a+10,b,mix(a+10,938,p),mix(b,254,p),GOLD,2)
        line(a+10,b+13,mix(a+10,938,p),mix(b+13,702,p),GOLD,2)
        mid(442,697,'3 × 224 × 224',29,WHITE,True,mono=True)
        mid(442,735,'通道数 × 高度 × 宽度',20,SOFT)
    if t>2.25:
        txt(938,220,'G 通道的 7 × 7 局部矩阵',23,MINT,True)
        rows=min(7,int((t-2.25)*5)+1)
        matrix(938,254,gmat[:rows],64,'%d',MINT,sz=23,scale=255)
        if t>4.2:
            offset=2*min(2,int((t-4.2)/1.1)) if t<7.1 else 0
            rect(938+offset*64,254,192,192,None,6,GOLD,4)
        mid(1162,737,'每个数表示一个像素的绿色强度',20,SOFT)
    foot('红、绿、蓝三个通道各有 224 × 224 个数，每个数的范围是 0 到 255。' if t<4 else '取出 3 × 3 的局部窗口，让它每次向右移动两个像素。',T)
def convstep(t,T):
    header(3,t,'CONV 01   /   STRIDE 2','卷积核怎样读出局部特征？','电脑复算   ·   初筛模型 ONNX')
    j=0 if t<4.6 else 1 if t<7.2 else 2
    q,parts,z=calc(j)
    u=clamp((t-[.55,4.65,7.25][j])/[3.2,1.8,1.8][j])
    count=min(9,int(u*9)+1)
    active=count-1 if u<1 else -1
    x=74
    mid(260,256,'标准化后的 G 通道',25,WHITE,True)
    mid(804,256,'第 17 个卷积核的 G 权重',25,WHITE,True)
    matrix(x,308,q[1],124,'%.3f',BLUE,active,27,1.4)
    matrix(618,308,conv[1],124,'%.3f',MINT,active,27,5.7)
    mid(532,494,'×',62,SOFT,True)
    arrow(1020,495,1094)
    rect(1130,308,394,372,PANEL,18,GRID)
    mid(1327,359,'对应位置相乘，再求和',23,SOFT,True)
    prod=(q[1]*conv[1]).flatten()
    mid(1327,450,'%+.3f'%sum(prod[:count]),54,GOLD,True,mono=True)
    mid(1327,521,('第 %d 项 / 共 9 项'%count) if active>=0 else '绿色通道的贡献值',21,WHITE)
    line(1160,565,1494,565)
    for n in range(9):
        rect(1164+37*n,615,27,9,GOLD if n<count else GRID,3)
    mid(260,724,'窗口 %d / 3'%(j+1),21,BLUE,True)
    mid(804,724,'三个位置共用同一组权重',21,MINT)
    if t<4.6:
        foot('先把像素值标准化，再将窗口内的九个数与卷积核权重逐项相乘。',T)
    else:
        foot('卷积核保持不变，窗口每次移动两格，得到新的局部响应。',T)
def combine(t,T):
    header(4,t,'RGB   /   ReLU6','三个通道合成一个特征点','电脑复算   ·   第 17 个卷积核')
    _,parts,z=calc(2)
    for i,(col,name,n) in enumerate(zip([RED,MINT,BLUE,GOLD],['红色通道','绿色通道','蓝色通道','偏置'],[*parts,bias])):
        y=250+114*i
        p=prog(t,.2+i*.38,.95+i*.38)
        rect(78,y,358,83,blend(INK,col,.11*p),10,blend(GRID,col,.56*p))
        txt(104,y+41,name,24,col,True)
        txt(411,y+41,'%+.3f'%n,29,WHITE,True,'r',True,alpha=p)
        line(436,y+41,mix(436,552,p),mix(y+41,467,p),col,2)
    dot(554,467,29,MINT)
    mid(554,464,'+',35,INK,True)
    arrow(585,467,633,prog(t,1.8,2.4))
    p=prog(t,2.1,2.8)
    mid(755,352,'卷积输出',24,SOFT,True,alpha=p)
    mid(755,421,'%.3f'%z,48,WHITE,True,mono=True,alpha=p)
    mid(755,489,'ReLU6',27,MINT,True,mono=True,alpha=prog(t,2.7,3.2))
    mid(755,546,'保留在 0 到 6 之间',20,SOFT,alpha=prog(t,2.7,3.2))
    arrow(874,467,977,prog(t,3.1,3.7))
    v=prog(t,3.45,4.85)
    if v>0:
        side=468
        hx,hy=1020,235
        pic(maps['5'][0][1],hx,hy,side,sample=Image.Resampling.NEAREST)
        u=hx+(77.5/112)*side
        b=hy+(67.5/112)*side
        radius=mix(20,7,v)
        rect(u-radius,b-radius,radius*2,radius*2,None,2,GOLD,3)
        line(u+radius,b,1430,421,GOLD,2)
        rect(1351,370,134,51,INK,8)
        mid(1418,396,'%.3f'%z,24,GOLD,True,mono=True)
        mid(1254,737,'第 17 张特征图    /    112 × 112',21,WHITE,True)
    foot('三个通道分别计算，加入偏置后得到一个数。' if t<3.4 else '重复扫描整张图像，这个卷积核就生成了一张 112 × 112 的特征图。',T)

def layers(t,T):
    header(5,t,'MOBILENET V2','从局部纹理到深层特征','电脑复算   ·   各层选取 4 个通道')
    keys=['5','27','56','124','168']
    for i,key in enumerate(keys):
        p=prog(t,i*.95,i*.95+.72)
        x=74+i*298
        if i:arrow(x-43,458,x-10,p)
        if not p:continue
        ch,h,w=A[key].shape
        mid(x+128,252,['首层卷积','第 3 个模块','第 6 个模块','第 13 个模块','最后一层卷积'][i],23,MINT if i==0 or i==4 else WHITE,True,alpha=p)
        for j,(c,img) in enumerate(maps[key][:4]):
            q=prog(t,i*.95+j*.12,i*.95+j*.12+.65)
            size=125*q
            dx,dy=x+131*(j%2)+(125-size)/2,322+131*(j//2)+(125-size)/2
            pic(img,dx,dy,size,sample=Image.Resampling.NEAREST)
        mid(x+128,635,'%d × %d'%(w,h),31,WHITE,True,mono=True,alpha=p)
        mid(x+128,692,'%d 个通道'%ch,21,SOFT,alpha=p)
        if i==min(4,int(t/.95)):
            line(x,300,x+256,300,MINT,3)
    if t>5:
        for j in range(225):
            line(637+j*1.12,745,638+j*1.12,745,tuple(map(int,lut[int(255*j/224)])),10)
        txt(620,744,'响应弱',17,SOFT,False,'r')
        txt(915,744,'响应强   ·   各图独立缩放',17,SOFT)
    foot('不同卷积核对叶片边缘、亮暗变化和纹理产生不同的响应。' if t<4.5 else '随着网络加深，空间尺寸逐渐变小。末层保留了 560 张 7 × 7 特征图。',T)
def pooling(t,T):
    header(6,t,'GLOBAL AVERAGE POOLING','把每张特征图压缩为一个数','电脑复算   ·   末层输出')
    a,b=82,261
    matrix(a,b,poolmap,62,'%.1f',MINT,sz=18,scale=6)
    mid(299,222,'第 %d 张特征图'%(cid+1),22,WHITE,True)
    val=pooled[cid]
    p=prog(t,.1,2.45)
    n=round(p*49)
    for k in range(n):
        x,y=a+k%7*62,b+k//7*62
        line(x+8,y+54,x+54,y+54,MINT,2)
    mid(299,733,'7 × 7   /   共 49 个位置',20,SOFT)
    arrow(545,468,618,prog(t,1.6,2.5))
    mid(790,345,'全局平均池化',26,WHITE,True)
    mid(790,439,'%.2f ÷ 49'%float(poolmap.sum()),30,SOFT,True,mono=True,alpha=prog(t,2,2.7))
    mid(790,524,'%.3f'%val,53,MINT,True,mono=True,alpha=prog(t,2.5,3.2))
    mid(790,602,'按完整精度求平均',20,SOFT)
    arrow(940,468,1008,prog(t,3,3.6))
    mid(1283,238,'560 维特征向量',25,WHITE,True)
    for j,e in enumerate(pooled):
        if j>560*prog(t,3.2,5.35):break
        x,y=1046+(j%28)*17,285+j//28*20
        col=blend('#172f41',MINT,float(e/val)**.5)
        rect(x,y,14,17,col,2,GOLD if j==cid else None,2)
    mid(1283,731,'每个色块代表一个通道的均值',20,SOFT)
    foot('把每张特征图上的 49 个值相加，再除以 49。' if t<3.2 else '560 个均值组成特征向量，分类层据此计算健康和非健康的得分。',T)
net=onnx.load(str(ROOT/'results/lamp/candidate/tomato.onnx'))
head=net.graph.node[-1]
weights={k.name:numpy_helper.to_array(k) for k in net.graph.initializer if k.name in head.input}
mat,offset=[weights[k] for k in head.input[1:]]
assert mat.shape==(2,560)
logits=mat@pooled+offset
soft=np.exp(logits-logits.max())
soft/=soft.sum()
def classifier(t,T):
    header(7,t,'LINEAR   /   SOFTMAX','从 560 个特征得到两个分数','电脑复算   ·   录屏重建输入')
    mid(268,248,'560 维特征向量',23,WHITE,True)
    for j,e in enumerate(pooled):
        x,y=84+(j%28)*13,296+j//28*17
        rect(x,y,11,14,blend('#172f41',MINT,float(e/valmax)**.5),2)
    mid(268,690,'每一维都参与加权求和',21,SOFT)
    for i in range(2):
        c=(MINT,GOLD)[i]
        end=357+i*213
        p=prog(t,.1,2.6)
        for j in range(20):
            a=303+17*j
            u=prog(t,j*.065,j*.065+1.1)
            line(453,a,mix(453,677,u),mix(a,end,u),blend(GRID,c,.12),1)
            if 0<u<1:dot(mix(453,677,u),mix(a,end,u),4,c)
        dot(677,end,6,c)
        mid(811,end-32,('健康','非健康')[i],24,c,True)
        mid(811,end+27,'%+.3f'%logits[i],38,WHITE,True,mono=True,alpha=prog(t,1.5,2.4))
        arrow(933,end,1110,prog(t,2.5,3.4))
        if t>3.25:bar(1144,end-9,355,('健康','非健康')[i],float(soft[i]),prog(t,3.25,4.7),c)
    mid(811,245,'分类层输出',22,SOFT)
    mid(1320,245,'Softmax 归一化',22,SOFT)
    mid(1320,691,'非健康分数超过 38% 阈值',22,GOLD,True,alpha=prog(t,4.9,5.5))
    foot('分类层对特征加权求和并加上偏置，Softmax 把两项得分转换成百分比。' if t<4.8 else '这里用录屏画面和浮点模型复算。下一幕切换到开发板记录的量化模型输出。',T)
valmax=float(pooled.max())
def route(t,T):
    header(8,t,'KPU   /   UINT8','这片叶子为什么被判为病变？','板端实测   ·   原录屏 00:58')
    pic(photos[2],75,279,362)
    bracket(75,279,362,362,RED)
    mid(256,692,'实机取景',24,SOFT)
    arrow(461,456,515,prog(t,.12,1.02))
    pos=[(1-gates[2],gates[2]),(1-probs[2],probs[2])]
    for i,x in enumerate([543,1080]):
        delay=(.6,4.4)[i]
        col=(MINT,RED)[i]
        if t<delay:continue
        p=prog(t,delay,delay+.7)
        rect(x,237,440,473,blend(INK,PANEL,p),15,GRID)
        txt(x+30,290,['01    健康初筛','02    异常细分'][i],30,col,True,alpha=p)
        line(x+30,339,x+410,339)
        for j,z in enumerate(pos[i]):
            bar(x+30,399+j*95,380,[['健康','非健康'],['枯萎','病变']][i][j],z,prog(t,delay+.4+j*.2,delay+1.65),[MINT,GOLD,RED][i+j])
        q=prog(t,delay+1.65,delay+2.15)
        mid(x+220,590,['非健康阈值   38%','病变阈值   50%'][i],22,SOFT,alpha=q)
        mid(x+220,653,['进入异常细分','识别结果   病变'][i],28,col,True,alpha=q)
    arrow(999,456,1062,prog(t,3.55,4.4))
    if t<4.2:foot('实机初筛给出 94.4% 的非健康分数，超过 38% 的触发阈值。',T)
    elif t<7.4:foot('开发板释放初筛模型，再把同一张输入图像交给细分模型。',T)
    else:foot('细分模型在枯萎和病变之间判断，本次病变得分为 98.2%。',T)
def finish(t,T):
    header(9,t,'RESULTS   /   K230D BOX','三张叶片，三种识别结果','板端实测   ·   同一段录屏')
    for i in range(3):
        v=prog(t,.2+i*.75,1.1+i*.75)
        if v<=0:continue
        x=118+i*488
        y=218+(1-v)*90
        pic(photos[i],x,y,385)
        bracket(x,y,385,385,colors[i],30,4)
        rect(x+15,y+14,92,36,INK,5)
        mid(x+61,y+32,['00:35','00:42','00:58'][i],19,WHITE,True,mono=True)
        txt(x,y+444,names[i],36,colors[i],True,alpha=v)
        txt(x+390,y+444,pct(probs[i]),39,WHITE,True,'r',True,alpha=v)
        txt(x,y+499,['健康初筛   ·   跳过细分','异常细分   ·   枯萎','异常细分   ·   病变'][i],22,SOFT,alpha=v)
    foot('百分比取自各自判定阶段。健康叶片只运行初筛模型，异常叶片再做细分。',T)
scenes=[title,roi,pixels,convstep,combine,layers,pooling,classifier,route,finish]
def render(T):
    global im,draw
    i=min(len(scenes)-1,int(np.searchsorted(cuts,T,side='right'))-1)
    t=T-cuts[i]
    im=back.copy()
    draw=ImageDraw.Draw(im)
    scenes[i](t,T) if i else title(t)
    u=min(prog(t,0,.24) if i else 1,prog(cuts[i+1]-T,0,.24 if i<9 else .6))
    if u<1:im=Image.blend(back,im,u)
    return im
def encode():
    ff=next((ROOT/'tmp/video_encoder').rglob('ffmpeg*.exe'))
    cmd=[str(ff),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    start=time.time()
    for n in range(round(D*FPS)):
        frame=render(n/FPS)
        proc.stdin.write(frame.tobytes())
        if n%120==0:print('seconds',n//FPS,'elapsed',round(time.time()-start,1),flush=True)
    proc.stdin.close()
    assert proc.wait()==0
    print(out,out.stat().st_size)
if __name__=='__main__':
    if '--check' in sys.argv:
        times=[3.2,8.25,12.1,19,23.5,30,36.6,44.8,52.3,59.7,68.2,76]
        for j in range(3):print(calc(j)[1:])
        for n,t in enumerate(times):
            a=render(t)
            a.resize((800,450),Image.Resampling.LANCZOS).save(cache/('check%d.png'%n))
    else:encode()
