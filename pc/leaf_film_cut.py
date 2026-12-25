"""30 s evidence-led opening. Run python -m pc.leaf_film_cut after leaf_film --prepare."""
from pc import leaf_film as f
from pc.leaf_film import (Image, ImageDraw, cv2, np, ROOT, cache, src, records, pic, txt,
                          mid, rect, line, bracket, dot, blend, prog, mix, pct, clamp, arrow,
                          MINT, WHITE, SOFT, RED, GOLD, INK, GRID, BLUE, PANEL)
import sys, math
from pathlib import Path

# Only count completed inferences. At the 14th result the camera still shows the wilt sample.
fresh=[r for r in records if r['fresh']=='1']
targets=['healthy']*11+['wilt']*3+['lesion']*8
wrong=[r['display']!=k for r,k in zip(fresh,targets)]
assert len(fresh)==22 and wrong==[True]*5+[False]*17
error=sum(wrong)/len(wrong)
def prepare_shots():
    name=cache/'intro_cam.npy'
    if not name.exists():
        v=cv2.VideoCapture(str(src))
        v.set(cv2.CAP_PROP_POS_MSEC,16500)
        a=[]
        for i in range(22*60):
            if i%5:
                assert v.grab()
                continue
            ok,b=v.read()
            assert ok
            a.append(cv2.cvtColor(b[74:427,24:651],cv2.COLOR_BGR2RGB))
        np.save(name,np.array(a))
        v.release()
    return np.load(name,mmap_mode='r')
frames=prepare_shots()
def view(t):
    return Image.fromarray(frames[round((t-16.5)*12)])
def head(s,r,col=RED):
    txt(76,62,'K230D BOX',23,col,True,mono=True)
    line(243,46,243,77,GRID,2)
    txt(274,60,s,22,SOFT)
    txt(1530,60,r,21,SOFT,False,'r')
    line(76,111,1524,111)
def footer(s,t):
    line(76,775,1524,775)
    mid(800,825,s,26,WHITE,True)
    rect(76,879,1448,4,GRID,2)
    rect(76,879,1448*min(1,t/30),4,RED,2)
def hook(t):
    head('番茄叶片健康识别','直拍实录   /   健康样图')
    txt(76,212,'同一片健康叶',59,WHITE,True)
    p=prog(t,.6,1.4)
    txt(76,315+20*(1-p),'怎么成了病变？',65,RED,True,alpha=p)
    y=172
    image=view(22.96+min(2.35,t*.52))
    pic(image,665,y,856,482)
    bracket(665,y,856,482,RED,32,4)
    txt(663,703,'屏摄画面     /     原录屏 00:23 至 00:25',21,SOFT)
    p=prog(t,1.7,2.55)
    line(76,415,564,415,GRID)
    txt(76,476,'板端判定',23,SOFT,alpha=p)
    txt(75,570,'病变',54,RED,True,alpha=p)
    txt(548,569,pct(float(fresh[2]['lesion'])),68,RED,True,'r',True,alpha=p)
    txt(76,682,'异常细分模型的病变得分',21,SOFT,alpha=p)
    footer('这张测试图的标签是健康，开发板却给出了病变的判断。',t)

def trouble(t):
    head('拍摄难点','同一张样图   /   三种取景')
    txt(76,192,'镜头一动，输入就变了。',49,WHITE,True)
    shots=[(16.95,'叶片偏小','背景占据了取景框的大部分'),
           (23.15,'屏幕反光','亮斑覆盖了局部叶脉'),
           (26.75,'距离过近','视野里只剩下局部纹理')]
    for i,(start,title,detail) in enumerate(shots):
        u=prog(t,.05+i*1.24,.65+i*1.24)
        if u<=0:continue
        x=76+494*i
        y=263+(1-u)*53
        a=view(start+min(.7,max(0,t-1.24*i)*.2))
        pic(a.crop((100,0,528,353)),x,y,458,378)
        bracket(x,y,458,378,GOLD,22,3)
        rect(x+12,y+12,104,39,INK,6)
        mid(x+64,y+31,'00:%02d'%int(start+.25),19,GOLD,True,mono=True)
        txt(x,y+55+378,title,30,WHITE,True)
        txt(x,y+98+378,detail,20,SOFT)
    footer('直拍模式没有取景检查，画面还在调整时，模型也会给出结果。',t+5.5)
def metric(t):
    head('本次直拍记录','3 张样图   /   按新判定次数统计')
    txt(76,199,'这次直拍，有多少次判错了？',48,WHITE,True)
    # Each tick is a new SAMPLE with fresh=1, never a repeated LCD frame.
    groups=[(0,11,'健康样图'),(11,14,'枯萎样图'),(14,22,'病变样图')]
    for i,(lo,hi,tag) in enumerate(groups):
        y=335+i*122
        txt(78,y,tag,26,WHITE,True)
        for j in range(lo,hi):
            x=245+(j-lo)*53
            u=prog(t,.06+j*.092,.34+j*.092)
            c=RED if wrong[j] else MINT
            rect(x,y-26,42,52,PANEL,6,GRID)
            if u>0:
                rect(x,y+26-52*u,42,52*u,blend(PANEL,c,.23),6)
                if wrong[j]:
                    line(x+12,y-9,x+30,y+9,c,3)
                    line(x+12,y+9,x+30,y-9,c,3)
                else:
                    line(x+10,y+1,x+18,y+9,c,3)
                    line(x+18,y+9,x+32,y-9,c,3)
        txt(914,y,'%d 次'%(hi-lo),22,SOFT,False,'r')
    line(965,283,965,662,GRID,2)
    dot(87,691,6,RED)
    txt(109,691,'与目标不符',21,SOFT)
    dot(307,691,6,MINT)
    txt(329,691,'与目标一致',21,SOFT)
    u=prog(t,2.25,3.12)
    mid(1246,319,'本次演示的误判比例',28,WHITE,True,alpha=u)
    mid(1246,450,pct(error),108,RED,True,mono=True,alpha=u)
    mid(1246,567,'22 次判定中有 5 次不符',28,WHITE,True,alpha=u)
    mid(1246,647,'5 次都出现在健康样图阶段',22,SOFT,alpha=prog(t,3.1,3.6))
    footer('同一张图反复拍摄，统计包含调整取景的时段。',t+12)
def compare(t):
    head('回看同一张健康样图','相同模型   /   两次判定')
    for i,(stamp,label,score,c) in enumerate([(24,'病变',float(fresh[2]['lesion']),RED),
                                              (35,'健康',1-float(fresh[7]['unhealthy']),MINT)]):
        u=prog(t,.15+i*.7,.7+i*.7)
        if u<=0:continue
        x=76+751*i
        y=189+26*(1-u)
        pic(view(stamp+min(.65,t*.22)),x,y,697,392)
        bracket(x,y,697,392,c,27,4)
        txt(x,y+455,'00:%02d'%stamp,26,SOFT,True,mono=True)
        txt(x+149,y+455,label,42,c,True)
        txt(x+701,y+455,pct(score),43,c,True,'r',True)
        txt(x,y+521,['异常细分得分','健康初筛得分'][i],21,SOFT)
    footer('同一张样图，两次判定不同。模型究竟从画面里读到了什么？',20+t)
def bridge(t):
    u=prog(t,0,1.7)
    v=prog(t,2.95,4.25)
    # Contract the live crop to a field of cells before the beat.
    a=view(35.4).crop((158,22,467,330))
    n=round(mix(68,8,u))
    tile=a.resize((n,n),Image.Resampling.BOX).resize((960,960),Image.Resampling.NEAREST)
    tile=Image.blend(Image.new('RGB',(960,960),INK),tile,.25*(1-v))
    pic(tile,400,50,800)
    for i in range(9):
        c=blend(INK,'#42715e',.25*(1-v))
        line(400+100*i,50,400+100*i,850,c)
        line(400,50+100*i,1200,50+100*i,c)
    r=530-132*u
    bracket(800-r,450-r*.54,2*r,r*1.08,blend(INK,MINT,1-v),35,4)
    mid(800,385,'模型看见的',46,WHITE,True,alpha=1-v)
    mid(800,501,'是像素，还是病变？',66,MINT,True,alpha=prog(t,.6,1.25)*(1-v))
    rect(800-440*(1-v),796,880*(1-v),3,MINT)

def solution(t):
    # The first frame of the method is frame 720 at 24 fps.
    u=prog(t,0,.55)
    w=mix(760,550,u)
    x=mix(420,950,u)
    y=(900-w)/2
    pic(f.photos[2],x,y,w)
    bracket(x,y,w,w,MINT,41,6)
    yy=y+w*clamp(t/2.7)
    if t<2.7:line(x,yy,x+w,yy,MINT,3)
    txt(80,171,'K230D BOX   /   UINT8',27,MINT,True,mono=True,alpha=u)
    txt(76,304,'我们的方案',80,WHITE,True,alpha=u)
    txt(78,439,'先判断健康状态',52,MINT,True,alpha=prog(t,.4,.85))
    txt(78,534,'再区分枯萎与病变',52,MINT,True,alpha=prog(t,1.05,1.5))
    txt(80,707,'中心裁剪    /    卷积提取特征    /    双模型判定',25,SOFT,alpha=prog(t,1.4,1.95))
    if t<.2:
        f.im=Image.blend(f.im,Image.new('RGB',f.im.size,MINT),.36*(1-prog(t,0,.2)))
stages=[hook,trouble,metric,compare,bridge,solution]
points=[0,5.5,12,20,25.5,30,34]
base_render=f.render
def render(T):
    if T>=points[-1]:
        return base_render(T-points[-1]+f.cuts[1])
    i=int(np.searchsorted(points,T,side='right'))-1
    t=T-points[i]
    f.im=f.back.copy()
    f.draw=ImageDraw.Draw(f.im)
    stages[i](t)
    p=min(1 if i in (0,5) else prog(t,0,.15),prog(points[i+1]-T,0,.19))
    return f.im if p>=1 else Image.blend(f.back,f.im,p)
f.render=render
f.D=points[-1]+f.cuts[-1]-f.cuts[1]
f.out=ROOT/'artifacts'/'Tomato-Inference-30s.mp4'
if __name__=='__main__':
    if '--check' in sys.argv:
        for k,t in enumerate([3,10.3,17.2,23,27.7,30,32.75,37,102]):
            a=render(t)
            a.resize((800,450),Image.Resampling.LANCZOS).save(cache/('intro%d.png'%k))
    else:
        f.encode()
