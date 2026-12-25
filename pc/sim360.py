"""Exercise the exact packed CanMV app with 640x360 RGB565 scenes on the PC."""
from .guarded_sim import Clock, configure, ROOT, SOURCES
from .common import crop_rgb, load_rgb, manifest
from .pack360 import make, OUT, digest
import csv, cv2, json, os, sys, tempfile, subprocess, weakref
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import numpy as np

def main(fast=False):
    configure()
    files=make()
    rt=NS()
    clock=Clock()
    scores=[]; screens=[]; closed=[]
    state=NS(stage=0, frame=0, tensor=None, preps=0, releases=0, live=None, title='')
    blue=(39,78,184)
    mat=np.full((360,640,3),blue,np.uint8)
    scenes=[('empty',mat)]
    rows=manifest(SOURCES[1]/'paired.csv')
    for k in ('healthy','wilt','lesion'):
        group=[r for r in rows if r['truth']==k and r['uint8_ok']=='1']
        def margin(r):
            a=float(r['uint8_gate'])
            b=float(r['uint8_lesion_when_routed'] or 0.)
            return (1-a if k=='healthy' else min(a,1-b if k=='wilt' else b))
        r=max(group,key=margin)
        crop=cv2.resize(np.asarray(crop_rgb(load_rgb(ROOT/r['image']))),(296,296))
        f=mat.copy()
        f[32:328,172:468]=crop
        scenes.append((k,f))
        print(k,r['image'],flush=True)
    sequence=[0]*23+[1]*2+[0]*6+[2]*2+[0]*6+[3]*2+[0]*6
    if fast:
        sequence = [0]*24 + [1]*6 + [0]*18 + [2]*6 + [0]*30 + [3]*6 + [0]*18
    class Image:
        def __init__(self,w,h,fmt):
            self.buf=np.zeros((h,w,3),np.uint8)
        def width(self):return self.buf.shape[1]
        def height(self):return self.buf.shape[0]
        def draw_image(self,other,x,y,roi=None):
            a=other.buf
            if roi:
                l,t,w,h=roi
                a=a[t:t+h,l:l+w]
                assert (h,w)==a.shape[:2]
            self.buf[y:y+a.shape[0],x:x+a.shape[1]]=a
        def draw_rectangle(self,*a,**kw):pass
        def draw_string_advanced(self,x,y,size,text,**kw):
            if y==3:state.title=text
        def binary(self,ranges,invert=False):
            lab=cv2.cvtColor(self.buf,cv2.COLOR_RGB2LAB).astype(np.int16)
            lab[:,:,0]=(lab[:,:,0]*100+127)//255
            lab[:,:,1:]-=128
            r=ranges[0]
            m=((lab>=np.array(r[::2]))&(lab<=np.array(r[1::2]))).all(axis=2)
            self.buf[:]=((~m if invert else m)*255)[:,:,None]
        def get_histogram(self,roi,**kw):
            x,y,w,h=roi
            f=self.buf[y:y+h,x:x+w,0].mean()/255
            return NS(l_bins=lambda:[1-f,f])
        def b_and(self,o):self.buf &= o.buf
        def bytearray(self):return self.buf
        def to_numpy_ref(self):return self.buf
        def to_rgb888(self,roi,alloc,data):
            x,y,w,h=roi
            data[:]=self.buf[y:y+h,x:x+w]
    class Sensor:
        RGB565=1
        def __init__(self,width,height):assert (width,height)==(1280,960)
        def reset(self):pass
        def set_framesize(self,w,h):assert (w,h)==(640,360)
        def set_pixformat(self,x):assert x==1
        def _set_chn_fps(self,fps):assert fps==12
        def run(self):pass
        def stop(self):closed.append('sensor')
        def snapshot(self,timeout):
            if state.frame==len(sequence):raise KeyboardInterrupt
            state.scene=sequence[state.frame]
            state.frame+=1
            a=scenes[state.scene][1]
            im=Image(640,360,1)
            im.buf[:]=cv2.cvtColor(cv2.cvtColor(a,cv2.COLOR_RGB2BGR565),cv2.COLOR_BGR5652RGB)
            return im
    class Resize:
        def set_dtype(self,src,dst,*a):
            self.packed = src == 2
            assert dst == 0 and self.packed == fast
        def set_resize_param(self,*a):pass
        def build(self,a,b):
            assert a==([1,320,320,3] if self.packed else [1,3,320,320]) and b==[1,3,224,224]
            return self
        def run(self,src,dst):
            state.preps+=1
            rgb = src[0] if self.packed else src[0].transpose(1,2,0)
            dst[0]=cv2.resize(rgb,(224,224)).transpose(2,0,1)
            state.tensor=None
    class KPU:
        def __init__(self):
            assert state.live is None or state.live() is None
            state.live=weakref.ref(self)
        def load_kmodel(self,path):
            self.stage=rt.MODELS.index(Path(path).name)+1
        def inputs_size(self):return 1
        def outputs_size(self):return 1
        def set_input_tensor(self,i,t):
            self.data=t.tobytes()
            if self.stage==1:state.tensor=self.data
            else:assert self.data==state.tensor
        def run(self):
            with tempfile.TemporaryDirectory() as d:
                p=subprocess.run([sys.executable,str(ROOT/'pc/wilt_pair_demo.py'),'--stage',str(self.stage)],
                   input=self.data,stdout=subprocess.PIPE,cwd=d,check=True,timeout=150)
            score,threshold=json.loads(p.stdout.splitlines()[-1])
            assert threshold==(rt.GATE,rt.LESION)[self.stage-1]
            self.values=np.log([1-score,score])
            scores.append(dict(sample=scenes[state.scene][0],stage=self.stage,score=score,input_sha=digest(self.data)))
            print('nncase',scores[-1],flush=True)
        def get_output_tensor(self,i):return NS(to_numpy=lambda:self.values)
    def release():
        assert state.live is None or state.live() is None
        state.releases+=1
    def show(f):
        assert f.buf.shape==(480,640,3)
        if not state.scene:assert state.title==('请放入叶片或靠近' if fast else '请重新取景')
        screens.append(state.title)
    def display_init(*a,**kw):assert kw==dict(width=640,height=480,to_ide=False)
    mock={'image':NS(Image=Image,RGB565=1,RGB888=2,ALLOC_REF=0),'media':NS(),
      'media.sensor':NS(Sensor=Sensor),'media.display':NS(Display=NS(ST7701=1,init=display_init,
      show_image=show,deinit=lambda:closed.append('display'))),'media.media':NS(MediaManager=NS(
      init=lambda:None,deinit=lambda:closed.append('media'))),'ulab':NS(numpy=np),
      'nncase_runtime':NS(kpu=KPU,ai2d=Resize,ai2d_format=NS(NCHW_FMT=0,RGB_packed=2),interp_mode=NS(half_pixel=0),
      interp_method=NS(tf_bilinear=0),from_numpy=lambda x:x,shrink_memory_pool=release)}
    with patch.dict(sys.modules,mock):
        code=next(v for k,v in files.items() if k.endswith('.py') and not k.endswith('_manual.py'))
        exec(compile(code,'packed360','exec'),vars(rt))
        rt.time=clock
        rt.os=NS(EXITPOINT_ENABLE=1,EXITPOINT_ENABLE_SLEEP=2,exitpoint=lambda *a:None,stat=os.stat)
        assert rt.ROI==(160,84,320,320)
        if fast:
            import runpy
            with patch.dict(sys.modules, {'t3627cfcbc5fb':rt}):
                entry=runpy.run_path(str(ROOT/'deploy/K230D_KPU_manual.py'))
                entry['fast_loop'].__globals__['time']=clock
                rt.os.stat=lambda path: os.stat(ROOT/'deploy/pair360'/Path(path).name)
                entry['run']()
                assert rt.PairIO is entry['OriginalIO']
        else:
            rt.run(str(ROOT/'deploy/pair360'))
    assert closed==['sensor','display','media']
    assert len(screens)==len(sequence) and state.preps==3
    assert [s['stage'] for s in scores]==[1,1,2,1,2]
    indices = (27,51,87) if fast else (24,32,40)
    assert [screens[i] for i in indices]==['健康','枯萎','病变'],screens
    result=dict(frames=len(screens),labels=screens,cleanup=closed,release=state.releases,scores=scores,
        files={k:digest(v) for k,v in files.items()})
    if fast:
        baseline=json.loads((OUT/'nncase360.json').read_text(encoding='utf8'))
        assert scores==baseline['scores'] and result['files']==baseline['files']
    (OUT/('nncase_fast.json' if fast else 'nncase360.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('PASS 360 video, framing, 3 classes, 5 real inferences, cleanup')

if __name__=='__main__':main('--fast' in sys.argv)

