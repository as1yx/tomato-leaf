from pc.check360 import Board,ready,OUT
from pc.factory_recovery import common
import re,time
OUT=OUT/('ribbon_'+time.strftime('%Y%m%d_%H%M%S'))
OUT.mkdir(exist_ok=True)
print('record',OUT)
with Board('COM3') as b:
 if not ready(b):raise RuntimeError('busy')
 p=b.run(common+"""
print('MAIN',digest_file('main.py'))
with open('/sdcard/main.py') as f:
 for i,line in enumerate(f):
  if i<10:print(line[:100].strip())
  if i==10:break
for n in os.listdir(base+'CanMV Sample/APP/AI Hub'):
 if n.endswith('.py') and os.stat(base+'CanMV Sample/APP/AI Hub/'+n)[6]==os.stat(base+'main.py')[6]:
  print('MATCH',n,digest_file('CanMV Sample/APP/AI Hub/'+n))
""",stop=False)
 print(p)
 (OUT/'current_start.txt').write_text(p,encoding='utf8')
 if not ready(b):raise RuntimeError('busy')

 def check(src,name,timeout=20):
  try:reply=b.run(src,stop=False,timeout=timeout)
  except Exception as e:reply=str(e)
  print(name,reply,flush=True)
  (OUT/(name+'.txt')).write_text(reply,encoding='utf8')
  return reply
 answer=check("""import gc,time,os
from media.sensor import *
try:print('default',get_default_sensor())
except Exception as e:print('default not exposed',e)
for sid,w,h,fps in [(2,1280,960,60),(1,1280,960,60),(0,1280,960,60),(2,1280,960,30),(1,1280,960,30),(0,1280,960,30),(2,1920,1080,30),(1,1920,1080,30),(0,1920,1080,30)]:
 try:
  print('TRY',sid,w,h,fps)
  cam=Sensor(id=sid,width=w,height=h,fps=fps)
  print('OK_CAMERA',sid,w,h,fps)
  break
 except Exception as e:print('ERR',str(e))
 gc.collect()
 time.sleep_ms(130)
""",'probe_ids')
 found=re.search(r'OK_CAMERA (\d+) (\d+) (\d+) (\d+)',answer)
 if found and ready(b):
  spec=tuple(map(int,found.groups()))
  scene="chosen,cw,ch,rate="+repr(spec)+"\n"+"""import sys,os,time,gc
print('ENV',os.uname())
if '/sdcard' not in sys.path:sys.path.insert(0,'/sdcard')
print('RAM',gc.mem_free())
import t3627cfcbc5fb as tp
print('PREVIEW_START')
counts=[0,0,0]
Base=tp.Sensor
class CamSelect:
 RGB565=Base.RGB565
 def __init__(self, **kwargs):
  self.cam=Base(id=chosen,width=cw,height=ch,fps=rate)
 def __getattr__(self,name):
  return getattr(self.cam,name)
tp.Sensor=CamSelect
class ScreenTest(tp.PairIO):
 def running(self):
  os.exitpoint()
  return counts[0]<32
 def capture(self,timeout):
  f=super().capture(timeout)
  if f is not None:
   counts[0]+=1
   if counts[0] in [1,8,16,24,32]:
    v=[]
    for y in range(80,405,64):
     for x in range(24,630,72):
      p=f.get_pixel(x,y)
      v.append(p[0]+p[1]+p[2] if isinstance(p,tuple) else int(p))
    print('CAPTURE',counts[0],f.width(),f.height(),min(v),max(v),len(v),sum(v),gc.mem_free())
  return f
 def display(self,f,*args):
  super().display(f,*args)
  counts[1]+=1
tp.PairIO=ScreenTest
try:
 tp.run('/sdcard',preview_only=True)
 print('PREVIEW_END',counts)
except Exception as e:
 print('PREVIEW_ERROR',type(e),str(e))
 sys.print_exception(e)
"""
  check(scene,'preview_ids',32)

