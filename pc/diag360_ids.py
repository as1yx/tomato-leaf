from pc.check360 import Board, ready, OUT
from pc.factory_recovery import original, common
import time
guess='9078dbcc3ad409848adf6610abf9b0ca4d6dbe8c242258557b896b8c3c0a940e'
import serial
with serial.Serial('COM3',12000000,timeout=.65) as port:
 raw=port.read(2000)
 if raw: print('passive',raw.decode('utf8','replace')[-990:])
with Board('COM3') as b:
 print('initial',b.query(135,4),b.output()[-850:],flush=True)
 if not ready(b):raise RuntimeError('busy')
 code=common+f"""
src='CanMV Sample/main.py'
game='CanMV Sample/APP/AI Hub/finger_guessing.py'
if digest_file(src)!='{original}' or digest_file(game)!='{guess}':
 raise RuntimeError('resource mismatch')
if digest_file('main.py')=='{guess}':
 if stage in os.listdir(base) or 'boot.py' in os.listdir(base):raise RuntimeError('conflict')
 folder=base+hold+'/'
 if hold not in os.listdir(base):raise RuntimeError('archive missing')
 with open(base+src,'rb') as inp:
  with open(base+stage,'wb') as dst:
   while True:
    part=inp.read(4096)
    if not part:break
    dst.write(part)
 if digest_file(stage)!='{original}':raise RuntimeError('staging error')
 i=1
 while 'guess%d.bak'%i in os.listdir(folder):i+=1
 old=folder+'guess%d.bak'%i
 os.rename(base+'main.py',old)
 try:
  os.rename(base+stage,base+'main.py')
 except:
  os.rename(old,base+'main.py')
  raise
 if hasattr(os,'sync'):os.sync()
print('RESTORED',digest_file('main.py'),os.stat(base+'main.py')[6])
print('GUESS',digest_file(game))
print('NOBOOT','boot.py' not in os.listdir(base))
"""
 out=b.run(code,stop=False,timeout=22)
 print(out,flush=True)
 assert 'RESTORED '+original+' 202211' in out and 'NOBOOT True' in out
 (OUT/'menu_restored.txt').write_text(out,encoding='utf8')
 if not ready(b):raise RuntimeError('busy')

 import re
 if not ready(b):raise RuntimeError('probe busy')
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
    print('CAPTURE',counts[0],f.width(),f.height(),min(v),max(v),len(v),gc.mem_free())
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
 if ready(b):
  b.send(5,b'import machine,time\ntime.sleep_ms(950)\nmachine.reset()\n')
  print('RESTART TO MENU')

