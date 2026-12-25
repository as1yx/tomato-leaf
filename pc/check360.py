from pc.pack360 import make,OUT,digest
from pc.board_link import Board
import time,sys,json
probe="""import os,hashlib,ubinascii,time
def h(path):
 m=hashlib.sha256()
 with open('/sdcard/'+path,'rb') as f:
  while True:
   d=f.read(8192)
   if not d:break
   m.update(d)
 return ubinascii.hexlify(m.digest()).decode()
g='CanMV Sample/APP/AI Hub/finger_guessing.py'
print('MENU',h('CanMV Sample/main.py'))
print('MAIN',h('main.py'))
print('GUESS',h(g))
print('boot.py present','boot.py' in os.listdir('/sdcard'))
time.sleep_ms(240)
for p in (g,'libs/PipeLine.py'):
 print('PATH',p)
 with open('/sdcard/'+p) as f:
  for i,s in enumerate(f):
   t=s.strip().replace(' ','')
   if any(t.startswith(q) for q in ('rgb888p_size=[','display_size=[','sensor=Sensor(','hand_det_input_size=','hand_kp_input_size=','self.sensor.set_framesize(','Display.init(Display.ST7701','pl=PipeLine(','pl.create(','time.sleep','ifbutton0','self.hand_det=','self.hand_kp=')):
    print(i+1,t.split('#')[0][:155])
    time.sleep_ms(60)
for p in """+repr(list(make()))+""":
 print('FILE',p,h(p))
 time.sleep_ms(140)
import sys
if '/sdcard' not in sys.path:sys.path.insert(0,'/sdcard')
import t3627cfcbc5fb as tp
print('IMPORT',tp.VIDEO_WIDTH,tp.VIDEO_HEIGHT,tp.ROI,tp.MODELS)
"""
def ready(b):
 t=time.monotonic()
 for j in range(35):
  status=b.query(135,4)
  if status==bytes(4):
   time.sleep(.18)
   if b.query(135,4)==bytes(4):return True
  if j in (0,8,18):b.send(6)
  x=b.output()
  if x:print(x[-160:],flush=True)
  time.sleep(.1)
 return False
if __name__=='__main__':
 with Board('COM3') as b:
  if not ready(b):raise RuntimeError('busy')
  reply=b.run(probe,timeout=35,stop=False)
  print(reply,flush=True)
  (OUT/'guess.txt').write_text(reply,encoding='utf8')
  assert all('FILE '+n+' '+digest(v) in reply for n,v in make().items())
  assert 'IMPORT 640 360' in reply
  print('ALL BOARD FILES CHECKED')

