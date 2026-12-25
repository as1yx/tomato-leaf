from pc.check360 import Board,ready,OUT
import sys
code="""import gc,time,os
from media.sensor import *
try:print('default',get_default_sensor())
except Exception as e:print('default not exposed',e)
for sid,w,h,fps in [(1,1280,960,60),(0,1280,960,60),(2,1280,960,30),(1,1280,960,30),(0,1280,960,30),(2,1920,1080,30),(1,1920,1080,30),(0,1920,1080,30)]:
 try:
  print('TRY',sid,w,h,fps)
  cam=Sensor(id=sid,width=w,height=h,fps=fps)
  print('OK_CAMERA',sid,cam.get_type())
  break
 except Exception as e:print('ERR',str(e))
 gc.collect()
 time.sleep_ms(130)
"""
with Board('COM3') as b:
 if not ready(b):raise RuntimeError('busy')
 msg=b.run(code,timeout=18,stop=False)
 print(msg)
 (OUT/'probe_ids.txt').write_text(msg,encoding='utf8')

