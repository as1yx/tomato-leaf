from pc.check360 import Board,ready,OUT
from pathlib import Path
import time
out=OUT/'ribbon_20261222_101032'
with Board('COM3') as b:
 if not ready(b):raise RuntimeError('busy')
 src="""from media.sensor import *
import time,gc,sys
print('DEFAULT_ID',get_default_sensor())
for kw in [{}, {'width':1280,'height':960}, {'id':2,'width':1280,'height':960,'fps':90}, {'id':1,'width':1280,'height':960,'fps':90}, {'id':0,'width':1280,'height':960,'fps':90}]:
 print('SENSOR',kw)
 try:
  cam=Sensor(**kw)
  print('FOUND',kw)
  break
 except Exception as e:
  print('ERROR',str(e))
 gc.collect()
 time.sleep_ms(200)
else:
 for sid in (2,1,0):
  try:
   cfg=k_vicap_probe_config()
   cfg.csi=sid+1
   cfg.width=1280
   cfg.height=960
   cfg.fps=90
   info=k_vicap_sensor_info()
   ret=kd_mpi_sensor_adapt_get(cfg,info)
   print('DRIVER',sid,ret)
   if ret==0: print('DEVICE',cfg.name,info.width,info.height,info.fps)
  except Exception as e: print('DRIVER_API',str(e))
  time.sleep_ms(220)
"""
 res=b.run(src,stop=False,timeout=18)
 print(res)
 (out/'native_probe.txt').write_text(res,encoding='utf8')

