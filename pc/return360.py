from pc.check360 import Board, ready, OUT
from pc.factory_recovery import original, common
import time
guess='9078dbcc3ad409848adf6610abf9b0ca4d6dbe8c242258557b896b8c3c0a940e'
with Board('COM3') as b:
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
 b.send(5,b'import machine,time\ntime.sleep_ms(950)\nmachine.reset()\n')
 print('RESTART_REQUESTED')

