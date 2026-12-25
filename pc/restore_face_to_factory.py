from pc.factory_recovery import *
with Board('COM3') as b:
 reply=run(b,f"""
import machine
folder=base+hold+'/'
src='CanMV Sample/main.py'
if digest_file(src)!='{original}' or digest_file('main.py')!='{current}' or digest_file(hold+'/main.py.bak')!='{current}':
 raise RuntimeError('unexpected file state')
if stage in os.listdir(base) or 'boot.py' in os.listdir(base):
 raise RuntimeError('conflict')
with open(base+src,'rb') as inp:
 with open(base+stage,'wb') as dst:
  while True:
   d=inp.read(4096)
   if not d:break
   dst.write(d)
if digest_file(stage)!='{original}':raise RuntimeError('copy error')
i=2
while 'face_try%d.bak'%i in os.listdir(folder):i+=1
old=folder+'face_try%d.bak'%i
os.rename(base+'main.py',old)
try:
 os.rename(base+stage,base+'main.py')
except:
 os.rename(old,base+'main.py')
 raise
if hasattr(os,'sync'):os.sync()
print('VERIFIED',os.stat(base+'main.py')[6],digest_file('main.py'),old)
""",20)
 print(reply,flush=True)
 assert 'VERIFIED 202211 '+original in reply
 (save/'restore_again.txt').write_text(reply,encoding='utf8')
 waitcode=common+f"""
import machine,time
if digest_file('main.py')=='{original}':
 time.sleep_ms(900)
 machine.reset()
"""
 for i in range(20):
  if b.query(135,4)==bytes(4):break
  time.sleep(.15)
 else:raise RuntimeError('busy')
 b.send(5,(waitcode+'\n').encode())
 print('verified restart sent',flush=True)

