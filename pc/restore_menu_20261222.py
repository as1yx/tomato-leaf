from pc.factory_recovery import *
assert sha((save/'main.py.bak').read_bytes())==current
assert sha((save/'boot.py.bak').read_bytes())==custom
with Board('COM3') as b:
 reply=run(b,f"""
source='CanMV Sample/main.py'
entries=os.listdir(base)
if digest_file(source)!='{original}' or digest_file('main.py')!='{current}' or digest_file('boot.py')!='{custom}':
 raise RuntimeError('startup file changed')
if stage in entries or hold in entries:
 raise RuntimeError('name conflict')
if 'tomato' not in entries or partial not in entries:
 raise RuntimeError('unexpected file list')
with open(base+source,'rb') as inp:
 with open(base+stage,'wb') as dst:
  while True:
   block=inp.read(4096)
   if not block:break
   dst.write(block)
if digest_file(stage)!='{original}':
 raise RuntimeError('staging check failed')
print('STAGED',os.stat(base+stage)[6],digest_file(stage))
os.mkdir(base+hold)
folder=base+hold+'/'
os.rename(base+'boot.py',folder+'boot.py.bak')
try:
 os.rename(base+'main.py',folder+'main.py.bak')
 try:
  os.rename(base+stage,base+'main.py')
 except:
  os.rename(folder+'main.py.bak',base+'main.py')
  raise
except:
 os.rename(folder+'boot.py.bak',base+'boot.py')
 raise
print('MAIN_RESTORED',digest_file('main.py'))
for item in (partial,'tomato'):
 try:
  os.rename(base+item,folder+item)
  print('ARCHIVED',item)
 except OSError as err:
  print('MOVE_FAIL',item,err)
if hasattr(os,'sync'):os.sync()
print('SD',os.listdir(base))
print('HOLD',os.listdir(folder))
print('SAVED',digest_file(hold+'/main.py.bak'),digest_file(hold+'/boot.py.bak'))
""",25)
 print(reply,flush=True)
 (save/'restore.txt').write_text(reply,encoding='utf8')
 assert 'MAIN_RESTORED '+original in reply and current in reply and custom in reply

