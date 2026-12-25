from pc.board_link import Board
from pathlib import Path
import time, base64,hashlib,re,sys, json
root=Path(__file__).resolve().parents[1]
save=root/'results/factory_restore_20261222'
save.mkdir(exist_ok=True)
factory=(root/'results/board-backup-before-rollback-20261221-145004/tomato/factory_main.py.bak').read_bytes()
original='6f07c109557509a7db788de4ec49bebda9600a5f25784fc6831965bc62b1e9db'
current='5ed59d4300216e11babbf4921969e947b6fde066d713f21e2dde75b921a34e50'
custom='4164be762efe8149991821da43df795ee13a0a59fc8cbbe388024dba0ff4d423'
def sha(data):return hashlib.sha256(data).hexdigest()
assert sha(factory)==original and len(factory)==202211
common="""import os,hashlib,ubinascii
def digest_file(p):
 h=hashlib.sha256()
 with open('/sdcard/'+p,'rb') as f:
  while True:
   part=f.read(8192)
   if not part:break
   h.update(part)
 return ubinascii.hexlify(h.digest()).decode()

base='/sdcard/'
stage='factory_6f07c109_restore.bin'
hold='backup_app_20261222'
partial='tp490c25d08d_health.kmodel'
"""
def run(b,src,timeout=15):
 for i in range(30):
  if b.query(135,4)==bytes(4):break
  time.sleep(.2)
 else:raise RuntimeError('busy')
 return b.run(common+src,timeout=timeout,stop=False)
def backup(b):
 report=run(b,"""
print('SD',os.listdir(base))
for n in ['main.py','boot.py',partial,stage]:
 if n in os.listdir(base):
  print(n,os.stat(base+n)[6],digest_file(n))
print('resources',os.listdir(base+'CanMV Sample')[:10])
print('files',os.listdir(base+'tomato'))
print('logs',os.listdir(base+'tomato/logs'))
""")
 print(report,flush=True)
 assert current in report and custom in report
 (save/'before.txt').write_text(report,encoding='utf8')
 for n,expect in [('main.py',current),('boot.py',custom)]:
  target=save/(n+'.bak')
  if target.exists():
   assert sha(target.read_bytes())==expect
   continue
  out=run(b,f"""
import time
with open(base+'{n}','rb') as f:
 while True:
  chunk=f.read(720)
  if not chunk:break
  print('BACKUPDATA',ubinascii.b2a_base64(chunk).decode().strip())
  time.sleep_ms(170)
""",25)
  data=b''.join(base64.b64decode(p) for p in re.findall(r'BACKUPDATA ([A-Za-z0-9+/=]+)',out))
  if sha(data)!=expect:
   print('partial',len(data))
   pieces=[]
   for offset in range(0,8622 if n=='main.py' else 2747,960):
    reply=run(b,f"""
with open(base+'{n}','rb') as f:
 f.seek({offset})
 print('PART',ubinascii.b2a_base64(f.read(960)).decode().strip())
""")
    pieces.append(base64.b64decode(re.search(r'PART ([A-Za-z0-9+/=]+)',reply)[1]))
   data=b''.join(pieces)
  assert sha(data)==expect
  target.write_bytes(data)
  print('verified backup',n,len(data),flush=True)
if __name__=='__main__':
 with Board('COM3') as b:backup(b)

