"""One-off upload for verified board. Refuse name collisions and boot file changes."""
from pc.board_link import Board
from pc.pair_nolog_pack import ROOT, OUT, make, digest
import time, json

def wait_idle(b):
    for i in range(25):
        if b.query(135,4)==bytes(4):
            return
        time.sleep(.2)
    raise RuntimeError("CanMV script is busy")

probe="""import os,hashlib,ubinascii
def digest_file(p):
 h=hashlib.sha256()
 with open('/sdcard/'+p,'rb') as f:
  while True:
   part=f.read(8192)
   if not part:break
   h.update(part)
 return ubinascii.hexlify(h.digest()).decode()
for p in ('main.py','boot.py'):
 print('BOOT',p,os.stat('/sdcard/'+p)[6],digest_file(p))
print('APP',os.listdir('/sdcard/tomato'))
print('FREE',os.statvfs('/sdcard'))
print('TARGETS',[p for p in os.listdir('/sdcard') if p.startswith('tp490c25d08d')])
"""
boot = {'main.py':'5ed59d4300216e11babbf4921969e947b6fde066d713f21e2dde75b921a34e50',
        'boot.py':'4164be762efe8149991821da43df795ee13a0a59fc8cbbe388024dba0ff4d423'}

def upload():
    files=make()
    assert all(n.startswith('tp490c25d08d') and '/' not in n for n in files)
    assert json.loads((OUT/'nncase.json').read_text())['summary']['correct']==3
    assert json.loads((OUT/'packed_adapter.json').read_text())['writes']==0
    assert all(x['samples']==0 for x in json.loads((OUT/'stress.json').read_text()).values())
    with Board('COM3') as b:
        wait_idle(b)
        source=probe+"""
for p in os.listdir('/sdcard'):
 if p.startswith('tp490c25d08d'):
  print('EXISTING',p,digest_file(p))
s=os.statvfs('/sdcard')
print('ROOM',s[0]*s[3]>5000000)
"""
        pre=b.run(source,stop=False,timeout=16)
        print(pre,flush=True)
        assert all(h in pre for h in boot.values()) and 'ROOM True' in pre
        (OUT/'before.txt').write_text(pre,encoding='utf8')
        wait_idle(b)
        for n,data in files.items():
            if n in pre:
                assert 'EXISTING '+n+' '+digest(data) in pre, 'existing file different'
                continue
            print('upload',n,len(data),flush=True)
            b.put(n,data,chunk_size=1023)
            (OUT/(n+'.verified')).write_text(digest(data))
        print('ALL_FILES_VERIFIED',flush=True)
if __name__=='__main__':upload()

