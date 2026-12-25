from pc.upload_pair_nolog import Board,wait_idle,probe,boot,make,OUT,digest
import json
files=make()
src=probe+"""
for p in """+repr(tuple(files))+""":
 print('HEALTH_FILE',p,os.stat('/sdcard/'+p)[6],digest_file(p))
import sys
if '/sdcard' not in sys.path:sys.path.insert(0,'/sdcard')
import tp490c25d08d as pr
print('LOADED',pr.MODELS,pr.GATE,pr.LESION,hasattr(pr.Guard,'record'),hasattr(pr.PairIO,'log'))
with open('/sdcard/main.py','r') as f:
 for i,line in enumerate(f):
  if i+1==117:print('MAIN117',line.strip()[:95])
"""
with Board('COM3') as b:
 wait_idle(b)
 reply=b.run(src,timeout=28,stop=False)
 print(reply,flush=True)
 (OUT/'board_verify.txt').write_text(reply,encoding='utf8')
 assert 'False False' in reply and all(h in reply for h in boot.values())
 assert all('HEALTH_FILE '+n+' '+str(len(data))+' '+digest(data) in reply for n,data in files.items())
 print('BOARD_DIGESTS_AND_IMPORT_VERIFIED')

