import hashlib,json,zipfile,pathlib,sys
from board_link import Board
z=zipfile.ZipFile('artifacts/K230D-tomato-SD-manual-r2.zip')
files={n[7:]:z.read(n) for n in z.namelist() if n.startswith('tomato/')}
assert len(files)==16 and all('/' not in n and n not in ('boot.py','main.py') and (pathlib.Path('deploy/tomato')/n).read_bytes()==v for n,v in files.items())
assert hashlib.sha256(files['tomato.kmodel']).hexdigest()=='4cff63265cbd63da48ece5501b22baf2ce5aec99b0bd016e7a7840a37bbb0906'
assert json.loads(files['model.json'])['quantization']==dict(data='uint8',weights='uint8')
for n,v in files.items():
    if n.endswith('.py'):compile(v,n,'exec')
prefix='tm4cff_'
if __name__=='__main__':
    with Board('COM3') as b:
        for n,v in files.items():
            if len(sys.argv)==1 or n in sys.argv[1:]:
                b.put(prefix+n,v,chunk_size=1023)
