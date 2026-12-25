"""Upload only the four release-specific files. No startup or reset commands."""
import sys,time,json
from pc.board_link import Board
from pc.pack360 import OUT,DIST,make,digest

class Link(Board):
    def file_status(self,cmd,expected,name):
        if cmd==0xa1:
            self.serial.timeout=45
            print('Checking board digest',name,flush=True)
        super().file_status(cmd,expected,name)

def main():
    files=make()
    proof=json.loads((OUT/'nncase360.json').read_text(encoding='utf8'))
    stress=json.loads((OUT/'stress.json').read_text(encoding='utf8'))
    assert len(stress)==25 and all(x['samples']==0 for x in stress.values())
    assert len(proof['scores'])==5 and proof['files']=={n:digest(v) for n,v in files.items()}
    for n,v in files.items():
        assert n.startswith('t3627cfcbc5fb') and n.isascii() and '/' not in n
        assert (DIST/n).read_bytes()==v
    order=sorted(files, key=lambda n:2 if n.endswith('_manual.py') else int(n.endswith('.kmodel')))
    with Link('COM3') as b:
        print('ATK-DNK230D',b.query(135,4),flush=True)
        for n in order:
            rec=OUT/(n+'.verified')
            if rec.exists() and rec.read_text()==digest(files[n]):
                print('prior verification',n,flush=True)
                continue
            print('sending',n,len(files[n]),flush=True)
            b.put(n,files[n],chunk_size=1023)
            rec.write_text(digest(files[n]))
        print('ALL_VERIFIED',flush=True)
if __name__=='__main__':main()

