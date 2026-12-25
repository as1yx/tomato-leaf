"""PC only. Paired stratified evaluation in isolated nncase simulator workdirs."""
import argparse, csv, hashlib, json, os, time, subprocess, sys
from pathlib import Path
import numpy as np
from .common import load_rgb,crop_rgb,model_input,manifest
from .compile_kmodel import choose_balanced
from decision import health_result
root=Path(__file__).resolve().parents[1]
out=root/'results'/'lamp'
data=root/'data/tomato/manifest.csv'

def workload():
    # Complete equal-sized blocks, each 9 healthy and 1 per disease.
    for split,n in [('val',36),('test',144)]:
        rows=choose_balanced(manifest(data,split),n,1729)
        for i,row in enumerate(rows):
            yield dict(split=split,i=i,image=row['image'],label=row['label'],group=row['source_label'])

def worker(folder, slot, jobs):
    import nncase
    ws=folder/('sim'+str(slot))
    ws.mkdir(exist_ok=True)
    os.chdir(ws)
    model=(folder/'tomato.kmodel').read_bytes()
    m=json.loads((folder/'model.json').read_text(encoding='utf8'))
    sha=hashlib.sha256(model).hexdigest()
    assert sha==m['kmodel_sha256']
    sim=nncase.Simulator()
    sim.load_model(model)
    log=ws/'pred.jsonl'
    done=set()
    if log.exists():
        for line in log.read_text().splitlines():
            item=json.loads(line)
            assert item['sha']==sha and item['jobs']==jobs
            done.add(item['image'])
    with log.open('a',encoding='utf8') as f:
        for k,r in enumerate(workload()):
            if k%jobs!=slot or r['image'] in done: continue
            batch=model_input(crop_rgb(load_rgb(data.parent/r['image'])))
            t=time.perf_counter()
            tensor=nncase.RuntimeTensor.from_numpy(batch)
            sim.set_input_tensor(0,tensor)
            sim.run()
            output=sim.get_output_tensor(0).to_numpy().copy().ravel()
            score=health_result(output,m['threshold'])['score_unhealthy']
            f.write(json.dumps(dict(**r,score=score,sha=sha,jobs=jobs,elapsed=time.perf_counter()-t))+'\n')
            f.flush()
            if slot==0 and k%(jobs*5)==0:print(folder.name,k,score,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('model')
    a.add_argument('--jobs',type=int,default=4)
    a.add_argument('--slot',type=int,default=-1)
    p=a.parse_args()
    folder=out/p.model
    if p.slot<0:
        folder.mkdir(parents=True,exist_ok=True)
        if p.model=='baseline':
            import shutil
            for n in ('tomato.kmodel','model.json'):
                shutil.copyfile(root/'deploy/tomato'/n,folder/n)
        ps=[subprocess.Popen([sys.executable,'-m','pc.lamp_sim',p.model,'--jobs',str(p.jobs),'--slot',str(i)],cwd=root) for i in range(p.jobs)]
        assert [x.wait() for x in ps]==[0]*p.jobs
    else:worker(folder,p.slot,p.jobs)
