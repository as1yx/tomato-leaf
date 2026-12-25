"""Offline UINT8 cascade. Run stage A to completion before allocating stage B. No serial access."""
import argparse, csv, json, os, random, subprocess, sys, hashlib, time
from pathlib import Path
from .common import load_rgb, crop_rgb, model_input, manifest
from decision import health_result

root=Path(__file__).resolve().parents[1]
dst=root/'results/wilt/uint8'
run=dst/'test'
first=root/'results/lamp/quantized'
models={'A':first/'tomato.kmodel','B':dst/'symptoms.kmodel','audit':dst/'symptoms.kmodel'}

def digest(data):return hashlib.sha256(data).hexdigest()

def info(stage):
    p=models[stage]
    meta=json.loads(p.with_name('model.json').read_text(encoding='utf8'))
    assert meta['input_shape']==[1,3,224,224] and meta['output_type']=='logits'
    assert meta['threshold']==(.38 if stage=='A' else .5)
    if stage!='A':assert meta['classes']==['wilt','lesion']
    assert meta['quantization']['data']==meta['quantization']['weights']=='uint8'
    assert digest(p.read_bytes())==meta['kmodel_sha256']
    return meta

def sample():
    rows=manifest(dst.parent/'cascade.csv')
    cases=[r for r in rows if r['source'] in ('Wilt','GrayMold','PlantVillage')]
    cases+=random.Random(230).sample([r for r in rows if r['source']=='Healthy'],100)
    assert len(cases)==len(set(r['image'] for r in cases))==267
    return cases

def worker(stage,slot,jobs):
    import nncase
    meta=info(stage)
    ws=run/stage/str(slot)
    ws.mkdir(parents=True,exist_ok=True)
    os.chdir(ws)
    requests=json.loads((run/(stage+'.json')).read_text(encoding='utf8'))[slot::jobs]
    if not requests:return
    s=nncase.Simulator()
    s.load_model(models[stage].read_bytes())
    with (ws/'raw.jsonl').open('w',encoding='utf8') as log:
        for item in requests:
            data=model_input(crop_rgb(load_rgb(root/item['image'])))
            assert data.dtype.name=='uint8' and list(data.shape)==meta['input_shape']
            sha=digest(data.tobytes())
            if stage!='A':assert sha==item['input_sha']
            t=time.perf_counter()
            tensor=nncase.RuntimeTensor.from_numpy(data)
            s.set_input_tensor(0,tensor)
            s.run()
            z=s.get_output_tensor(0).to_numpy().copy().ravel()
            value=health_result(z,meta['threshold'])
            r=dict(image=item['image'],input_sha=sha,score=value['score_unhealthy'],label=value['label'],
                   logits=z.tolist(),sha=meta['kmodel_sha256'],sec=time.perf_counter()-t)
            log.write(json.dumps(r)+'\n');log.flush()

def load(stage):
    plan=json.loads((run/(stage+'.json')).read_text(encoding='utf8'))
    wanted={r['image'] for r in plan}
    got={}
    sha=info(stage)['kmodel_sha256']
    for f in (run/stage).glob('*/raw.jsonl'):
        for line in f.read_text().splitlines():
            r=json.loads(line)
            assert r['sha']==sha and r['image'] not in got
            got[r['image']]=r
    assert set(got)==wanted,(len(got),len(wanted))
    return got

def execute(stage,items,jobs):
    run.mkdir(parents=True,exist_ok=True)
    (run/(stage+'.json')).write_text(json.dumps(items,indent=2),encoding='utf8')
    print('start',stage,len(items),time.ctime(),flush=True)
    jobs=min(jobs,len(items))
    workers=[subprocess.Popen([sys.executable,'-m','pc.wilt_uint8','--slot',str(i),'--jobs',str(jobs),'--stage',stage],cwd=root) for i in range(jobs)]
    codes=[w.wait() for w in workers]
    if any(codes):raise RuntimeError(codes)
    print('finished',stage,time.ctime(),flush=True)
    return load(stage)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',default='A',choices=list(models))
    parser.add_argument('--jobs',type=int,default=12)
    parser.add_argument('--slot',type=int,default=-1)
    args=parser.parse_args()
    if args.slot>=0:return worker(args.stage,args.slot,args.jobs)
    cases=sample()
    first_pass=execute('A',[dict(image=r['image']) for r in cases],args.jobs) if args.stage=='A' else load('A')
    pending=[];audit=[]
    for r in cases:
        a=first_pass[r['image']]
        item=dict(image=r['image'],input_sha=a['input_sha'])
        if a['label']:pending.append(item)
        elif r['source']!='Healthy':audit.append(item)
    if args.stage!='audit':
        execute('B',pending,args.jobs)
    # Offline standalone accuracy only, never counted as routed responses.
    if audit:execute('audit',audit,args.jobs)

if __name__=='__main__':main()
