"""Combine paired predictions and different memory measurements without mixing denominators."""
from collections import Counter
import csv,hashlib,json,statistics
from pathlib import Path
import numpy as np
from .common import confusion,manifest
from .lamp_sim import workload

root=Path(__file__).resolve().parents[1]
out=root/'results/lamp'

def live_bound(path):
    # Unfused floating point ONNX graph, tensor bytes only, no in-place aliasing.
    import onnx
    m=onnx.load(path)
    onnx.checker.check_model(m)
    g=onnx.shape_inference.infer_shapes(m).graph
    size={}
    for x in list(g.input)+list(g.output)+list(g.value_info):
        info=x.type.tensor_type
        dims=[d.dim_value for d in info.shape.dim]
        assert all(d>0 for d in dims)
        size[x.name]=int(np.prod(dims))*np.dtype(onnx.helper.tensor_dtype_to_np_dtype(info.elem_type)).itemsize
    uses=Counter(name for node in g.node for name in node.input)
    live={i.name:size[i.name] for i in g.input}
    peak=0
    for node in g.node:
        for name in node.output:live[name]=size[name]
        if sum(live.values())>peak:
            peak=sum(live.values())
            at=node.name
        for name in node.input:
            uses[name]-=1
            if not uses[name]:live.pop(name,None)
    return dict(upper_liveness_estimate=peak,at=at,conv_ops=sum(n.op_type=='Conv' for n in g.node))

def measures(y,p,thr):
    d=confusion(y,np.array(p)>=thr)
    return dict(**d,accuracy=(d['tn']+d['tp'])/d['n'],specificity=d['tn']/(d['tn']+d['fp']),threshold=thr)

def run():
    allsim=list(workload())
    memory=json.loads((out/'memory/samples.json').read_text())
    results={}
    full={}
    for name in ('baseline','quantized'):
        folder=out/name
        qm=json.loads((folder/'model.json').read_text(encoding='utf-8'))
        path=(root/'artifacts' if name=='baseline' else out/'candidate')/'tomato.onnx'
        qfile=folder/'tomato.kmodel'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==qm['onnx_sha256']
        assert hashlib.sha256(qfile.read_bytes()).hexdigest()==qm['kmodel_sha256']
        assert len(qm['calibration_source_paths'])==64
        assert set(qm['calibration_source_paths'])<=set(r['source_path'] for r in manifest(root/'data/tomato/manifest.csv','train'))
        rows=manifest((root/'results' if name=='baseline' else out/'eval')/'public_predictions.csv')
        assert len(rows)==3639
        score={r['image']:float(r['model_score_unhealthy']) for r in rows}
        label={r['image']:int(r['label']) for r in rows}
        if full:assert label==full
        full=label
        d=results[name]=dict(param_count=qm.get('parameters',2226434),onnx_bytes=path.stat().st_size,kmodel_bytes=qfile.stat().st_size,
            kmodel_sha256=qm['kmodel_sha256'],live=live_bound(path),float_test=measures(list(label.values()),list(score.values()),qm['threshold']))
        print(name,d,flush=True)
        for method in ['ort','sim']:
            obs=[r for r in memory if r['kind']==method and r['model']==name]
            assert len(obs)==3
            assert all(r['sha256']==qm['kmodel_sha256' if method=='sim' else 'onnx_sha256'] for r in obs)
            d[method]={k:statistics.median([r[k] for r in obs]) for k in ['peak_increase','private_increase']}
        sim={}
        for log in folder.glob('sim*/pred.jsonl'):
            for line in log.read_text().splitlines():
                r=json.loads(line)
                assert r['image'] not in sim and r['sha']==qm['kmodel_sha256']
                sim[r['image']]=r
        assert len(sim)==len(allsim)==180,len(sim)
        for r in allsim:
            sr=sim[r['image']]
            assert all(sr[k]==r[k] for k in ('group','split','i','label'))
            r[name+'_u8']=sr['score']
            r[name+'_pred']=int(sr['score']>=qm['threshold'])
            if r['split']=='test':
                r[name+'_fp']=score[r['image']]
                assert label[r['image']]==int(r['label'])
        for split in ('val','test'):
            pairs=[r for r in allsim if r['split']==split]
            y=[int(r['label']) for r in pairs]
            p=[r[name+'_u8'] for r in pairs]
            d['sim_'+split]=measures(y,p,qm['threshold'])
            if split=='test':
                base=[r[name+'_fp'] for r in pairs]
                d['float_subset']=measures(y,base,qm['threshold'])
                d['flips']=int(np.sum((np.array(p)>=qm['threshold'])!=(np.array(base)>=qm['threshold'])))
                d['delta_mae']=float(np.mean(np.abs(np.asarray(p)-base)))
    with (out/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allsim[-1]))
        w.writeheader()
        w.writerows(allsim)
    (out/'comparison.json').write_text(json.dumps(results,indent=2))
    for k,v in results.items():print(k,v['sim_test'],v['ort'],v['sim'])
if __name__=='__main__':run()
