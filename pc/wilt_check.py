"""Run both real ONNX models in separate processes on the held-out batch. No camera or board."""
import subprocess,sys, json,hashlib,csv
from pathlib import Path
import numpy as np
from .common import manifest,load_rgb,crop_rgb,model_input,session_for
from .lamp_cascade import first,cascade
from decision import health_result
root=Path(__file__).resolve().parents[1]
out=root/'results/wilt'
second=out/'prototype'
def stage(name):
    folder=first if name=='tomato' else second
    m=json.loads((folder/'model.json').read_text(encoding='utf-8'))
    p=folder/(name+'.onnx')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['onnx_sha256']
    sess=session_for(p)
    raw=np.frombuffer(sys.stdin.buffer.read(),dtype=np.uint8).reshape(-1,3,224,224)
    scores=[]
    for x in raw:
        y=sess.run(['logits'],{'rgb':x[None].astype('float32')})[0]
        scores.append(health_result(y.ravel(),m['threshold'])['score_unhealthy'])
    print(json.dumps(scores))
def call(name,batch):
    r=subprocess.run([sys.executable,'-m','pc.wilt_check',name],cwd=root,input=batch.tobytes(),stdout=subprocess.PIPE,check=True)
    return np.array(json.loads(r.stdout))
def main():
    samples=[r for r in manifest(out/'predictions.csv') if r['experiment']=='mixed_1']
    fields=[r for r in samples if r['source']!='PlantVillage']
    contexts=[r['image'].replace('/crops/','/context/') for r in fields]
    viral=[r for r in manifest(out/'leaf_boxes.csv') if r['source']=='Viral' and r['group'] in ('0919','1021')]
    healthy=[r for r in manifest(root/'data/tomato/manifest.csv','test') if r['label']=='0']
    paths=[r['image'] for r in samples]+[r['image'] for r in viral]+['data/tomato/'+r['image'] for r in healthy]
    def images(paths):return np.concatenate([model_input(crop_rgb(load_rgb(root/p))) for p in paths])
    x=images(paths)
    a=call('tomato',x)
    passed=a>=.38
    b=np.full(len(a),np.nan)
    b[passed]=call('symptoms',x[passed])
    ctx=call('symptoms',images(contexts))
    n=len(samples);v=len(viral)
    result={'invalid_context_only_wilt_calls_on_wilt':int((ctx[:61]<.5).sum()),
            'invalid_context_only_lesion_calls_on_gray':int((ctx[61:]>=.5).sum()),
            'viral_not_labeled_for_wilting':v,'viral_pass':int(passed[n:n+v].sum()),
            'viral_calls_wilt':int((b[n:n+v]<.5).sum()),'healthy_n':len(healthy),'healthy_false_alarms':int(passed[n+v:].sum())}
    assert all(r['source']=='Wilt' for r in fields[:61]) and all(r['source']=='GrayMold' for r in fields[61:])
    for i,r in enumerate(samples):
        assert passed[i]==bool(int(r['passed_first']))
        if passed[i]:assert abs(b[i]-float(r['p_lesion']))<.001
    result['cascade_correct_167']=sum(int(passed[i] and int(b[i]>=.5)==int(r['expected'])) for i,r in enumerate(samples))
    result['smoke']=[]
    for i in [0,61,n+v]:
        decision=cascade(x[i:i+1],second)
        assert decision['symptom']==('skipped' if not passed[i] else 'lesion' if b[i]>=.5 else 'wilt')
        result['smoke'].append(dict(image=paths[i],**decision))
    print(result,flush=True)
    (out/'cascade.json').write_text(json.dumps(result,indent=2))
    with (out/'cascade.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image','source','p_unhealthy','routed','p_lesion_if_routed','proxy_output'])
        for i,p in enumerate(paths):
            w.writerow([p,samples[i]['source'] if i<n else 'Viral (unscored)' if i<n+v else 'Healthy',a[i],int(passed[i]),b[i] if passed[i] else '',('lesion' if b[i]>=.5 else 'wilt') if passed[i] else 'healthy'])
if __name__=='__main__':
    if len(sys.argv)>1:stage(sys.argv[1])
    else:main()
