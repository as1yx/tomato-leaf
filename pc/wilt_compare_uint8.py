"""Compare actual cascaded KModels with the corresponding two ONNX sessions on the same rows."""
from .wilt_uint8 import load,root,dst,info,sample,manifest
from .common import crop_rgb,load_rgb,model_input,session_for
from decision import health_result
import json,csv,hashlib
import numpy as np

def main():
    test=sample()
    first=load('A')
    second=load('B')
    abnormal={r['image'] for r in test if r['source']!='Healthy'}
    audit=load('audit') if abnormal-set(second) else {}
    assert set(second)=={k for k,v in first.items() if v['label']}
    assert set(audit)==abnormal-set(second)
    assert not (set(info('B')['calibration_images']) & set(first))
    # Recompute full float second-stage probabilities for images skipped by either gate.
    def reference(folder,name,keys):
        meta=json.loads((folder/'model.json').read_text(encoding='utf8'))
        p=folder/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['onnx_sha256']
        sess=session_for(p)
        ret={}
        for k in keys:
            x=model_input(crop_rgb(load_rgb(root/k)))
            assert hashlib.sha256(x.tobytes()).hexdigest()==first[k]['input_sha']
            z=sess.run(['logits'],{'rgb':x.astype(np.float32)})[0].ravel()
            ret[k]=health_result(z,meta['threshold'])['score_unhealthy']
        return ret
    fa=reference(root/'results/lamp/candidate','tomato.onnx',first)
    fb=reference(dst.parent/'prototype','symptoms.onnx',first)
    rows=[];expected={'Healthy':'healthy','Wilt':'wilt','GrayMold':'lesion','PlantVillage':'lesion'}
    for r in test:
        k=r['image'];truth=expected[r['source']]
        a=first[k];b=second.get(k);stand=b or audit.get(k)
        pred=('lesion' if b['label'] else 'wilt') if b else 'healthy'
        assert abs(fa[k]-float(r['p_unhealthy']))<1e-5
        assert r['proxy_output']==('healthy' if fa[k]<.38 else ('wilt' if fb[k]<.5 else 'lesion'))
        if stand:assert stand['input_sha']==a['input_sha']
        rows.append(dict(image=k,source=r['source'],truth=truth,onnx_gate=fa[k],uint8_gate=a['score'],
            routed=a['label'],uint8_lesion_when_routed=b['score'] if b else '',
            onnx_output=r['proxy_output'],uint8_output=pred,onnx_ok=int(truth==r['proxy_output']),uint8_ok=int(truth==pred),
            diagnostic_onnx_lesion=fb[k] if k in abnormal else '',
            diagnostic_uint8_lesion=stand['score'] if k in abnormal else '',input_sha256=a['input_sha']))
    def summarize(s):
        return dict(n=len(s),onnx_correct=sum(x['onnx_ok'] for x in s),uint8_correct=sum(x['uint8_ok'] for x in s),
            routed=sum(x['routed'] for x in s),output_flips=sum(x['onnx_output']!=x['uint8_output'] for x in s),
            healthy=sum(x['uint8_output']=='healthy' for x in s),wilt=sum(x['uint8_output']=='wilt' for x in s),lesion=sum(x['uint8_output']=='lesion' for x in s))
    def stage(sub,key1,key2,target,threshold):
        x=np.array([r[key1] for r in sub]);y=np.array([r[key2] for r in sub])
        truth=np.array([r['truth']==target for r in sub])
        goodx=(x<threshold) if target=='healthy' else (x>=threshold)
        goody=(y<threshold) if target=='healthy' else (y>=threshold)
        return dict(n=len(sub),onnx_correct=int((goodx==truth).sum()),uint8_correct=int((goody==truth).sum()),
             flips=int((goodx!=goody).sum()),mae=float(abs(x-y).mean()),max_delta=float(abs(x-y).max()))
    ab=[r for r in rows if r['truth']!='healthy']
    result={g:summarize([r for r in rows if r['source']==g]) for g in expected}
    result.update(total=summarize(rows),abnormal=summarize(ab),
        stage1=stage(rows,'onnx_gate','uint8_gate','healthy',.38),
        stage2_standalone=stage(ab,'diagnostic_onnx_lesion','diagnostic_uint8_lesion','lesion',.5),
        stage2_standalone_by_source={s:stage([r for r in ab if r['source']==s],'diagnostic_onnx_lesion','diagnostic_uint8_lesion','lesion',.5) for s in ('Wilt','GrayMold','PlantVillage')})
    for name,subset in [('paired',rows),('errors',[r for r in rows if not r['uint8_ok'] or r['onnx_output']!=r['uint8_output']])]:
        with (dst/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(subset)
    (dst/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
