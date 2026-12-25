"""PC cascade prototype. No board imports. A child owns one session and exits before the next starts."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
from .common import session_for,load_rgb,crop_rgb,model_input
from decision import health_result

root=Path(__file__).resolve().parents[1]
first=root/'results/lamp/candidate'

def worker(folder,stage,raw):
    meta=json.loads((folder/'model.json').read_text(encoding='utf8'))
    if stage==2 and meta.get('classes')!=['wilt','lesion']:
        raise ValueError('second-stage metadata must declare classes [wilt, lesion] in this order')
    if stage==1 and meta.get('labels')!={'0':'健康','1':'非健康'}:
        raise ValueError('first-stage label order mismatch')
    if meta.get('input_shape')!=[1,3,224,224] or meta.get('output_type')!='logits':
        raise ValueError('expected NCHW 224 RGB two-logit model')
    if not 0<=float(meta['threshold'])<=1:raise ValueError('bad threshold')
    import hashlib
    path=folder/('tomato.onnx' if stage==1 else 'symptoms.onnx')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['onnx_sha256']:
        raise ValueError('wrong weights for metadata')
    session=session_for(path)
    x=np.frombuffer(raw,dtype=np.uint8).reshape(1,3,224,224).astype(np.float32)
    z=session.run(['logits'],{'rgb':x})[0][0]
    d=health_result(z,meta['threshold'],'logits')
    return {'label':d['label'],'p_class1':d['score_unhealthy']}

def single(folder,stage,raw):
    p=subprocess.run([sys.executable,'-m','pc.lamp_cascade','--worker',str(stage),'--dir',str(folder)],
        input=raw,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90,check=True)
    return json.loads(p.stdout)

def cascade(batch,second=None,runner=single):
    if batch.shape!=(1,3,224,224) or batch.dtype!=np.uint8:
        raise ValueError('one unannotated RGB NCHW uint8 region required')
    frozen=batch.tobytes()
    health=runner(first,1,frozen)
    result={'p_unhealthy':health['p_class1'],'health':'unhealthy' if health['label'] else 'healthy',
            'symptom':'skipped'}
    if not health['label']:return result
    if second is None:
        return dict(result,symptom='pending_no_model')
    try:
        detail=runner(second,2,frozen)
        return dict(result,symptom=['wilt','lesion'][detail['label']],p_lesion=detail['p_class1'])
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        return dict(result,symptom='pending_error',reason=type(exc).__name__)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path,help='prequalified leaf crop, no annotations')
    parser.add_argument('--second',type=Path)
    parser.add_argument('--worker',type=int,choices=(1,2))
    parser.add_argument('--dir',type=Path)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.dir,args.worker,sys.stdin.buffer.read())))
    else:
        if args.image is None:parser.error('--image is required')
        im=load_rgb(args.image)
        batch=model_input(crop_rgb(im,camera=im.size==(640,480)))
        print(json.dumps(cascade(batch,args.second.resolve() if args.second else None)))
