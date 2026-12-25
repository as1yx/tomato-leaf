"""Exercise a real stage one and the stage two routing contract only."""
from .lamp_cascade import cascade,root
from pathlib import Path
import json,numpy as np
def test():
    real=[]
    for name in ['check_0_0.bin','check_1_0.bin']:
        x=np.fromfile(root/'deploy/tomato'/name,dtype=np.uint8).reshape(1,3,224,224)
        real.append(cascade(x))
    assert [r['symptom'] for r in real]==['skipped','pending_no_model']
    for mode in ['wilt','lesion','error','healthy']:
        events=[]
        def fake(folder,stage,raw):
            assert raw==x.tobytes()
            events.append(stage)
            if stage==1:return {'label':int(mode!='healthy'),'p_class1':.01 if mode=='healthy' else .99}
            if mode=='error':raise ValueError('simulated failure')
            return {'label':int(mode=='lesion'),'p_class1':.99 if mode=='lesion' else .01}
        res=cascade(x,Path('stub'),fake)
        assert res['symptom']==dict(healthy='skipped',error='pending_error').get(mode,mode)
        assert events==([1] if mode=='healthy' else [1,2])
    print(real)
    (root/'results/lamp/routing.json').write_text(json.dumps({'stage_1_onnx':real,'mock_stage2_route_checks':4,'real_stage2':False},indent=2))
if __name__=='__main__':test()
