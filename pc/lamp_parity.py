"""Compare candidate's exact static vectors to the deployment self-check tolerances, PC only."""
from pathlib import Path
import os,json
import numpy as np
from .common import confusion
from decision import health_result
import nncase
p=Path(__file__).resolve().parents[1]/'results/lamp/quantized'
wd=p/'parity'
wd.mkdir(exist_ok=True)
os.chdir(wd)
s=nncase.Simulator()
s.load_model((p/'tomato.kmodel').read_bytes())
m=json.loads((p/'model.json').read_text(encoding='utf8'))
rows=json.loads((p/'static_expected.json').read_text())
for r in rows:
    data=np.fromfile(p/r['input'],dtype=np.uint8).reshape(m['input_shape'])
    t=nncase.RuntimeTensor.from_numpy(data)
    s.set_input_tensor(0,t)
    s.run()
    pred=health_result(s.get_output_tensor(0).to_numpy().copy().ravel(),m['threshold'])
    r['simulated']=pred
    r['absolute_delta']=abs(pred['score_unhealthy']-r['expected']['score_unhealthy'])
    r['pass']=pred['label']==r['expected']['label'] and r['absolute_delta']<=0.1
    print(r['input'],r['absolute_delta'],r['pass'],flush=True)
(p/'static_parity.json').write_text(json.dumps(rows,indent=2))
