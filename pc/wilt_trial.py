"""PC-only proxy task. 'wilt' means Wilt_Leaf; never infer a cause from this label."""
import csv,json,random,hashlib,collections
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .common import manifest,model_input,load_rgb,crop_rgb,session_for
from .lamp_train import baseline
root=Path(__file__).resolve().parents[1]
out=root/'results/wilt'
data=root/'data/tomato'
path=out/'prototype'
path.mkdir(exist_ok=True)
def write(file,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def dataset():
    fields=manifest(out/'leaf_boxes.csv')
    groups={'1112':0,'0509':0,'0919':1,'1021':1,'0617':1}
    rows=[]
    for r in fields:
        if r['source']=='Viral':continue
        rows.append(dict(image=r['image'],label=int(r['source']!='Wilt'),source=r['source'],group=r['group'],fold=groups[r['group']],leaf=r['original'],disease=r['source']))
    selected=['Bacterial_spot','Early_blight','Late_blight','Septoria_leaf_spot','Target_Spot']
    rng=random.Random(230)
    for split,n in [('train',40),('test',20)]:
        inputs=manifest(data/'manifest.csv',split)
        for disease in selected:
            choices=[r for r in inputs if r['source_label']=='Tomato___'+disease]
            rng.shuffle(choices)
            seen=set()
            for r in choices:
                if r['family'] in seen:continue
                seen.add(r['family'])
                rows.append(dict(image='data/tomato/'+r['image'],label=1,source='PlantVillage',group=split,fold=-1 if split=='train' else -2,leaf=r['family'],disease=disease))
                if len(seen)==n:break
            assert len(seen)==n
    return rows

class Features(nn.Module):
    def __init__(self):
        super().__init__()
        orig=baseline()
        self.body=orig.net.features[:17]
        self.register_buffer('scale',orig.scale)
        self.register_buffer('bias',orig.bias)
    def forward(self,x):return self.body(x*self.scale+self.bias).mean((2,3))

def train(x,y,idx,src):
    # Class-balanced logistic regression with equal total weight per source within each class.
    xs=x[idx];ys=y[idx];sources=src[idx]
    mu=xs.mean(0);sd=xs.std(0,unbiased=False).clamp_min(.002)
    xs=(xs-mu)/sd
    weights=torch.zeros(len(idx))
    for c in (0,1):
        keys=set(sources[ys.numpy()==c])
        assert keys
        for k in keys:
            mask=torch.from_numpy(sources==k)
            weights[mask]=.5/len(keys)/int(mask.sum())
    w=torch.zeros(xs.shape[1],requires_grad=True)
    b=torch.zeros(1,requires_grad=True)
    optim=torch.optim.LBFGS([w,b],lr=.8,max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        optim.zero_grad()
        loss=F.binary_cross_entropy_with_logits(xs@w+b,ys.float(),weight=weights,reduction='sum')+.05*w.square().sum()
        loss.backward()
        return loss
    optim.step(closure)
    head=nn.Linear(x.shape[1],2)
    with torch.no_grad():
        head.weight.zero_();head.bias.zero_()
        head.weight[1].copy_(w/sd)
        head.bias[1].copy_((b-(w*mu/sd).sum())[0])
    return head.eval()

def count(y,p,idx):
    n=len(idx);ok=int(np.sum((p[idx]>=.5)==y[idx]))
    return dict(n=n,ok=ok,rate=ok/n if n else None)

def main():
    torch.manual_seed(230);torch.set_num_threads(6)
    rows=dataset()
    write('dataset.csv',rows)
    y=torch.tensor([r['label'] for r in rows])
    truth=y.numpy();src=np.array([r['source'] for r in rows]);fold=np.array([r['fold'] for r in rows])
    bg=[i for i,r in enumerate(rows) if fold[i]>=0 and (root/r['image'].replace('/crops/','/context/')).is_file()]
    bgfiles=[rows[i]['image'].replace('/crops/','/context/') for i in bg]
    files=[r['image'] for r in rows]+bgfiles
    print('Images',collections.Counter(zip(src,fold)),'context',len(bg),flush=True)
    batch=np.concatenate([model_input(crop_rgb(load_rgb(root/p))) for p in files]).astype(np.float32)
    # Reject exact pixel duplicates across a held-out fold.
    hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in batch[:len(rows)]]
    assert len(set(hashes))==len(hashes)
    fe=Features().eval().to(memory_format=torch.channels_last)
    with torch.no_grad():features=torch.cat([fe(t.contiguous(memory_format=torch.channels_last)) for t in torch.from_numpy(batch).split(32)])
    x=features[:len(rows)]
    context=torch.zeros_like(x);context[bg]=features[len(rows):]
    ctx_ok=np.isin(np.arange(len(rows)),bg)
    first=root/'results/lamp/candidate'
    s=session_for(first/'tomato.onnx')
    threshold=json.loads((first/'model.json').read_text(encoding='utf8'))['threshold']
    first_out=np.vstack([s.run(['logits'],{'rgb':x[None]})[0] for x in batch[:len(rows)]])
    gate=torch.from_numpy(first_out).softmax(1)[:,1].numpy()
    print('First stage scored',len(gate),flush=True)
    metrics={};results=[]
    for testfold in [1,0]:
        # Primary prototype uses 1112 wilt, 0509 gray and PlantVillage train. Reverse is a separate robustness check.
        for mode in ['pv_only','mixed','context_only']:
            trainmask=(fold==1-testfold)
            testmask=(fold==testfold)
            matrix=x
            if mode=='context_only':
                matrix=context;trainmask&=ctx_ok;testmask&=ctx_ok
            else:
                if mode=='pv_only':trainmask&=(src!='GrayMold')
                trainmask|=fold==-1
                testmask|=fold==-2
            train_ix=np.flatnonzero(trainmask);test_ix=np.flatnonzero(testmask)
            assert not set(train_ix)&set(test_ix)
            head=train(matrix,y,train_ix,src)
            with torch.no_grad():p=head(matrix).softmax(1)[:,1].numpy()
            key=mode+'_'+str(testfold)
            metrics[key]={'training':dict(collections.Counter(src[train_ix]))}
            for category in ['Wilt','GrayMold','PlantVillage']:
                idx=np.flatnonzero(testmask&(src==category))
                m=count(truth,p,idx)
                if mode!='context_only':
                    m['accepted_by_first']=int(np.sum(gate[idx]>=threshold))
                    m['cascade_correct']=int(np.sum((gate[idx]>=threshold)&((p[idx]>=.5)==truth[idx])))
                metrics[key][category]=m
            print(key,metrics[key],flush=True)
            for i in test_ix:
                r=rows[i]
                results.append(dict(experiment=key,image=r['image'] if mode!='context_only' else r['image'].replace('/crops/','/context/'),
                     original=r['leaf'],source=r['source'],group=r['group'],expected=r['label'],p_lesion=float(p[i]),predicted=int(p[i]>=.5),
                     p_unhealthy=float(gate[i]) if mode!='context_only' else '',
                     passed_first=int(gate[i]>=threshold) if mode!='context_only' else ''))
            if mode=='mixed' and testfold==1:
                net=nn.Sequential(fe,head).eval()
                target=path/'symptoms.onnx'
                torch.onnx.export(net,torch.zeros(1,3,224,224),target,opset_version=13,input_names=['rgb'],output_names=['logits'],dynamo=False)
                sess=session_for(target)
                z=np.vstack([sess.run(['logits'],{'rgb':batch[i:i+1]})[0] for i in test_ix])
                diff=float(np.abs(torch.from_numpy(z).softmax(1)[:,1].numpy()-p[test_ix]).max())
                assert diff<.001
                meta=dict(model_version='symptom-proxy-v1-pc',classes=['wilt','lesion'],threshold=.5,input_shape=[1,3,224,224],output_type='logits',
                    input='NCHW RGB 0..255 float32, 224x224',onnx_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    limitation='Proxy: bacterial wilt leaf boxes versus gray mold leaf boxes and five PlantVillage disease classes. Not validated for general wilting or board use.',
                    max_onnx_delta=diff,training=metrics[key]['training'],parameters=sum(k.numel() for k in net.parameters()))
                (path/'model.json').write_text(json.dumps(meta,indent=2))
    write('predictions.csv',results)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
