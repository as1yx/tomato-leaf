"""LAMP-derived structured pruning of MobileNetV2. Offline only."""
import argparse, copy, hashlib, json, time, sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from .train import Classifier, schedule, select_threshold, verify_onnx
from .common import crop_rgb, load_rgb, model_input, manifest, confusion
root=Path(__file__).resolve().parents[1]
data=root/'data/tomato/manifest.csv'
out=root/'results/lamp'
start=14

def baseline():
    model=Classifier(pretrained=False)
    model.load_state_dict(torch.load(root/'artifacts/tomato.pt',map_location='cpu',weights_only=True))
    return model.eval().to(memory_format=torch.channels_last)

def param_count(m):return sum(p.numel() for p in m.parameters())

def prepare_cache():
    torch.manual_seed(230)
    m=baseline()
    print('parameters',param_count(m),flush=True)
    tr=manifest(data,'train')
    idx=sorted(set(np.concatenate(schedule(tr,5,230,0)).tolist()))
    for name,rows in [('train',[tr[i] for i in idx]),('val',manifest(data,'val'))]:
        buf=[]; logits=[]
        t=time.monotonic()
        prefix=m.net.features[:start]
        tail=m.net.features[start:]
        with torch.inference_mode():
            for i in range(0,len(rows),32):
                imgs=[model_input(crop_rgb(load_rgb(data.parent/r['image']))) for r in rows[i:i+32]]
                x=torch.from_numpy(np.concatenate(imgs)).float().contiguous(memory_format=torch.channels_last)
                y=prefix(x*m.scale+m.bias)
                teacher=m.net.classifier(tail(y).mean((2,3)))
                buf.append(y.half().cpu()); logits.append(teacher.cpu())
                if i%512==0: print(name,i,round(time.monotonic()-t,2),flush=True)
            torch.save((torch.cat(buf),torch.cat(logits),torch.tensor([int(r['label']) for r in rows]),[r['image'] for r in rows]),out/(name+'_cache.pt'))

if __name__=='__main__' and '--cache' in sys.argv:
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(8)
    prepare_cache()
    sys.exit()

def scores(m):
    """Group the three linked kernels, then apply within-layer LAMP normalization."""
    result={}
    for i in range(start,18):
        block=m.net.features[i].conv
        a,b,c=block[0][0],block[1][0],block[2]
        assert a.out_channels==b.in_channels==b.groups==b.out_channels==c.in_channels
        energy=(a.weight.square().sum((1,2,3))+b.weight.square().sum((1,2,3))
                +c.weight.square().sum((0,2,3)))
        result[i]=(energy, a.in_channels+9+c.out_channels+4)
    a=m.net.features[18][0]
    c=m.net.classifier[1]
    result[18]=(a.weight.square().sum((1,2,3))+c.weight.square().sum(0),a.in_channels+2+2)
    return result

def take(m, idx, dim):
    return nn.Parameter(m.detach().index_select(dim,idx).clone())

def cut_bn(bn,idx):
    bn.num_features=len(idx)
    bn.weight=take(bn.weight,idx,0);bn.bias=take(bn.bias,idx,0)
    bn.running_mean=bn.running_mean[idx].clone();bn.running_var=bn.running_var[idx].clone()

@torch.no_grad()
def prune(m,budget):
    info=scores(m)
    ranks={}; candidates=[]
    for i,(energy,cost) in info.items():
        e,order=energy.double().sort(descending=True)
        lamp=e/e.cumsum(0).clamp_min(1e-20)
        ranks[i]=order
        # Protect at least 35% of each layer. Prune contiguous groups in rank order.
        for j in range(len(e),int(len(e)*.35)+15,-16):
            candidates.append((float(lamp[j-16:j].mean()),i))
    widths={i:len(order) for i,order in ranks.items()}
    params=param_count(m)
    for score,i in sorted(candidates):
        if params<=budget:break
        widths[i]-=16
        params-=16*info[i][1]
    assert params<=budget
    keep={i:ranks[i][:w].sort().values for i,w in widths.items()}
    for i,idx in keep.items():
        if i==18:
            a,bn=m.net.features[i][0],m.net.features[i][1]
            c=m.net.classifier[1]
            c.weight=take(c.weight,idx,1)
            c.in_features=len(idx)
            m.net.last_channel=len(idx)
        else:
            block=m.net.features[i].conv
            a,bn=block[0][0],block[0][1]
            b,bn2=block[1][0],block[1][1]
            c=block[2]
            b.in_channels=b.groups=b.out_channels=len(idx)
            b.weight=take(b.weight,idx,0)
            cut_bn(bn2,idx)
            c.in_channels=len(idx)
            c.weight=take(c.weight,idx,1)
        a.out_channels=len(idx)
        a.weight=take(a.weight,idx,0)
        cut_bn(bn,idx)
    assert param_count(m)==params
    return {str(i):dict(before=len(ranks[i]),after=len(keep[i]),keep=keep[i].tolist()) for i in widths}


def load_cache(name):
    x,t,y,paths=torch.load(out/(name+'_cache.pt'),weights_only=True)
    return x.float().contiguous(memory_format=torch.channels_last),t,y,paths

def fit(args):
    torch.manual_seed(230)
    dst=out/args.name
    dst.mkdir(exist_ok=True,parents=True)
    m=baseline()
    plan=prune(m,args.budget)
    print('pruned',param_count(m),[(i,r['before'],r['after']) for i,r in plan.items()],flush=True)
    (dst/'pruning.json').write_text(json.dumps(plan))
    m.to(memory_format=torch.channels_last)
    tail=nn.Sequential(m.net.features[start:],nn.AdaptiveAvgPool2d(1),nn.Flatten(),m.net.classifier[1])
    tail.requires_grad_(True)
    x,t,y,trainpaths=load_cache('train')
    v,vt,vy,_=load_cache('val')
    opt=torch.optim.AdamW(tail.parameters(),lr=.00045,weight_decay=.0001)
    hist=[];best=None
    tr=manifest(data,'train')
    lookup={p:i for i,p in enumerate(trainpaths)}
    orders=schedule(tr,5,230,0)
    for epoch in range(args.epochs):
        now=time.monotonic()
        tail.train()
        order=torch.tensor([lookup[tr[j]['image']] for j in orders[epoch%5]])
        if epoch>=3:
            for g in opt.param_groups:g['lr']=.00012
        for ix in order.split(32):
            xb=x[ix].contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            logits=tail(xb)
            loss=.60*F.cross_entropy(logits,y[ix])+.40*4*F.kl_div(F.log_softmax(logits/2,1),F.softmax(t[ix]/2,1),reduction='batchmean')
            loss.backward()
            opt.step()
        tail.eval()
        with torch.inference_mode():
            z=torch.cat([tail(xx) for xx in v.split(64)])
            p=z.softmax(1)[:,1].numpy()
            threshold,metrics=select_threshold(vy.numpy(),p)
            row=dict(epoch=epoch+1,threshold=threshold,**metrics)
        hist.append(row)
        print(row,round(time.monotonic()-now,2),'s',flush=True)
        (dst/'history.json').write_text(json.dumps(hist,indent=2))
        if best is None or row['macro_f1']>best['macro_f1']:
            best=row
            weights=copy.deepcopy(m.state_dict())
    m.load_state_dict(weights)
    m.eval()
    torch.save(weights,dst/'tomato.pt')
    path=dst/'tomato.onnx'
    torch.onnx.export(m,torch.zeros(1,3,224,224),path,export_params=True,opset_version=13,
                      input_names=['rgb'],output_names=['logits'],dynamo=False)
    parity=verify_onnx(m,path,manifest(data,'val'),data.parent,best['threshold'])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    metadata=dict(model_version='mbv2-lamp-'+digest[:12],threshold=best['threshold'],
          labels={'0':'健康','1':'非健康'},output_type='logits',input_shape=[1,3,224,224],
          input='RGB NCHW float32 0..255',normalization='ImageNet normalization in ONNX graph',
          onnx_sha256=digest,seed=230,parameters=param_count(m),validation=best,history=hist,
          onnx_parity=parity,pruning='LAMP-inspired grouped channels, features 14-18, alignment 16',
          parent='mobilenetv2-0336213e5cee')
    (dst/'model.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print('export',digest,parity,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--budget',type=int,default=1420000)
    ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--name',default='candidate')
    args=ap.parse_args()
    torch.set_num_threads(8)
    fit(args)

