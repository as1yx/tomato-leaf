"""Quantize the frozen stage-two proxy on the PC. No board access."""
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import hashlib,json,random
from .common import manifest,load_rgb,crop_rgb,model_input
root=Path(__file__).resolve().parents[1]
work=root/'results/wilt'
src=work/'prototype'
dst=work/'uint8'

def choose():
    rows=manifest(work/'dataset.csv')
    train=[r for r in rows if r['fold'] in {'0','-1'}]
    assert Counter(r['source'] for r in train)==dict(Wilt=83,GrayMold=37,PlantVillage=200)
    rng=random.Random(230)
    selected=[]
    for name,n in [('Wilt',32),('GrayMold',16)]:
        selected+=rng.sample([r for r in train if r['source']==name],n)
    pv=[r for r in train if r['source']=='PlantVillage']
    groups=sorted(set(r['disease'] for r in pv))
    assert len(groups)==5
    for i,d in enumerate(groups):
        selected+=rng.sample([r for r in pv if r['disease']==d],3+(i==0))
    rng.shuffle(selected)
    assert len(set(r['image'] for r in selected))==64
    assert not set(r['image'] for r in selected).intersection(r['image'] for r in manifest(work/'cascade.csv'))
    return selected

def main():
    import nncase
    assert version('nncase')==version('nncase-kpu')=='2.10.0'
    meta=json.loads((src/'model.json').read_text(encoding='utf8'))
    raw=(src/'symptoms.onnx').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta['onnx_sha256']
    rows=choose()
    print('Calibration',Counter(r['source'] for r in rows),flush=True)
    batch=[model_input(crop_rgb(load_rgb(root/r['image']))) for r in rows]
    opts=nncase.CompileOptions()
    opts.target='k230'
    opts.preprocess=True
    opts.input_type='uint8'
    opts.input_shape=meta['input_shape']
    opts.input_layout='NCHW'
    opts.output_layout='NCHW'
    opts.input_range=[0,255]
    opts.mean=[0,0,0]
    opts.std=[1,1,1]
    opts.swapRB=False
    q=nncase.PTQTensorOptions()
    q.quant_type='uint8'
    q.w_quant_type='uint8'
    q.calibrate_method='Kld'
    q.samples_count=len(batch)
    q.set_tensor_data([batch])
    compiler=nncase.Compiler(opts)
    compiler.import_onnx(raw,nncase.ImportOptions())
    compiler.use_ptq(q)
    compiler.compile()
    binary=compiler.gencode_tobytes()
    meta.update(onnx_input=meta['input'],input='RGB NCHW uint8 0..255',nncase_version=version('nncase'),
                compile_target='k230',kmodel_sha256=hashlib.sha256(binary).hexdigest(),kmodel_bytes=len(binary),
                quantization=dict(data='uint8',weights='uint8',method='Kld',samples=64,seed=230),
                calibration_images=[r['image'] for r in rows])
    dst.mkdir(parents=True,exist_ok=True)
    (dst/'symptoms.kmodel').write_bytes(binary)
    (dst/'model.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(len(binary),meta['kmodel_sha256'],flush=True)
if __name__=='__main__':main()
