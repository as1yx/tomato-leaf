"""Isolated process measurements. Not embedded RAM measurements."""
import sys,ctypes,os,gc,subprocess,json,time,hashlib
from pathlib import Path
import numpy as np
from ctypes import wintypes as w
root=Path(__file__).resolve().parents[1]
out=root/'results/lamp'
class PMC(ctypes.Structure):
    _fields_=[('cb',w.DWORD),('faults',w.DWORD)]+[(k,ctypes.c_size_t) for k in ('peak_ws','ws','a','b','c','d','commit','peak_commit','private')]
proc=ctypes.windll.kernel32.GetCurrentProcess
proc.restype=w.HANDLE
meminfo=ctypes.windll.psapi.GetProcessMemoryInfo
meminfo.argtypes=[w.HANDLE,ctypes.POINTER(PMC),w.DWORD]
def mem():
    p=PMC()
    p.cb=ctypes.sizeof(p)
    if not meminfo(proc(),ctypes.byref(p),p.cb):raise ctypes.WinError()
    return {k:getattr(p,k) for k in ('ws','peak_ws','private','peak_commit')}

def measure(model,kind):
    folder=out/model
    if kind=='sim':
        import nncase
        path=folder/'tomato.kmodel'
        x=np.fromfile(root/'deploy/tomato/check_0_0.bin',dtype=np.uint8).reshape(1,3,224,224)
        s=nncase.Simulator()
        gc.collect()
        before=mem()
        s.load_model(path.read_bytes())
        def run():
            inp=nncase.RuntimeTensor.from_numpy(x)
            s.set_input_tensor(0,inp)
            s.run()
            return s.get_output_tensor(0).to_numpy().copy().tolist()
        n=2
    else:
        import onnxruntime as ort
        path=(root/'artifacts' if model=='baseline' else out/'candidate')/'tomato.onnx'
        x=np.fromfile(root/'deploy/tomato/check_0_0.bin',dtype=np.uint8).reshape(1,3,224,224).astype('float32')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=1
        gc.collect()
        before=mem()
        s=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
        def run():return s.run(None,{'rgb':x})[0].tolist()
        n=20
    loaded=mem()
    for i in range(n):y=run()
    after=mem()
    return dict(model=model,kind=kind,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),before=before,loaded=loaded,after=after,
        peak_increase=after['peak_ws']-before['ws'],private_increase=after['private']-before['private'],logits=y)
if __name__=='__main__':
    if len(sys.argv)>1:
        print(json.dumps(measure(*sys.argv[1:])))
    else:
        folder=out/'memory'
        folder.mkdir(exist_ok=True)
        vals=[]
        for kind in ['ort','sim']:
            for i in range(3):
                for name in (['baseline','quantized'] if i%2==0 else ['quantized','baseline']):
                    wd=folder/name
                    wd.mkdir(exist_ok=True)
                    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),name,kind],cwd=wd,check=True,stdout=subprocess.PIPE)
                    row=json.loads(p.stdout.decode().strip().splitlines()[-1])
                    print(name,kind,i,row['peak_increase'],row['private_increase'],flush=True)
                    vals.append(row)
                    (folder/'samples.json').write_text(json.dumps(vals,indent=2))
